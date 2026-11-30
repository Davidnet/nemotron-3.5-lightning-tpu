"""Optimized 4-chip SPMD FastAPI server for NemotronH on torch_tpu.

Uses NemotronFastDecoder (fullgraph spmd_safe torch.compile + static KV/Mamba-2 cache +
Pallas sparse top-6 MoE decode) with TP-in-experts sharding by default (along with TP=4
dense layers and vocab-parallel LM head), selectable via `NEMOTRON_MOE_MODE=tp|ep`.
"""

from __future__ import annotations

import contextlib
import gc
import json
import os
import socket
import struct
import threading
import time
from typing import Annotated, Any, List, Literal, Optional, Union

import torch
import torch.distributed as dist
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer

from nemotron_fast_decode import NemotronFastDecoder, shard_nemotron_h_experts_fast

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HOME", "/mnt/data/hf_cache")


class DeploymentBase(BaseModel):
    model_id: str
    port: int = 8000
    engine: str


class FastAPIDeployment(DeploymentBase):
    engine: Literal["custom_fastapi"] = "custom_fastapi"
    max_model_len: Optional[int] = 8192


class DeploymentsConfig(BaseModel):
    deployments: List[FastAPIDeployment]


def load_config(path: str = "deployments.json") -> FastAPIDeployment:
    if os.path.exists(path):
        with open(path, "r") as f:
            cfg = DeploymentsConfig(**json.load(f))
            if cfg.deployments:
                return cfg.deployments[0]
    return FastAPIDeployment(
        model_id="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
        port=8000,
        max_model_len=8192,
    )


COORD_PORT = int(os.environ.get("NEMOTRON_COORD_PORT", "29611"))


def _send_json(conn: socket.socket, obj: Any) -> None:
    data = json.dumps(obj).encode("utf-8")
    conn.sendall(struct.pack("!I", len(data)) + data)


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise EOFError("Coordinator socket closed")
        buf.extend(chunk)
    return bytes(buf)


def _recv_json(conn: socket.socket) -> Any:
    header = _recv_exact(conn, 4)
    (length,) = struct.unpack("!I", header)
    return json.loads(_recv_exact(conn, length).decode("utf-8"))


config = load_config()
device = torch.device("tpu")
tokenizer = None
decoder: Optional[NemotronFastDecoder] = None
_rank = 0
_world_size = 1
_worker_conns: list[socket.socket] = []
_server_sock: Optional[socket.socket] = None
_gen_lock = threading.Lock()


def _init_distributed() -> tuple[int, int]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        if not dist.is_initialized():
            dist.init_process_group(backend="tpu_dist")
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def _load_and_compile(model_id: str, rank: int, world_size: int) -> None:
    global tokenizer, decoder
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    model.eval()
    moe_mode = os.environ.get("NEMOTRON_MOE_MODE", "tp").lower().strip()
    replaced = shard_nemotron_h_experts_fast(
        model, rank=rank, world_size=world_size, moe_mode=moe_mode
    )
    model.to(device)
    max_len = getattr(config, "max_model_len", None) or 8192
    decoder = NemotronFastDecoder(
        model, max_cache_len=max_len, compile_decode=True, use_spmd_safe=True, fullgraph=True
    )
    # Trigger 1-time fullgraph compile warmup before serving traffic
    warm_ids = torch.tensor([[tokenizer.bos_token_id or 1, 42]], dtype=torch.long, device=device)
    _ = decoder.generate(warm_ids, max_new_tokens=4, temperature=0.0, ignore_eos=True)
    torch.accelerator.synchronize()
    gc.collect()
    if rank == 0:
        print(
            f"[rank 0] Loaded, sharded {replaced} MoE layers (moe_mode={moe_mode}), and compiled fast decoder "
            f"in {time.perf_counter() - t0:.1f}s (max_cache_len={max_len}).",
            flush=True,
        )


def _run_generate_local(
    input_ids_list: list[int],
    max_tokens: int,
    temperature: float,
    ignore_eos: bool,
    seed: int,
) -> list[int]:
    if temperature > 0.0:
        torch.manual_seed(seed)
    inp = torch.tensor([input_ids_list], dtype=torch.long, device=device)
    return decoder.generate(
        inp,
        max_new_tokens=max_tokens,
        temperature=temperature,
        eos_token_id=tokenizer.eos_token_id,
        ignore_eos=ignore_eos,
    )


def load_model() -> None:
    global _rank, _world_size, _server_sock
    _rank, _world_size = _init_distributed()
    if _world_size > 1:
        _server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        _server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        _server_sock.bind(("127.0.0.1", COORD_PORT))
        _server_sock.listen(_world_size - 1)
        for _ in range(_world_size - 1):
            conn, _ = _server_sock.accept()
            _worker_conns.append(conn)
        for conn in _worker_conns:
            _send_json(conn, {"cmd": "load", "model_id": config.model_id})
        _load_and_compile(config.model_id, _rank, _world_size)
        for conn in _worker_conns:
            ack = _recv_json(conn)
            assert ack.get("status") == "ready", f"Worker failed to load: {ack}"
        print("[rank 0] All 4 TPU ranks loaded, compiled, and ready.", flush=True)
    else:
        _load_and_compile(config.model_id, _rank, _world_size)


def run_worker_loop() -> None:
    rank, world_size = _init_distributed()
    conn = None
    for _ in range(300):
        try:
            conn = socket.create_connection(("127.0.0.1", COORD_PORT), timeout=5.0)
            conn.settimeout(None)
            break
        except OSError:
            time.sleep(0.5)
    if conn is None:
        raise RuntimeError(f"[rank {rank}] Could not connect to rank 0 coordinator")
    msg = _recv_json(conn)
    assert msg.get("cmd") == "load"
    _load_and_compile(msg["model_id"], rank, world_size)
    _send_json(conn, {"status": "ready", "rank": rank})
    try:
        while True:
            req = _recv_json(conn)
            if req.get("cmd") == "shutdown":
                break
            if req.get("cmd") == "generate":
                _run_generate_local(
                    input_ids_list=req["input_ids"],
                    max_tokens=req["max_tokens"],
                    temperature=req["temperature"],
                    ignore_eos=req["ignore_eos"],
                    seed=req["seed"],
                )
    except EOFError:
        pass
    finally:
        conn.close()
        if dist.is_initialized():
            dist.destroy_process_group()


@contextlib.asynccontextmanager
async def lifespan(_app: FastAPI):
    load_model()
    yield
    for conn in _worker_conns:
        try:
            _send_json(conn, {"cmd": "shutdown"})
            conn.close()
        except OSError:
            pass
    if _server_sock is not None:
        _server_sock.close()
    if dist.is_initialized():
        dist.destroy_process_group()


app = FastAPI(lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 128
    temperature: float = 0.0
    ignore_eos: bool = False
    enable_thinking: bool = False
    use_chat_template: bool = True


@app.post("/generate")
def generate(req: GenerateRequest):
    try:
        with _gen_lock:
            prompt = req.prompt
            if req.use_chat_template and getattr(tokenizer, "chat_template", None):
                prompt = tokenizer.apply_chat_template(
                    [{"role": "user", "content": req.prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=req.enable_thinking,
                )
            encoded = tokenizer(prompt, return_tensors=None)
            input_ids_list = list(encoded["input_ids"])
            max_model_len = getattr(config, "max_model_len", None) or 8192
            max_prompt_tokens = max(1, max_model_len - req.max_tokens)
            if len(input_ids_list) > max_prompt_tokens:
                input_ids_list = input_ids_list[:max_prompt_tokens]

            seed = 42
            payload = {
                "cmd": "generate",
                "input_ids": input_ids_list,
                "max_tokens": req.max_tokens,
                "temperature": req.temperature,
                "ignore_eos": req.ignore_eos,
                "seed": seed,
            }
            for conn in _worker_conns:
                _send_json(conn, payload)

            gen_ids = _run_generate_local(
                input_ids_list=input_ids_list,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                ignore_eos=req.ignore_eos,
                seed=seed,
            )
            generated_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
            return {"result": generated_text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


if __name__ == "__main__":
    env_rank = int(os.environ.get("RANK", "0"))
    if env_rank == 0:
        uvicorn.run(app, host="0.0.0.0", port=config.port)
    else:
        run_worker_loop()
