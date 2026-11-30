import inspect
import torch
import torch_tpu
import transformers.models.nemotron_h.modeling_nemotron_h as m

print("torch.tpu.distributed dir:", [x for x in dir(torch.tpu.distributed) if not x.startswith("_")])
for name in [
    "causal_conv1d_update",
    "mamba2_selective_state_update",
    "NemotronHRMSNormGated",
    "NemotronHRMSNorm",
]:
    obj = getattr(m, name, None)
    if obj is not None:
        print(f"\n===== {name} =====")
        print(inspect.getsource(obj))
