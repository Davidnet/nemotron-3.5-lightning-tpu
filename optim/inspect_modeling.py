import inspect
import transformers.models.nemotron_h.modeling_nemotron_h as m

print("FILE:", m.__file__)
for name in [
    "NemotronHCache",
    "HybridMambaAttentionDynamicCache",
    "NemotronHMamba2Mixer",
    "NemotronHAttention",
    "NemotronHMoE",
    "NemotronHTopkRouter",
    "NemotronHBlock",
    "NemotronHModel",
]:
    cls = getattr(m, name, None)
    if cls is not None:
        print(f"\n===== {name} =====")
        src = inspect.getsource(cls)
        print(src[:8000])
