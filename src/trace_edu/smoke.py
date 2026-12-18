"""Phase 0 checks. Run: python -m trace_edu.smoke"""
import json
import platform
import subprocess
import sys

from trace_edu.config import load_config

SCHEMA = {"type": "object", "properties": {"mark": {"type": "integer"}}, "required": ["mark"]}


def check_system() -> str:
    import psutil
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        capture_output=True, text=True, check=True).stdout.strip()
    ram = psutil.virtual_memory().total / 2**30
    return f"{platform.system()} | Python {platform.python_version()} | RAM {ram:.1f} GiB | {gpu}"


def check_cuda() -> str:
    import torch
    x = torch.ones((256, 256), device="cuda")
    total = (x @ x).sum().item()
    assert total == 256**3, f"wrong result {total}"
    return f"torch {torch.__version__} on {torch.cuda.get_device_name(0)}"


def check_llm() -> str:
    import ollama
    cfg = load_config()
    llm = cfg["llm"]
    reply = ollama.chat(
        model=llm["model"],
        messages=[{"role": "user", "content": "Give a mark from 0 to 5 for a correct answer."}],
        think=llm["think"], format=SCHEMA,
        options={"num_ctx": llm["num_ctx"], "temperature": 0, "seed": cfg["seed"]})
    out = json.loads(reply.message.content)
    assert isinstance(out["mark"], int), out
    loaded = [m for m in ollama.ps().models if m.model == llm["model"]]
    assert loaded, "model not listed by ollama ps"
    share = loaded[0].size_vram / loaded[0].size
    assert share >= 0.999, f"only {share:.0%} of the model is on the GPU"
    digest = loaded[0].digest[:12]
    return f"JSON {out}, 100% on GPU, digest {digest}"


CHECKS = {"system": check_system, "cuda": check_cuda, "llm": check_llm}


def run() -> bool:
    ok = True
    for name, check in CHECKS.items():
        try:
            print(f"PASS {name}: {check()}")
        except Exception as e:
            ok = False
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    return ok


if __name__ == "__main__":
    sys.exit(0 if run() else 1)
