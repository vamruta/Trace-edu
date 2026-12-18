import importlib

import pytest

from trace_edu import smoke
from trace_edu.config import load_config

MODULES = ["yaml", "pydantic", "numpy", "scipy", "sklearn", "pandas", "psutil", "ollama",
           "langgraph.graph", "rank_bm25", "faiss", "crepes", "mlflow", "torch",
           "transformers", "sentence_transformers", "minicheck.minicheck", "streamlit"]


@pytest.mark.parametrize("name", MODULES)
def test_import(name):
    importlib.import_module(name)


def test_config_loads():
    cfg = load_config()
    assert cfg["llm"]["model"] == "qwen3.5:4b"
    assert cfg["grade_samples"] == 3
    assert 0 < cfg["alpha"] < 1


@pytest.mark.live
def test_cuda_op():
    smoke.check_cuda()


@pytest.mark.live
def test_llm_json_on_gpu():
    smoke.check_llm()
