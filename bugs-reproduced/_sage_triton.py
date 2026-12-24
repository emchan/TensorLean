"""Load sageattention Triton kernels WITHOUT executing the broken package __init__.

`SAGEATTN_SKIP_CUDA_BUILD=1` omits the compiled `_fused` CUDA extension, but
` sageattention/__init__ -> core -> quant -> from . import _fused` raises at
import time. The Triton kernel files under sageattention/triton/ import only
torch/math/triton (verified at the audited commit), so we register synthetic
parent packages (whose __init__ is never executed) and import the files through
them — relative imports inside the triton dir keep working.
"""
import importlib
import pathlib
import sys
import types

def _installed_root() -> pathlib.Path:
    for base in sys.path:
        p = pathlib.Path(base) / "sageattention"
        if (p / "triton").is_dir():
            return p
    raise FileNotFoundError("sageattention package not installed")

def load(module: str):
    """import sageattention.triton.<module> without running sageattention/__init__."""
    root = _installed_root()
    if "sageattention" not in sys.modules:
        pkg = types.ModuleType("sageattention")
        pkg.__path__ = [str(root)]
        sys.modules["sageattention"] = pkg
    if "sageattention.triton" not in sys.modules:
        sub = types.ModuleType("sageattention.triton")
        sub.__path__ = [str(root / "triton")]
        sys.modules["sageattention.triton"] = sub
    return importlib.import_module(f"sageattention.triton.{module}")
