"""Shared path resolution, `ci_tpu` package alias, and GPU-safe XLA defaults for the JAX harness."""
import os
import sys
from pathlib import Path
from typing import Dict

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

# On CUDA GPUs, XLA's default autotuner can stall on cuda_timer timeouts and Triton GEMM
# emits ~2x slower kernels than cuBLASLt for this small (d_model=128, L=14) Transformer.
if "XLA_FLAGS" not in os.environ and Path("/dev/nvidiactl").exists():
    os.environ["XLA_FLAGS"] = "--xla_gpu_autotune_level=0 --xla_gpu_enable_triton_gemm=false"

HARNESS_DIR = Path(__file__).resolve().parent
CAMPAIGN_DIR = HARNESS_DIR.parent
REPO_ROOT = CAMPAIGN_DIR.parent.parent

WORK_DIR = Path(os.environ.get("CI_TPU_WORK_DIR", str(CAMPAIGN_DIR / "local_runs")))
HELDOUT_DIR = Path(os.environ.get("CI_TPU_HELDOUT_DIR", str(WORK_DIR / "heldout_benchmarks")))
JAX_CACHE_DIR = Path(os.environ.get("JAX_COMPILATION_CACHE_DIR", str(WORK_DIR / "jax_cache")))
CPU_VENV_PYTHON = os.environ.get("CI_TPU_CPU_PYTHON", str(WORK_DIR / "cpu_venv" / "bin" / "python"))

# Allow both `python -m experiments.carbon_improvements_campaign.tpu_harness.<mod>`
# and `python -m ci_tpu.<mod>` without requiring an external symlink.
sys.modules.setdefault("ci_tpu", sys.modules[__name__])


def module_name(submod: str) -> str:
    """Return the importable `-m` module name for a harness submodule."""
    return f"{__name__}.{submod}"


def subprocess_env(include_repo: bool = True, jax_cache: bool = True) -> Dict[str, str]:
    """Build a clean environment for launching harness subprocesses."""
    env = dict(os.environ)
    env.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    py_parts = []
    if include_repo:
        py_parts.append(str(REPO_ROOT))
    if env.get("PYTHONPATH"):
        py_parts.append(env["PYTHONPATH"])
    if py_parts:
        env["PYTHONPATH"] = os.pathsep.join(py_parts)
    if jax_cache:
        cache_dir = Path(env.get("JAX_COMPILATION_CACHE_DIR", str(JAX_CACHE_DIR)))
        cache_dir.mkdir(parents=True, exist_ok=True)
        env["JAX_COMPILATION_CACHE_DIR"] = str(cache_dir)
    return env
