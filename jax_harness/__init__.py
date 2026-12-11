"""JAX harness that trains SPACEWAR! agents at scale (see README.md). Run from the repo root."""
import os
from pathlib import Path

# On NVIDIA GPUs, XLA's autotuner can stall on cuda_timer timeouts, and its Triton GEMMs run about half as fast as
# cuBLAS for this small transformer: the campaign ran with both turned off.
if Path("/dev/nvidiactl").exists():
    os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0 --xla_gpu_enable_triton_gemm=false")
