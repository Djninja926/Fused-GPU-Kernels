"""TPU kernels in JAX Pallas. Same math as kernels/cuda and kernels/rocm, different design.

    from kernels import tpu
    out = tpu.residual_add(x, residual)

The plain JAX versions in tpu/reference.py are the ground truth and, under jax.jit,
the baseline to beat.
"""

from . import reference  # noqa: F401
from .fp8_quant import fp8_quant  # noqa: F401
from .fused_add_rmsnorm_quant import fused_add_rmsnorm_quant  # noqa: F401
from .kv_cache_write import kv_cache_write  # noqa: F401
from .residual_add import residual_add  # noqa: F401
from .rmsnorm import rmsnorm  # noqa: F401
