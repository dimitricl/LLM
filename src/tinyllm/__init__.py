"""Tiny LLM from scratch in MLX."""

import os
import sys

__version__ = "0.1.0"

if sys.platform == "linux":  # MLX CUDA backend; must be set before the first computation
    # TF32 is on by default and breaks the KV cache parity test.
    os.environ.setdefault("MLX_ENABLE_TF32", "0")
    # CUDA graphs can corrupt outputs on sm_120 (ml-explore/mlx#4700).
    os.environ.setdefault("MLX_USE_CUDA_GRAPHS", "0")
