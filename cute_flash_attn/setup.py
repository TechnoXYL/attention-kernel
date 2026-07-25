import os
import sys
from setuptools import setup
from torch.utils import cpp_extension

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CUTLASS_PATH = os.environ.get("CUTLASS_PATH", None)
if CUTLASS_PATH is None:
    print("[ERROR] CUTLASS_PATH environment variable not set.")
    print("  Please set it to your CUTLASS installation directory:")
    print("  export CUTLASS_PATH=/path/to/cutlass")
    print("  Download from: https://github.com/NVIDIA/cutlass")
    sys.exit(1)

CUTLASS_INCLUDE = os.path.join(CUTLASS_PATH, "include")

# ---------------------------------------------------------------------------
# Source files
# ---------------------------------------------------------------------------
sources = [
    "src/flash_attn_binding.cu",
]

include_dirs = [
    os.path.join(CUTLASS_INCLUDE),
    "include",
]

# ---------------------------------------------------------------------------
# CUDA compile flags
# ---------------------------------------------------------------------------
# NOTE: CUTLASS 3.x / CuTe requires C++17. Without "-std=c++17" nvcc/g++
# will fall back to an older default standard and fail to compile CuTe
# headers (this is one of the most common causes of
# "error compiling objects from extension").
cuda_flags = [
    "-O3",
    "-std=c++17",
    "--use_fast_math",
    "--expt-relaxed-constexpr",
    "--expt-extended-lambda",
    "-diag-suppress=20012",   # suppress noisy CUTLASS/CuTe warnings-as-notes
    "-gencode=arch=compute_80,code=sm_80",
    "-gencode=arch=compute_86,code=sm_86",
    "-gencode=arch=compute_89,code=sm_89",
    "-gencode=arch=compute_90,code=sm_90",
]

# ---------------------------------------------------------------------------
# Build extension
# ---------------------------------------------------------------------------
setup(
    name="cute_flash_attn",
    ext_modules=[
        cpp_extension.CUDAExtension(
            name="cute_flash_attn",
            sources=sources,
            include_dirs=include_dirs,
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17", "-fopenmp"],
                "nvcc": cuda_flags,
            },
        )
    ],
    cmdclass={"build_ext": cpp_extension.BuildExtension},
    python_requires=">=3.8",
)
