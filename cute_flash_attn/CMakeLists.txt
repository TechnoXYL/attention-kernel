cmake_minimum_required(VERSION 3.18)
project(cute_flash_attn LANGUAGES CXX CUDA)

# ---------------------------------------------------------------------------
# Find PyTorch
# ---------------------------------------------------------------------------
find_package(Torch REQUIRED)

# ---------------------------------------------------------------------------
# Find CUTLASS (required for CuTe headers)
# ---------------------------------------------------------------------------
# Set CUTLASS path via -DCUTLASS_PATH=/path/to/cutlass or env var
if(NOT DEFINED CUTLASS_PATH)
    if(DEFINED ENV{CUTLASS_PATH})
        set(CUTLASS_PATH $ENV{CUTLASS_PATH})
    else()
        message(FATAL_ERROR
            "CUTLASS_PATH not set. Please set -DCUTLASS_PATH=/path/to/cutlass "
            "or export CUTLASS_PATH=/path/to/cutlass\n"
            "Download CUTLASS from: https://github.com/NVIDIA/cutlass")
    endif()
endif()

message(STATUS "Using CUTLASS at: ${CUTLASS_PATH}")
message(STATUS "PyTorch CUDA version: ${Torch_CUDA_VERSION}")

# ---------------------------------------------------------------------------
# CUDA architecture flags
# ---------------------------------------------------------------------------
set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90")
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# ---------------------------------------------------------------------------
# Compiler flags
# ---------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CUDA_NVCC_FLAGS
    ${CUDA_NVCC_FLAGS}
    -O3
    --use_fast_math
    --expt-relaxed-constexpr
    --expt-extended-lambda
    -Xcompiler -fopenmp
)

# SM90 specific flags for H100
if("90" IN_LIST CMAKE_CUDA_ARCHITECTURES)
    set(CUDA_NVCC_FLAGS ${CUDA_NVCC_FLAGS} -DCUTE_SM90_SUPPORTED)
endif()

# ---------------------------------------------------------------------------
# Include directories
# ---------------------------------------------------------------------------
set(CUTE_INCLUDE_DIRS
    ${CUTLASS_PATH}/include
    ${CMAKE_SOURCE_DIR}/include
)

# ---------------------------------------------------------------------------
# Library
# ---------------------------------------------------------------------------
file(GLOB_RECURSE SOURCES ${CMAKE_SOURCE_DIR}/src/*.cu)

add_library(cute_flash_attn SHARED ${SOURCES})
target_include_directories(cute_flash_attn PRIVATE ${CUTE_INCLUDE_DIRS})
target_link_libraries(cute_flash_attn PRIVATE ${TORCH_LIBRARIES})

# Set output name to match Python import
set_target_properties(cute_flash_attn PROPERTIES
    PREFIX ""
    SUFFIX "${CMAKE_SHARED_LIBRARY_SUFFIX}"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/build"
)

# ---------------------------------------------------------------------------
# Install
# ---------------------------------------------------------------------------
install(TARGETS cute_flash_attn
    LIBRARY DESTINATION ${CMAKE_SOURCE_DIR}/cute_flash_attn
)
