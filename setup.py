#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
from pathlib import Path

import torch
from setuptools import setup


def _candidate_cuda_homes(cuda_version: str) -> list[Path]:
    major, _, minor = cuda_version.partition(".")
    candidates: list[Path] = []

    exact = Path(f"/usr/local/cuda-{major}.{minor}") if minor else None
    if exact is not None:
        candidates.append(exact)

    candidates.extend(
        sorted(
            Path("/usr/local").glob(f"cuda-{major}.*"),
            reverse=True,
        )
    )
    candidates.append(Path(f"/usr/local/cuda-{major}"))
    candidates.append(Path("/usr/local/cuda"))
    return candidates


def _configure_cuda_home() -> None:
    if os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH"):
        return

    cuda_version = getattr(torch.version, "cuda", None)
    if not cuda_version:
        return

    for candidate in _candidate_cuda_homes(cuda_version):
        if not candidate.exists():
            continue
        os.environ["CUDA_HOME"] = candidate.as_posix()
        os.environ["CUDA_PATH"] = candidate.as_posix()
        bin_path = (candidate / "bin").as_posix()
        os.environ["PATH"] = (
            bin_path
            if not os.environ.get("PATH")
            else f"{bin_path}:{os.environ['PATH']}"
        )
        break


_configure_cuda_home()

from torch.utils.cpp_extension import BuildExtension, CUDAExtension

os.path.dirname(os.path.abspath(__file__))

setup(
    name="diff_gaussian_rasterization",
    packages=['diff_gaussian_rasterization'],
    ext_modules=[
        CUDAExtension(
            name="diff_gaussian_rasterization._C",
            sources=[
            "cuda_rasterizer/rasterizer_impl.cu",
            "cuda_rasterizer/forward.cu",
            "cuda_rasterizer/backward.cu",
            "rasterize_points.cu",
            "ext.cpp"],
            extra_compile_args={"nvcc": ["-I" + os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_party/glm/")]})
        ],
    cmdclass={
        'build_ext': BuildExtension
    }
)
