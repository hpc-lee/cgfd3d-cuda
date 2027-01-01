import glob
import os
import shlex
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

from setuptools import Extension, find_packages, setup
from setuptools.command.build_ext import build_ext

import pybind11


def _detect_cudahome():
    env = os.environ.get("CUDAHOME")
    if env:
        return env
    candidates = ["/usr/local/cuda"]
    candidates += sorted(glob.glob("/usr/local/cuda-12*"), reverse=True)
    candidates += sorted(glob.glob("/usr/local/cuda-*"), reverse=True)
    nvcc = shutil.which("nvcc")
    if nvcc:
        candidates.append(
            os.path.dirname(os.path.dirname(os.path.realpath(nvcc)))
        )
    for path in candidates:
        if os.path.isfile(os.path.join(path, "bin", "nvcc")):
            return os.path.normpath(path)
    raise RuntimeError("Could not locate CUDA toolkit (bin/nvcc); set CUDAHOME")


def _detect_mpi_home():
    env = os.environ.get("MPI_HOME")
    if env:
        return env
    candidates = [
        "/opt/hpcx/ompi",
        "/usr/lib/x86_64-linux-gnu/openmpi",
        "/data/apps/openmpi/4.1.5-cuda-aware",
    ]
    for tool in ("mpirun", "mpicc"):
        exe = shutil.which(tool)
        if exe:
            prefix = os.path.dirname(os.path.dirname(os.path.realpath(exe)))
            if prefix not in candidates:
                candidates.append(prefix)
    for path in candidates:
        if os.path.isfile(os.path.join(path, "include", "mpi.h")):
            return os.path.normpath(path)
    raise RuntimeError("Could not locate OpenMPI (include/mpi.h); set MPI_HOME")


CUDAHOME = _detect_cudahome()
SMCODE = os.environ.get("SMCODE", "sm_86")
MPI_HOME = _detect_mpi_home()
NVCC = os.path.join(CUDAHOME, "bin", "nvcc")

HOST_SOURCES = [
    "src_cuda/bindings/torch_tensor.cpp",
    "src_cuda/pybind_module.cpp",
]
CUDA_SOURCES = sorted(glob.glob("src_cuda/cuda/*.cu"))


class CudaBuildExt(build_ext):
    def build_extensions(self):
        for ext in self.extensions:
            obj_dir = os.path.join(self.build_temp, "cuda_objs")
            os.makedirs(obj_dir, exist_ok=True)
            include_dirs = [
                "src_cuda/include",
                "src_cuda/cuda",
                os.path.join(CUDAHOME, "include"),
                os.path.join(MPI_HOME, "include"),
            ]
            nvcc_extra = shlex.split(os.environ.get("CGFD3D_NVCC_EXTRA", ""))

            def compile_one(src):
                obj = os.path.join(
                    obj_dir, os.path.basename(src).replace(".cu", ".o")
                )
                cmd = [
                    NVCC, "-O3", "-std=c++17", "-arch=" + SMCODE, "-w",
                    "-Xcompiler", "-fPIC",
                ]
                for inc in include_dirs:
                    cmd += ["-I", inc]
                if os.path.basename(src) in ("medium_gpu.cu",
                                             "source_gpu.cu"):
                    cmd += ["--fmad=false"]
                cmd += nvcc_extra
                cmd += ["-c", src, "-o", obj]
                subprocess.check_call(cmd)
                return obj

            with ThreadPoolExecutor(
                max_workers=min(max(len(CUDA_SOURCES), 1), os.cpu_count() or 1)
            ) as pool:
                ext.extra_objects.extend(pool.map(compile_one, CUDA_SOURCES))
        super().build_extensions()


ext_modules = [
    Extension(
        "cgfd3d._cuda",
        sources=HOST_SOURCES,
        depends=CUDA_SOURCES,
        include_dirs=[
            "src_cuda/include",
            "src_cuda/cuda",
            "src_cuda/bindings",
            os.path.join(MPI_HOME, "include"),
            pybind11.get_include(),
        ],
        language="c++",
        extra_compile_args=["-std=c++17", "-O3"],
        library_dirs=[
            os.path.join(CUDAHOME, "lib64"),
            os.path.join(MPI_HOME, "lib"),
        ],
        libraries=["cudart", "mpi"],
        extra_link_args=[
            "-Wl,-rpath," + os.path.join(CUDAHOME, "lib64"),
            "-Wl,-rpath," + os.path.join(MPI_HOME, "lib"),
            "-L" + os.path.join(CUDAHOME, "lib64"),
            "-L" + os.path.join(MPI_HOME, "lib"),
            "-lcudart", "-lmpi",
        ],
    )
]

setup(
    name="cgfd3d",
    version="0.1.0",
    description="3D curvilinear-grid elastic wave simulator (CUDA, Python + C++)",
    packages=find_packages(),
    ext_modules=ext_modules,
    cmdclass={"build_ext": CudaBuildExt},
    python_requires=">=3.8",
)
