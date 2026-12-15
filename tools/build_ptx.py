"""Compile the CUDA kernels of Topolux to PTX.

    python tools/build_ptx.py           # writes python/topolux/dense/census_sgm.ptx
    python tools/build_ptx.py --check   # exit 1 if the committed PTX is out of date

The PTX ships in the package and is loaded through the NVIDIA driver, which
compiles it for the GPU it finds; users need no CUDA toolkit. Compiling needs
NVRTC from the pip package ``nvidia-cuda-nvrtc-cu12`` at the version pinned
in the ``dev`` extra (PTX ISA 8.0, NVIDIA driver 525 or newer), so the output
is the same on every machine. No GPU is needed to compile.
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "cpp" / "cuda" / "sgm_cuda.cu"
TARGET = ROOT / "python" / "topolux" / "dense" / "census_sgm.ptx"
OPTIONS = ["--gpu-architecture=compute_52", "--std=c++14"]
NVRTC_VERSION = (12, 0)


def source_text(path: Path = SOURCE) -> str:
    """The kernel source with its local includes inlined (NVRTC gets one translation unit)."""
    out = []
    for line in path.read_text().splitlines():
        m = re.match(r'\s*#include\s+"([^"]+)"', line)
        if m:
            out.append(source_text((path.parent / m.group(1)).resolve()))
        else:
            out.append(line)
    return "\n".join(out) + "\n"


def find_nvrtc() -> str | None:
    """Path of the NVRTC library of the nvidia-cuda-nvrtc-cu12 package, or None."""
    try:
        import nvidia.cuda_nvrtc as pkg
    except ImportError:
        return None
    roots = list(getattr(pkg, "__path__", []))
    pats = ["lib/libnvrtc.so.12", "bin/nvrtc64_120_0.dll", "bin/nvrtc64_12*.dll"]
    for root in roots:
        for pat in pats:
            hits = sorted(glob.glob(os.path.join(root, pat)))
            if hits:
                return hits[0]
    return None


def compile_ptx(src: str, lib_path: str) -> str:
    lib = ctypes.CDLL(lib_path)
    major, minor = ctypes.c_int(), ctypes.c_int()
    lib.nvrtcVersion(ctypes.byref(major), ctypes.byref(minor))
    if (major.value, minor.value) != NVRTC_VERSION:
        raise RuntimeError(f"NVRTC {major.value}.{minor.value} found, {NVRTC_VERSION[0]}.{NVRTC_VERSION[1]} needed "
                           "(pip install -e .[dev])")
    prog = ctypes.c_void_p()
    _check(lib, lib.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), b"sgm_cuda.cu", 0, None, None))
    opts = (ctypes.c_char_p * len(OPTIONS))(*[o.encode() for o in OPTIONS])
    res = lib.nvrtcCompileProgram(prog, len(OPTIONS), opts)
    if res != 0:
        size = ctypes.c_size_t()
        lib.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
        buf = ctypes.create_string_buffer(size.value)
        lib.nvrtcGetProgramLog(prog, buf)
        raise RuntimeError("NVRTC compile failed:\n" + buf.value.decode(errors="replace"))
    size = ctypes.c_size_t()
    _check(lib, lib.nvrtcGetPTXSize(prog, ctypes.byref(size)))
    buf = ctypes.create_string_buffer(size.value)
    _check(lib, lib.nvrtcGetPTX(prog, buf))
    lib.nvrtcDestroyProgram(ctypes.byref(prog))
    return buf.value.decode()


def _check(lib, res: int) -> None:
    if res != 0:
        lib.nvrtcGetErrorString.restype = ctypes.c_char_p
        raise RuntimeError(f"NVRTC error {res}: {lib.nvrtcGetErrorString(res).decode()}")


def build() -> str:
    lib = find_nvrtc()
    if lib is None:
        raise RuntimeError("NVRTC not found; pip install 'nvidia-cuda-nvrtc-cu12==12.0.76'")
    return compile_ptx(source_text(), lib)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="only compare with the committed PTX")
    a = ap.parse_args(argv)
    ptx = build()
    if a.check:
        same = TARGET.exists() and TARGET.read_text() == ptx
        print("PTX is up to date" if same else f"{TARGET} is out of date: run tools/build_ptx.py")
        return 0 if same else 1
    TARGET.write_text(ptx)
    print(f"wrote {TARGET} ({len(ptx)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
