# Install

Topolux needs Python 3.10 or newer. Structure from Motion runs in
[COLMAP](https://colmap.github.io) 3.9 or newer, which is installed
separately. Everything else is in the Python package.

## Prebuilt wheels

Wheels for Linux (x86_64), Windows (AMD64) and macOS (Apple silicon) are
attached to each [release](https://github.com/Topolux/topolux/releases).
They include the compiled core with OpenMP.

```
pip install "topolux-1.0.0-cp312-cp312-win_amd64.whl[geo,gui]"
```

Extras:

| Extra | Adds |
|-------|------|
| `geo` | pyproj for coordinate systems (needed for any CRS other than a local frame). |
| `gui` | PySide6 for the desktop interface. |
| `dev` | pytest and build tools for development. |

## From source

A C++17 compiler and CMake 3.24 or newer:

```
pip install ".[geo,gui]"
```

Without a compiler the build stops; set `TOPOLUX_NATIVE=0` at run time to
use the NumPy kernels of an installed copy without the compiled core.

On Windows, use the "x64 Native Tools" prompt of Visual Studio 2019 or newer.
On macOS, OpenMP comes from Homebrew (`brew install libomp`).

## COLMAP

- Linux: the distribution package (`apt install colmap`) or a build from source.
- Windows: the release zip from the COLMAP site; add its folder to `PATH` or
  set `[sfm] colmap = "C:/COLMAP/COLMAP.bat"`.
- macOS: `brew install colmap`.

Dense matching (PatchMatch stereo) needs a COLMAP build with CUDA and an
NVIDIA GPU. Without one the DSM is made from the tie points, which is fine
for flat terrain and quick checks. Check what was found:

```
topolux doctor
```

## Docker

The image is built on the official COLMAP image (CUDA build), so nothing else
is needed:

```
docker run --rm -v "$PWD/survey:/data" ghcr.io/topolux/topolux run
```

The project folder is mounted at `/data`, which is the working directory.
With the NVIDIA container toolkit, add `--gpus all` to use the GPU for
feature extraction, matching and dense matching. Without a GPU the image
still runs on the CPU.

Build it yourself with `docker build -t topolux .`.
