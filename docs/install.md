# Install

Topolux needs Python 3.10 or newer. Structure from Motion runs in
[COLMAP](https://colmap.github.io). `pip install topolux` brings
[pycolmap](https://colmap.github.io/pycolmap/), the Python build of COLMAP,
so SfM works right after installing with nothing else to set up. See
[COLMAP](#colmap) for the GPU build.

## Prebuilt wheels

Wheels for Linux (x86_64), Windows (AMD64) and macOS (Apple silicon) are
attached to each [release](https://github.com/Topolux/topolux/releases).
They include the compiled core with OpenMP.

```
pip install "topolux-1.3.0-cp312-cp312-win_amd64.whl[geo,gui]"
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

Nothing has to be installed by hand. Topolux uses the first of these that it
finds:

1. `[sfm] colmap` in the project, when it names a program or a folder;
2. `colmap` on the `PATH`;
3. the COLMAP that Topolux downloaded (see below);
4. a usual install folder, such as `C:\COLMAP` on Windows;
5. pycolmap, which comes with Topolux. It runs on the CPU, so feature
   matching is slower and dense matching is off (the DSM is made from the
   tie points).

**Windows with an NVIDIA GPU:** the first run that reaches SfM downloads the
official COLMAP build with CUDA (about 450 MB) from the COLMAP release page
into `%LOCALAPPDATA%\Topolux\colmap` and uses it from then on. The desktop
interface offers the same download, with a progress bar, when it starts,
and its **COLMAP** button shows which COLMAP is in use. To do it ahead of
time from a terminal:

```
topolux setup colmap              # CUDA build when an NVIDIA GPU is present
topolux setup colmap --cuda no    # the build without CUDA
topolux setup colmap --remove     # delete the downloaded copy
```

Set `[sfm] auto_download = false`, or the environment variable
`TOPOLUX_NO_DOWNLOAD=1`, to stop the automatic download.
`TOPOLUX_HOME` moves the Topolux data folder.

**Linux and macOS:** pycolmap covers SfM. For dense matching install COLMAP
with CUDA from the distribution or conda-forge (`apt install colmap`,
`conda install -c conda-forge colmap`), or use the Docker image; on macOS,
`brew install colmap`.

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
