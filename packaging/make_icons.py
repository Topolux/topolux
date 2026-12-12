"""Write the application icons (ICO for Windows, ICNS for macOS, PNG for Linux) from the 512 px PNG."""

import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def main(out: str = "build/icons") -> None:
    dst = ROOT / out
    dst.mkdir(parents=True, exist_ok=True)
    im = Image.open(ROOT / "docs" / "assets" / "topolux-icon-512.png").convert("RGBA")
    im.save(dst / "topolux.ico", sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])
    im.save(dst / "topolux.icns")
    im.resize((256, 256), Image.LANCZOS).save(dst / "topolux.png")
    print(f"icons in {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:])
