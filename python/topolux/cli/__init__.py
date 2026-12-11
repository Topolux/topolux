"""Command-line interface."""

import argparse

from topolux import __version__


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="topolux",
        description="Open-source photogrammetry suite (pre-alpha).",
    )
    parser.add_argument("--version", action="version", version=f"topolux {__version__}")
    parser.parse_args(argv)
    parser.print_help()
    return 0
