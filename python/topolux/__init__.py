"""Topolux: open-source photogrammetry.

The top-level package stays light; heavy modules load on first use.
"""

__version__ = "1.11.0"

__all__ = ["Project", "run", "__version__"]


def __getattr__(name):
    if name in ("Project", "run"):
        from topolux import api

        return getattr(api, name)
    raise AttributeError(f"module 'topolux' has no attribute {name!r}")
