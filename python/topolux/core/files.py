"""Small file helpers shared by the stages and stores."""

from __future__ import annotations

import os
import time
from pathlib import Path

REPLACE_WAITS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8)  # s between tries, about 2 s in all


def replace_file(src, dst) -> Path:
    """Move ``src`` over ``dst`` in one step, as :func:`os.replace`.

    On Windows a file that was just written can be held open for a moment by
    another program (a virus scanner, a search indexer, a viewer), and the
    replace then fails with "Access is denied". It is tried again a few times
    before the error is raised.
    """
    for wait in (*REPLACE_WAITS, None):
        try:
            os.replace(src, dst)
            return Path(dst)
        except PermissionError:
            if wait is None:
                raise
            time.sleep(wait)
    return Path(dst)  # not reached
