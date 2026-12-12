"""Registers the fake SfM engine in worker processes (``TOPOLUX_PLUGINS=fake_plugin``).

The scene comes from the pickle named by ``TOPOLUX_FAKE_SCENE``.
"""

import os
import pickle

from synthetic import FakeSfm
from topolux.core.registry import SFM_BACKENDS

if os.environ.get("TOPOLUX_FAKE_SCENE"):
    with open(os.environ["TOPOLUX_FAKE_SCENE"], "rb") as fh:
        FakeSfm.scene = pickle.load(fh)
if "fake" not in SFM_BACKENDS._items:
    SFM_BACKENDS.register("fake")(FakeSfm)
