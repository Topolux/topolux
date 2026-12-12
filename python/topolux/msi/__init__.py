"""Multispectral processing: band grouping, radiometric calibration, band
alignment and reflectance maps with vegetation indices.

A multispectral camera writes one image per band for each exposure
(a *capture*). Structure from Motion runs on one reference band; the other
bands are aligned to it, calibrated to reflectance and rendered with the
same camera poses and surface model.
"""

from topolux.msi.bands import Capture, band_of, group_captures, read_xmp
from topolux.msi.indices import INDICES, evaluate_index

__all__ = ["Capture", "INDICES", "band_of", "evaluate_index", "group_captures", "read_xmp"]
