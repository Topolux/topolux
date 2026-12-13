"""Pack Natural Earth 1:50m coastlines and land borders into a small npz (0.01 degree steps).

Natural Earth is in the public domain (https://www.naturalearthdata.com). The
coordinate system picker draws these lines behind the area-of-use map.

    python tools/make_world_outlines.py ne_50m_coastline.geojson \
        ne_50m_admin_0_boundary_lines_land.geojson python/topolux/gui/assets/world_outlines.npz
"""
import json
import sys

import numpy as np


def lines(path):
    out = []
    for feat in json.load(open(path))["features"]:
        g = feat["geometry"]
        parts = g["coordinates"] if g["type"] == "MultiLineString" else [g["coordinates"]]
        for part in parts:
            a = np.round(np.asarray(part, float)[:, :2] * 100).astype(np.int32)
            keep = np.ones(len(a), bool)
            keep[1:] = np.any(np.diff(a, axis=0) != 0, axis=1)
            a = a[keep]
            if len(a) >= 2:
                out.append(a)
    return out


def pack(parts):
    pts = np.concatenate(parts)
    starts = np.cumsum([0] + [len(p) for p in parts])[:-1]
    d = pts.copy()
    d[1:] -= pts[:-1]
    d[starts] = pts[starts]  # each line starts from absolute values
    return d.astype(np.int16), np.array([len(p) for p in parts], np.int32)


coast, ccount = pack(lines(sys.argv[1]))
border, bcount = pack(lines(sys.argv[2]))
np.savez_compressed(sys.argv[3], coast=coast, coast_n=ccount, border=border, border_n=bcount)
print(len(coast), len(border))
