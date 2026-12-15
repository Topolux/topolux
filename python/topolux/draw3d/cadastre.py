"""Ready-made layers for cadastre renewal: buildings, parcel boundaries, walls, roads.

Layer names stay in plain ASCII capitals so that DXF readers (Netcad,
AutoCAD, QGIS) keep them as they are. The Turkish set uses the names and
attributes usual in Turkish cadastre work.
"""

from __future__ import annotations

TEMPLATES = {
    "en": [
        ("BUILDING", "Polygon", "#ff5a5f", {"type": "TEXT", "floors": "INTEGER", "height_m": "REAL",
                                             "block": "TEXT", "parcel": "TEXT", "note": "TEXT"}),
        ("PARCEL", "Polygon", "#ffb020", {"block": "TEXT", "parcel": "TEXT", "district": "TEXT", "note": "TEXT"}),
        ("WALL", "LineString", "#c77dff", {"type": "TEXT", "height_m": "REAL", "note": "TEXT"}),
        ("FENCE", "LineString", "#5fd068", {"type": "TEXT", "note": "TEXT"}),
        ("ROAD", "LineString", "#3fa7ff", {"name": "TEXT", "type": "TEXT", "note": "TEXT"}),
        ("POINT", "Point", "#f4e04d", {"code": "TEXT", "note": "TEXT"}),
    ],
    "tr": [
        ("BINA", "Polygon", "#ff5a5f", {"tur": "TEXT", "kat": "INTEGER", "yukseklik_m": "REAL",
                                         "ada": "TEXT", "parsel": "TEXT", "aciklama": "TEXT"}),
        ("PARSEL", "Polygon", "#ffb020", {"ada": "TEXT", "parsel": "TEXT", "mahalle": "TEXT", "aciklama": "TEXT"}),
        ("DUVAR", "LineString", "#c77dff", {"tur": "TEXT", "yukseklik_m": "REAL", "aciklama": "TEXT"}),
        ("CIT", "LineString", "#5fd068", {"tur": "TEXT", "aciklama": "TEXT"}),
        ("YOL", "LineString", "#3fa7ff", {"ad": "TEXT", "tur": "TEXT", "aciklama": "TEXT"}),
        ("NOKTA", "Point", "#f4e04d", {"kod": "TEXT", "aciklama": "TEXT"}),
    ],
}


def add_template(store, language: str = "en") -> list[str]:
    """Add the cadastre layers that the store does not have yet; returns the names added."""
    lang = str(language).lower()[:2]
    if lang not in TEMPLATES:
        raise ValueError(f"no cadastre template for {language!r} (use {', '.join(TEMPLATES)})")
    have = {n.lower() for n in store.names()}
    added = []
    for name, geom, color, fields in TEMPLATES[lang]:
        if name.lower() in have:
            continue
        store.add_layer(name, geom, color, fields, save=False)
        added.append(name)
    if added:
        store.save()
    return added
