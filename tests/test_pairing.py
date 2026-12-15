"""Pairs for photos taken from different places: visual words, shooting order and ties to positioned photos."""

import sqlite3

import numpy as np
from topolux.core.config import SfmSection
from topolux.core.model import ImageRecord, PositionPrior
from topolux.sfm.colmap import bridge_pairs, choose_pairs, folder_sequence_pairs
from topolux.sfm.pairs import retrieval_pairs
from topolux.sfm.words import read_descriptors, similarity_vectors


def _db(path, names, groups, rng):
    """Feature database whose photos of one group see the same features (with noise and others)."""
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT, camera_id INTEGER)")
    con.execute("CREATE TABLE descriptors (image_id INTEGER PRIMARY KEY, type INTEGER, rows INTEGER, cols INTEGER,"
                " data BLOB)")
    protos = {g: rng.integers(0, 120, (300, 128)) for g in set(groups)}
    for i, (n, g) in enumerate(zip(names, groups), 1):
        own = protos[g][rng.choice(300, 200, replace=False)] + rng.integers(0, 8, (200, 128))
        other = rng.integers(0, 120, (100, 128))  # features found in no other photo
        d = np.clip(np.concatenate([own, other]), 0, 255).astype(np.uint8)
        con.execute("INSERT INTO images VALUES (?, ?, 1)", (i, n))
        con.execute("INSERT INTO descriptors VALUES (?, 0, ?, 128, ?)", (i, len(d), d.tobytes()))
    con.commit()
    con.close()


def test_visual_words_find_photos_of_the_same_place(tmp_path):
    rng = np.random.default_rng(0)
    groups = [k % 3 for k in range(15)]
    names = [f"p{k}.jpg" for k in range(15)]
    _db(tmp_path / "database.db", names, groups, rng)
    d = read_descriptors(tmp_path / "database.db", names + ["missing.jpg"])
    assert d[0].shape == (300, 128) and d[-1].shape == (0, 128)
    vec = similarity_vectors(tmp_path / "database.db", names)
    assert np.allclose(np.linalg.norm(vec, axis=1), 1, atol=1e-5)
    pairs = retrieval_pairs(vec, 4)
    assert all(groups[a] == groups[b] for a, b in pairs)


def _rec(k, name, prior=True, t=None):
    p = PositionPrior(41.0 + k * 1e-5, 29.0, 100.0, (0.02, 0.02, 0.03)) if prior else None
    return ImageRecord(k + 1, name, name, 1, 40, 40, timestamp=t, prior=p)


def test_shooting_order_within_each_folder():
    ims = [_rec(0, "in/b.jpg", False, 30.0), _rec(1, "in/a.jpg", False, 20.0), _rec(2, "out/c.jpg", False),
           _rec(3, "in/c.jpg", False, 10.0), _rec(4, "out/d.jpg", False)]
    p = {tuple(x) for x in folder_sequence_pairs(ims, range(5), 1)}
    # in/: c (10 s), a (20 s), b (30 s); out/: c, d by name
    assert p == {(1, 3), (0, 1), (2, 4)}


def test_bridge_pairs_tie_loose_photos_to_positioned_ones():
    vec = np.eye(4)[[0, 1, 0, 1, 2]].astype(np.float32)
    p = {tuple(x) for x in bridge_pairs(vec, [2, 3], [0, 1, 4], 1)}
    assert p == {(0, 2), (1, 3)}


def test_spatial_pairing_with_photos_without_position(tmp_path, monkeypatch):
    import topolux.sfm.colmap as colmap

    monkeypatch.setattr(colmap, "EXHAUSTIVE_MAX", 10)
    rng = np.random.default_rng(1)
    names = [f"air/{k:02d}.jpg" for k in range(12)] + [f"ground/{k:02d}.jpg" for k in range(6)]
    groups = [k // 4 for k in range(12)] + [0, 0, 1, 1, 2, 2]
    _db(tmp_path / "database.db", names, groups, rng)
    ims = [_rec(k, n, n.startswith("air/"), float(k)) for k, n in enumerate(names)]
    pairs, used = choose_pairs(ims, tmp_path, SfmSection(pairing="spatial", neighbors=3, retrieval_neighbors=4,
                                                         sequential_overlap=4), db=tmp_path / "database.db")
    assert used == "spatial+similar"
    p = {tuple(x) for x in pairs}
    for g in range(12, 18):  # every ground photo is paired with air photos of its own place
        air = [a for a, b in p if b == g and a < 12]
        assert air and all(groups[a] == groups[g] for a in air)
    assert (12, 13) in p and (16, 17) in p  # and with the next photos of its folder
