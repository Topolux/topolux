"""3D drawing on the textured mesh and on the oblique photos.

:class:`MeshIndex` casts rays on a mesh and snaps to its corners and edges,
:class:`PhotoRays` turns a click in a photo into a point on the mesh and
shows a point in every photo that sees it, :mod:`topolux.draw3d.tools`
holds the building tools (right angles, rectangles, shared walls, heights)
and :func:`add_template` the cadastre layers. The drawings go to the
project's vector layers (:class:`topolux.digitize.VectorStore`).
"""

from __future__ import annotations

from topolux.draw3d.cadastre import TEMPLATES, add_template
from topolux.draw3d.index import SNAP_KINDS, MeshIndex, Snap, feature_edges, read_textured_obj, region_mask
from topolux.draw3d.photos import PhotoRays, Pick, View
from topolux.draw3d.render import Viewpoint, render_view
from topolux.draw3d.tools import (
    footprint,
    lock_parallel,
    lock_right_angle,
    main_direction,
    rectangle,
    rectangle_through,
    set_heights,
    share_walls,
    square,
)

__all__ = ["SNAP_KINDS", "TEMPLATES", "MeshIndex", "PhotoRays", "Pick", "Snap", "View", "Viewpoint",
           "add_template", "feature_edges", "footprint", "lock_parallel", "lock_right_angle", "main_direction",
           "read_textured_obj", "rectangle", "rectangle_through", "region_mask", "render_view", "set_heights",
           "share_walls", "square"]
