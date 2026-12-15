# Web and 3D viewer files (glTF and 3D Tiles)

The textured mesh and the point cloud are also written as files that web maps,
3D viewers and game engines open directly:

| File | Content | Opens in |
| --- | --- | --- |
| `tiles3d/mesh.glb` | The whole textured mesh as one glTF 2.0 binary file. | Any glTF viewer: Blender, three.js and Babylon.js pages, Windows 3D Viewer, game engines. |
| `tiles3d/mesh/tileset.json` | The textured mesh as OGC 3D Tiles 1.1, with levels of detail. | CesiumJS, web maps and desktop GIS with 3D Tiles support. |
| `tiles3d/cloud/tileset.json` | The point cloud as OGC 3D Tiles 1.1, with levels of detail. | The same 3D Tiles viewers. |
| `tiles3d/tiles3d.json` | What was written: faces, points, tiles, levels, file sizes. | |

They are made by the `tiles3d` step after the mesh and the point clouds, so
changing its settings never repeats them. Every option is under
[`[tiles3d]`](configuration.md#tiles3d).

## On the Earth

3D Tiles are placed on the Earth (ECEF, WGS 84). Each tileset uses one local
east-north-up frame at the centre of the data; the root tile's transform puts
that frame in place. Every vertex and point goes there exactly through the
project's coordinate system: projected coordinates and heights to latitude,
longitude and ellipsoidal height, then to ECEF and the local frame. Map
projection scale, grid convergence and the curvature of the Earth are all
taken into account, so a tile lies where the GeoTIFFs and LAS files of the
project lie, to well below a millimetre of computation error. With a compound
coordinate system that has a vertical datum, heights are taken to the
ellipsoid through its geoid model.

3D Tiles need a coordinate system that can be placed on the Earth (EPSG or
WKT, or the local east-north-up system of a project placed by GNSS). A
close-range project with only a scale has none: then only `mesh.glb` is
written, with a warning.

`mesh.glb` is not placed on the Earth, because glTF has no coordinate system.
It is y up (x east, y up, z south) around the centre of the mesh, in metres;
`asset.extras` in the file keeps the coordinate system (`crs`) and the true
coordinates of the file's origin (`origin`, easting, northing, height), so a
point of the file is `E = origin[0] + x`, `N = origin[1] - z`,
`H = origin[2] + y`.

## Levels of detail

**Mesh:** the mesh is cut into tiles of about `faces_per_tile` faces, halving
the longest side each time. Every tile above the last level holds a
simplified copy of everything below it (vertex clustering on one grid for the
whole level, so neighbouring tiles meet without gaps), and is replaced by its
children up close (`REPLACE` refinement). The geometric error of a level is
the clustering cell, so a viewer switches to finer tiles when that size would
be visible on screen. Each tile gets its own texture: the pieces of the
atlas its faces use are cut out and packed on new pages, at full resolution
in the last level and scaled down to one page of `page_size` pixels above.

**Point cloud:** the points are sorted into the same octree as the
[3D view](viewing.md): each node holds an even selection of the points that
are not in the nodes above it, so tiles add to their parents (`ADD`
refinement) and every point is written exactly once, with its colour and its
class (`_CLASSIFICATION` attribute) when the cloud has them. By default the
classified cloud is used when there is one, else the dense cloud
(`cloud_source`).

Tiles are glTF binary files with unlit materials, so the colours of the
photos are shown as they are.

## Files made elsewhere

`topolux tiles` writes the same files for any OBJ mesh and LAS or LAZ point
cloud (or a PLY cloud with true coordinates):

```
topolux tiles -c survey                       # the project's mesh and cloud, into <workdir>/web3d
topolux tiles --mesh model.obj --cloud scan.laz --crs EPSG:5256 --out web
topolux tiles --mesh model.obj               # no coordinate system: only web3d/mesh.glb
```

An OBJ written by Topolux keeps its offset in `<name>_offset.xyz`, which is
added back. The mesh and the cloud must be in the coordinate system given
with `--crs` (by default the project's).

From Python:

```python
from topolux.export import web

summary = web.export("web", "EPSG:5256", mesh_path="model.obj", cloud_path="scan.laz")
```

## Viewing

CesiumJS loads a tileset with `Cesium.Cesium3DTileset.fromUrl("mesh/tileset.json")`;
the folder has to be served over HTTP (for example `python -m http.server`
in the `tiles3d` folder), because browsers do not load tiles from local
files. Set the viewer's terrain or globe to the ellipsoid, or to a terrain
with the same heights, so that the model does not float or sink.

## Speed and memory

Tiles of one level are written in parallel. The atlas pages kept in memory
stay within a quarter of the [memory budget](memory.md), and the point octree
is built piece by piece from the LAS file like the 3D view's, so clouds
larger than the memory are tiled too.
