# 3D drawing

Topolux draws points, lines and polygons in 3D, on the textured mesh and
on the original photos, in place of stereo plotting. It is made for
cadastre renewal and building surveys from oblique flights: building
outlines, roof edges, walls, fences and parcel corners are drawn where they
can be seen best, and go into the same vector layers as the map drawings
(see [vector digitizing](digitize.md)), with their heights, ready for
GeoPackage and DXF.

It needs a processed project with a mesh (`mesh/mesh.obj`, made by the
`mesh` step; oblique blocks get a full 3D mesh by default, see
[oblique and multi-camera](oblique.md)). Drawing on photos needs the
aligned photos as well.

## How a click becomes a 3D point

- **On the mesh:** the click is a ray from the eye through the screen,
  cut with the mesh.
- **On a photo:** the click is a ray from the camera centre through that
  pixel, with the lens distortion and rolling shutter of the adjusted
  camera, cut with the mesh. The point is then shown in every other photo
  that sees it, with a check that the mesh does not hide it there, so it
  can be checked and corrected from another side.

The ray tests run in the compiled core on a bounding volume hierarchy
(about 0.4 s to build for a mesh of one million faces); a NumPy version
gives the same results where the core is missing.

**Snapping** pulls a click onto something already there:

1. a vertex of a drawn shape within 10 pixels of the click,
2. a corner of the mesh (a vertex where its feature edges meet) within 10
   pixels and visible from the eye,
3. otherwise the nearest drawn edge or mesh feature edge around the
   point where the ray hit the mesh, within the same 10 pixels measured at
   that distance.

A snapped point is shown with its kind (vertex, corner, edge or surface).

## Building tools

- **Right angle:** each new vertex of a line or polygon is turned so that
  it makes a right angle with the edge before it, or runs parallel to it
  when that is nearer. A vertex snapped to a drawn vertex or mesh corner is
  left where it is.
- **Rectangle:** two clicks give one edge, the third the width; the
  rectangle is finished at once.
- **Square corners on finish:** a polygon is made right-angled around its
  main direction when it is finished; three corners complete a rectangle.
- **Shared walls:** corners closer than 0.3 m to a corner or wall of a
  neighbouring building are moved onto it, so that neighbours share their
  wall without a gap or an overlap.
- **Heights:** the vertices keep the height of the mesh (roof edges), or
  take it from the DSM, or from the DTM (the footprint on the ground).

## Opening part of a large mesh

The viewer draws the mesh in software, on the processor, with no graphics
card needed: about 0.2 s per picture for a mesh of one million faces at
1280 × 800 pixels (half the resolution while the view is moving). For a
large town, open only the part being drawn:

- **Processing area:** the `[project] boundary` polygon (see
  [terrain products](terrain.md)).
- **View:** what is on the screen now.
- In the command line and in Python, also a box `xmin,ymin,xmax,ymax` or a
  polygon.

## Cadastre layers

**Cadastre layers** adds ready-made layers, in Turkish or English:

| Turkish | English | Shape | Fields |
|---------|---------|-------|--------|
| BINA | BUILDING | polygon | type, floors, height, block, parcel, note |
| PARSEL | PARCEL | polygon | block, parcel, district, note |
| DUVAR | WALL | line | type, height, note |
| CIT | FENCE | line | type, note |
| YOL | ROAD | line | name, type, note |
| NOKTA | POINT | point | code, note |

The Turkish fields are `tur`, `kat`, `yukseklik_m`, `ada`, `parsel`,
`mahalle`, `ad`, `kod` and `aciklama`. Layer names are plain capitals so
that CAD programs keep them as they are. Export writes the shapes in 3D:
as 3D polylines and points on these layers in DXF, and as Z geometries
with the attribute table in GeoPackage. The files follow the usual DXF and
GeoPackage formats; the tests read them back with Topolux's own readers.
They have not been tried in Netcad itself yet.

## In the desktop interface

**3D drawing** (Turkish **3B çizim**) in the side bar:

- **Open** loads the mesh, all of it, the processing area or the current
  view, and chooses the layer to draw on. **Cadastre layers** adds the
  layers above.
- Left-drag turns the view around, right-drag moves it, the wheel zooms
  toward the point under the mouse. **Reset view** looks at the whole mesh
  again.
- Click to place vertices; **Finish** (Enter) ends the shape,
  **Undo point** (Backspace) removes the last vertex, **Cancel** (Esc)
  starts again. A point layer takes one click.
- The tool, **Snap**, **Right angle**, **Square corners on finish**,
  **Shared walls** and the source of the heights are in the row above the
  view.
- The panel on the right lists the photos that see the last point, best
  first, with their distance and viewing angle. Choosing one shows the
  photo with the point and the shape so far; clicks on the photo add
  vertices in the same way as clicks on the mesh.

The finished shapes appear on the map page and in its attribute table at
once.

## Command line

```
topolux draw template --lang tr -c survey                 # cadastre layers
topolux draw render view.jpg --yaw 30 --pitch 40 --region boundary -c survey
topolux draw pick DJI_0123.JPG 2210.5 1407 -c survey      # 3D point at a pixel
topolux draw views 452355.2,4541312.8,118.4 -c survey     # photos that see a point
topolux draw add BINA --px DJI_0123.JPG:2210,1407 --px DJI_0123.JPG:2630,1390 \
    --px DJI_0123.JPG:2655,1810 --px DJI_0123.JPG:2240,1835 --square --share 0.3 \
    --attr kat=2 -c survey
topolux draw add DUVAR --xyz 452300,4541250,96.1 --xyz 452318,4541251,96.3 --snap 0.2 -c survey
topolux draw rect BINA 452340,4541300,0 452352,4541300,0 --width 9 --height dtm -c survey
topolux vector export kadastro.dxf --layers BINA,DUVAR -c survey
```

Photo clicks are `PHOTO:u,v` in pixels from the top left. `--snap-px`
snaps photo clicks to corners and edges (8 pixels by default), `--snap`
moves any vertex to a drawn vertex, mesh corner or edge within that many
metres. `--height dsm` or `dtm` replaces the heights.

## Python

```python
from topolux.api import Project

p = Project("survey")
p.add_cadastre_layers("tr")
pick = p.pick("DJI_0123.JPG", 2210.5, 1407)      # Pick: point, kind ("vertex", "corner", "edge", "surface"), distance
for view in p.views(pick.point)[:5]:             # photos that see it, best first
    print(view.name, view.u, view.v, view.angle)
p.draw("BINA", corners, {"kat": 2}, square=True, share=0.3)
p.draw("DUVAR", wall, snap=0.2, height="dsm")
index = p.mesh_index(region="boundary")           # MeshIndex: raycast, snap, crop
```

`topolux.draw3d.render_view(index, Viewpoint.fit(index), 1280, 800)`
returns a picture, a depth map and the face under each pixel.

## Accuracy

On the synthetic town in the tests (one nadir and four 45° oblique photos,
camera 37 to 75 m from the buildings), roof corners picked in the photos
with a half-pixel click error land 6 mm from the true corner on average
and 9 mm at most; with snapping, a click within 8 pixels of a corner gives
the corner of the mesh exactly. On real data the result depends on how
well the mesh follows the building: an edge rounded off by the meshing is
better picked in a photo, where the ray is cut with the mesh close to the
edge, than on the mesh itself.
