# Semi-automatic building extraction

Topolux finds buildings in a processed project and offers each one as a
**candidate**: a footprint on the walls, a roof made of planes and a closed
LOD2 solid. The operator looks at each candidate on the 3D mesh and accepts
it, rejects it or draws it again by hand. Nothing goes into a vector layer
until it is accepted. The aim is to take the routine part of cadastre work
off the operator, not to replace the check.

The method is rule-based: height models, point classes and plane
segmentation, with no trained model.

## What it needs

- the **DSM and the DTM** (the `dsm` and `dtm` steps);
- the **classified cloud** (the `classify` step) to tell buildings from
  trees; without it, trees are told apart by the roughness of the DSM;
- **oblique photos** for the walls: the facades must be in the dense cloud
  to move the edges from the roof outline onto the walls (see
  [oblique and multi-camera](oblique.md)). A nadir-only block still gives
  candidates, on the roof outline, and says so.

## How a candidate is made

1. **Footprint.** Cells at least 2.5 m above the DTM are building or
   vegetation. Cells with more vegetation than building points are taken
   out (or, with no classes, areas whose DSM is rough rather than made of
   planes). A morphological opening of 0.5 m drops thin pieces and decides
   which cells belong together; the outline is then traced on the original
   cells, so the opening does not cut the corners. The outline is
   simplified, its edges are turned to right angles along the building's
   main direction, and each edge is moved onto the median of the traced
   boundary it stands for.
2. **Walls.** The points around the footprint are split into planes by
   region growing in the compiled core (about 0.3 s for 200,000 points,
   5.5 s for a million on 4 cores; a NumPy version gives the same planes
   where the core is missing). Vertical planes that run along an edge,
   stand within 1.5 m of it and cover at least 30% of it are the walls of
   that edge. The roof outline seen from above includes the eaves; the
   edge is moved onto the wall, where the building stands on the ground,
   which is the line the cadastre draws. The walls also set the building's
   main direction, so the corners stay right angles. Edges with no facade
   points keep the roof outline and are listed.
3. **Roof.** Planes above the eaves inside the footprint are the roof
   faces. One plane is a flat or shed roof; several planes are taken as a
   convex roof (gable, hip, pyramid), where the roof is the lowest of the
   planes at each point. The roof is kept only when the roof points fit it
   (root mean square at most 0.15 m, or 2.5 times the plane tolerance);
   otherwise small planes are left out one by one and the fit is tried
   again. Roofs that still do not fit (valleys, dormers, L-shaped gables)
   become a block (LOD1) at the median roof height, and the candidate says
   so.
4. **Solid.** The ground face lies at the lowest DTM height of the
   footprint, each footprint edge gets a wall up to the roof (with a
   corner where the roof line breaks, such as a gable end), and the roof
   faces are cut at the walls, so the eaves are not part of the solid. All
   faces turn outwards and every edge is shared by two faces.
5. **Score.** From 0 to 1: how well the traced outline fills the squared
   footprint, times the share of building points among building and
   vegetation points, lowered when edges have no facade points or the roof
   was not recognised.

Accepted and rejected candidates stay in `<workdir>/extract/candidates.json`;
a new search does not offer them again. Pending candidates that a new
search finds again are replaced and keep their number.

## Accuracy on synthetic data

The tests build a town with a gable, a hip and a flat roof, each with
0.6 m eaves, facade points under the eaves as from oblique photos, a tree
and sloping ground, with 2 cm noise on a 0.1 m grid:

| | roof outline | on the walls |
|---|---|---|
| largest corner error | 0.85 m (the eaves) | under 5 mm |
| footprint area | 20 to 24% too large | within 0.5% |
| eaves found | | 0.6 m within 5 cm |

All three buildings are found, with the right roof type; the tree is left
out, with the classes and with the DSM alone. Eave and ridge heights are
within 5 cm and the volumes of the solids within 1%. With 5 cm noise on a
0.2 m grid every building is still found, corners within 15 cm. Real data
has not been measured yet.

## Command line

```
topolux extract buildings -c survey                    # find candidates (whole DSM)
topolux extract buildings --region boundary -c survey  # only the processing area
topolux extract list -c survey
topolux extract accept 1,3,5-8 -c survey               # into BUILDING or BINA (made when missing)
topolux extract accept --min-score 0.9 -c survey
topolux extract reject 2 -c survey
topolux extract export buildings.json -c survey        # CityJSON; also .obj or .dxf
```

`--min-height` (2.5 m) and `--min-area` (20 m²) set the smallest building;
`--no-walls` keeps the roof outline; `--layer` accepts into another polygon
layer. `export --status all` writes every candidate.

## Python

```python
import topolux

project = topolux.Project("survey")
new = project.extract_buildings("boundary")
for c in new:
    print(c.summary(), c.props["notes"])
project.accept_buildings(min_score=0.9)
project.reject_buildings([4])
project.export_buildings("buildings.json")     # .json, .obj or .dxf
```

The parts work on their own as well: `topolux.extract.find_footprints`,
`topolux.extract.model` (walls, roof and solid of one footprint) and
`topolux.extract.write` (CityJSON, OBJ, DXF).

## In the interface

The **Buildings** tab beside the photos on the **3D drawing** page finds
candidates (in the whole mesh, the processing area or the view, as chosen
at the top), lists them with their score, roof type, how many edges stand
on walls and their status, and draws the chosen one in white on the mesh.
**Accept** puts it into the selected polygon layer (or BUILDING / BINA),
**Reject** sets it aside, **Accept all with score at least** takes every
waiting candidate above a score, and **Write LOD2** saves the accepted
buildings.

## Output

- **Vector layer:** the footprint as a 3D polygon on the DTM, with the
  height (ridge above ground), roof type, candidate number and score. It
  goes to DXF and GeoPackage with the other layers.
- **CityJSON 2.0:** one `Building` per candidate with a `Solid` of LOD 2.2
  (1.2 for blocks), surfaces marked `GroundSurface`, `WallSurface` and
  `RoofSurface`, coordinates in millimetres and the EPSG code of the
  project.
- **OBJ:** one object per building, groups `ground`, `wall` and `roof`,
  coordinates minus a rounded origin written in the first line.
- **3D DXF:** every face as 3DFACE triangles on the layers `LOD2_ROOF`,
  `LOD2_WALL` and `LOD2_GROUND`. Not yet tried in Netcad.

## Limits

- Roofs that are not convex (valleys, dormers, L-shaped and T-shaped
  gables) are written as blocks; draw them by hand on the mesh or correct
  the block.
- Buildings that touch each other come out as one candidate when their
  roofs form one area above the DTM.
- A footprint is only as good as the DSM and the classes; check
  candidates with a low score first.
