# Point classification

The `classify` stage gives every point of the dense cloud an ASPRS class and
writes `classify/cloud_classified.las`. It runs after the DTM and is on by
default; turn it off with `[classify] enabled = false`.

| Code | Class | Rule |
|------|-------|------|
| 2 | Ground | Within `ground_threshold` of the terrain model. |
| 3 | Low vegetation | Green or not a thin surface, below `low_vegetation_max` above ground. |
| 4 | Medium vegetation | The same, up to `medium_vegetation_max`. |
| 5 | High vegetation | The same, higher. |
| 6 | Building | Thin surfaces (roofs, walls), not green, at least `building_min_height` above ground, in a connected footprint of at least `building_min_area`. |
| 7 | Low noise | More than `noise_below` under the terrain, or fewer than `min_neighbours` points around it. |
| 1 | Unclassified | Everything else above ground: cars, fences, street furniture. |

## How it works

1. Height above ground comes from the DTM under each point.
2. Shape features come from the covariance of the points in a 3 x 3 x 3
   voxel neighbourhood (`voxel` sets the voxel size): scattering, the
   smallest over the largest spread, is near 0 on roofs and walls and large
   in tree crowns; linearity is large along wires and edges. The
   neighbourhoods and the 3 x 3 eigen problems run in the compiled core.
3. Colour is the excess green index `(2g - r - b) / (r + g + b)`, averaged
   over the same neighbourhood so single noisy pixels do not count.
4. Roof candidates are joined into footprints (8-connected cells); small
   footprints are dropped, so a car roof or a garden shed below the minimum
   area is not a building. Walls and roof edges in a footprint join it.

The rules need no training data. Without usable colours (for example a
thermal survey) set `green_min = 1`; vegetation is then told from buildings
by shape alone.

## Keys

| Key | Default | Meaning |
|-----|---------|---------|
| `enabled` | `true` | Run the stage. |
| `voxel` | `0.5` | Voxel size of the shape features, m. About 3 to 5 times the point spacing works well. |
| `ground_threshold` | `0.3` | m from the terrain. |
| `low_vegetation_max` | `0.5` | m above ground. |
| `medium_vegetation_max` | `2.0` | m above ground. |
| `building_min_height` | `2.0` | m above ground. |
| `building_min_area` | `15.0` | m2. |
| `linearity_max` | `0.8` | Thin lines (wires) are not buildings. |
| `scattering_max` | `0.08` | Largest thickness ratio of a surface. |
| `green_min` | `0.04` | Excess green from which a point counts as vegetation; `1` turns colour off. |
| `noise_below` | `1.0` | m under the terrain. |
| `min_neighbours` | `4` | Points in the neighbourhood below which a point is noise. |

## Outputs (`classify/`)

- `cloud_classified.las`: LAS 1.2 with colours and class codes.
- `classes_preview.png`: the class of the highest point in each DSM cell.
- `metrics.json`: points per class and fractions.
