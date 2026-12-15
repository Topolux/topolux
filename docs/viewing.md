# Viewing large data

The **3D** tab (point clouds) and the **3D drawing** tab (textured mesh) stay
smooth with clouds of hundreds of millions of points and meshes of tens of
millions of faces. They draw only what is visible at a useful level of
detail, read the rest from disk when the view comes to it, and keep within
the memory budget (see [memory](memory.md)).

## Renderer

| Renderer | When |
|----------|------|
| Graphics card | OpenGL 3.3 or newer works on this computer (checked once, in a separate process). Default. |
| Processor | No working OpenGL, a remote desktop without a graphics card, or chosen in **View settings**. |

If drawing on the graphics card fails while Topolux runs, it switches to the
processor for the rest of the session and the view keeps working. The info
line under the view says which renderer is in use.

`TOPOLUX_RENDERER=cpu` (or `gpu`) sets the renderer for one run, for example
on a server or in a virtual machine.

## Levels of detail for point clouds

A dense or classified cloud (PLY, LAS or LAZ) is sorted once into an octree:
each node holds an even selection of its part of the cloud, finer nodes add
the points between them, and together the nodes hold every point exactly
once. The octree is kept next to the cloud in `.topolux-view/<name>.lod`
(or in the temporary folder when that folder is read-only) and is made again
when the cloud file changes. Making it reads the cloud in chunks and, for
clouds larger than the memory budget, in tiles, so it works at any size.

While the octree is made, the view shows a thinned cloud; the info line shows
the progress. A cloud that was opened before opens at once.

The view draws the nodes that look largest on screen first, until the point
budget is reached or the points are as dense on screen as the detail asks.
Nodes are read from disk when first needed and kept in a cache sized from
the memory budget. While the view moves, a smaller budget keeps it fluid;
the full budget is drawn when it stops.

Measuring picks on the full cloud: the ray is tested against every point of
the nodes it passes through, not only against the points drawn.

## Simplified meshes

A mesh with more faces than the face budget is drawn simplified (vertices
merged on a grid, texture coordinates and colours kept), with a smaller
level while the view moves. The levels are made when first needed and kept
while the mesh is open. Snapping, right angles and every pick use the full
mesh.

## View settings

The sliders button on both tabs opens the settings; they are kept between
sessions.

| Setting | Default | Meaning |
|---------|---------|---------|
| Drawing | Automatic | Graphics card when it works, or always the graphics card or the processor |
| Detail | Balanced | Fast, Balanced or Fine: how dense points must be on screen before finer nodes are read |
| Level of detail | on | Off draws every point and face up to the budget, from the coarsest level down |
| Points at most | 3 million (graphics card), 1 million (processor) | Point budget when the view is still; 1 million / 250,000 while moving |
| Faces at most | 6 million (graphics card), 2 million (processor) | Face budget when the view is still; 2 million / 300,000 while moving |
| Round points | off | Round instead of square points (3D tab) |
| Depth shading / Shading | Automatic | Depth shading for clouds and light for untextured meshes; automatic means on with the graphics card |
| Show the texture | on | Off shows the mesh in its colours, faster on weak computers (3D drawing tab) |
| Graphics memory | 1024 MB | Graphics memory Topolux may use for points, meshes and textures; least recently used parts are freed first |

The point size slider and the colour list (photo colours, height or class)
stay on the 3D tab's toolbar and are kept with the settings.

The defaults are the fastest settings that still look right; raise the
budgets and the detail on a strong computer, lower them on a weak one.

## In Python

```python
from topolux.view import pointlod

cloud = pointlod.open_or_build("outputs/dense.ply")     # octree, made once and kept
nodes = cloud.select(eye, rotation, focal, 1920, 1080, budget=2_000_000)
xyz = cloud.read_absolute(nodes[0])                     # the points of one node
p = cloud.pick(eye, direction, tolerance=0.002)         # nearest point along a ray, full resolution
```
