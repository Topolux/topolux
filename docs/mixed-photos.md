# Mixed photo sets in one project

A project can hold photos taken in different ways: an aerial flight with RTK
positions and ground photos without positions, nadir and oblique flights,
interior and exterior photos in the same folder, several flights on
different days. Topolux aligns them together without sorting by hand, keeps
every part that aligns, and puts the parts in one coordinate system.

## Which photos are matched

Matching every photo with every other is only practical up to a few
hundred photos (`[sfm] pairing = "exhaustive"`, and `auto` up to 300).
Larger sets are matched by a mix of strategies, so photos that have no
position still find their neighbours:

| Strategy | Pairs | When |
| --- | --- | --- |
| Positions | Each photo with its nearest photos by GPS or RTK position (`neighbors`). | Photos with a position. |
| Similar photos | Each photo with the photos that look most alike (`retrieval_neighbors`), from visual words of their SIFT features, learned from the project's own features and weighted by how rare they are. | Every photo of a large set. |
| Shooting order | Each photo with the next ones in its folder, by time and name (`sequential_overlap`). | Photos without a position; video frames. |
| Bridges | Each photo without a position with the positioned photos most like it. | Sets where only some photos have positions. |

When every photo has a position, only positions are used. When some photos
have none, the run uses positions for those that have one, similarity for
all, and shooting order and bridges for the others (`spatial+similar` in
the SfM metrics).

## Every aligned part is kept

When the photos do not all connect, the alignment gives several separate
models. Topolux keeps all of them, largest first. `sfm/models.json` lists
each model's photos per folder and the photos that aligned in none, and the
log names them.

The georeferencing step then joins the further models to the main one, in
two ways:

- **Shared marks:** three or more control, check or tie points
  (`role = "mtp"`) marked in photos of both models. The models are joined
  by a similarity transform on the marks when they are not on one line and
  fit within 2 % of their size.
- **Each placed on its own:** a model with its own control points (three or
  more) or camera positions is placed in the coordinate system by itself
  and joined where it lands. So ground photos with control points on
  facades join an aerial flight with RTK positions in the same datum,
  without shared marks.

The model that leads is the largest one that can be placed in the
coordinate system on its own. `georef/accuracy.json` lists each model, how
it was joined, and the photos left out; a model that cannot be joined is
left out with a warning instead of stopping the run. Marking three tie
points visible in both parts joins it on the next run.

## Folder and file names

Folder and file names may use any letters. On Windows, where COLMAP cannot
open every such path, the photos are linked under plain names in the work
folder for the alignment, and the results keep the original names.
`TOPOLUX_ASCII_PATHS=1` does the same on other systems.
