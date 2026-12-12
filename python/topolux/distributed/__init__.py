"""Large projects in parts: split into overlapping submodels, run them in parallel, merge the products.

* :func:`split` cuts the flight into submodels by camera position and writes
  one project per submodel under ``<workdir>/submodels``;
* :func:`run_submodels` (or ``topolux worker`` on several machines that share
  the folder) processes them, each submodel claimed by one worker;
* :func:`merge` mosaics the DSMs, DTMs and orthomosaics with feathered seams
  and joins the point clouds, each submodel keeping the part of the area it
  is responsible for.
"""

from topolux.distributed.merge import merge
from topolux.distributed.partition import Box, partition
from topolux.distributed.split import split
from topolux.distributed.worker import run_submodels, status, work

__all__ = ["Box", "merge", "partition", "run_submodels", "split", "status", "work"]
