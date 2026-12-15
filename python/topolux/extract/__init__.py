"""Semi-automatic building extraction: candidates that the operator accepts, corrects or rejects.

* :func:`find_footprints`: footprint candidates from the DSM, the DTM and
  the classified cloud (roof outlines, squared);
* :func:`model`: the outline moved onto the facade planes (eaves taken
  off), roof planes and an LOD2 solid;
* :class:`CandidateStore`: the candidates of a project with their status;
* :func:`write_cityjson`, :func:`write_obj`, :func:`write_dxf`: LOD2 output.

Everything is rule-based (no trained model). See ``docs/extract.md``.
"""

from topolux.extract.building import Building, Settings, model
from topolux.extract.candidates import Candidate, CandidateStore, find
from topolux.extract.footprints import Footprint, find_footprints
from topolux.extract.writers import write, write_cityjson, write_dxf, write_obj

__all__ = ["Building", "Candidate", "CandidateStore", "Footprint", "Settings", "find", "find_footprints", "model",
           "write", "write_cityjson", "write_dxf", "write_obj"]
