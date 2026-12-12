"""Built-in pipeline stages.

Importing this package registers the stages in :data:`topolux.core.registry.STAGES`.
Third-party stages register through the ``topolux.stages`` entry-point group.
"""

from topolux.stages import adjust, control, dense, dsm, dtm, georef, gnss, importer, mesh, ortho, report, sfm  # noqa: F401,I001
from topolux.stages._util import file_signature

__all__ = ["file_signature"]
