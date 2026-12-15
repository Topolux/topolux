"""Built-in pipeline stages.

Importing this package registers the stages in :data:`topolux.core.registry.STAGES`.
Third-party stages register through the ``topolux.stages`` entry-point group.
"""

from topolux.stages import (  # noqa: F401
    adjust,
    check,
    classify,
    clouds,
    contours,
    control,
    dense,
    dsm,
    dtm,
    frames,
    georef,
    gnss,
    importer,
    mesh,
    multispectral,
    ortho,
    report,
    sfm,
    splat,
    targets,
    thermal,
    tiles3d,
)
from topolux.stages._util import file_signature

__all__ = ["file_signature"]
