# Plugins

Topolux finds stages, engines and file readers through Python entry points,
so a separate package can add one without changing Topolux.

| Entry point group | Adds |
|-------------------|------|
| `topolux.stages` | pipeline stages |
| `topolux.sfm` | Structure from Motion engines |
| `topolux.dense` | dense matching engines |
| `topolux.mesh` | surface meshing engines |
| `topolux.splat` | Gaussian splatting trainers ([details](splat.md#requirements)) |
| `topolux.position_readers` | camera position file readers |
| `topolux.control_readers` | ground control file readers |
| `topolux.gnss_solvers` | GNSS solvers for direct georeferencing ([details](gnss.md#adding-a-solver)) |

`topolux plugins` lists what is installed. Modules named in the
`TOPOLUX_PLUGINS` environment variable (comma separated) are imported too, for
plugins that are not installed as a package.

## A stage

```python
from topolux.core.pipeline import BaseStage


class Slope(BaseStage):
    name = "slope"
    version = "1"               # bump to invalidate cached results
    requires = ("dsm_grid",)    # artifacts of other stages
    provides = ("slope",)
    config_sections = ("dsm",)  # options that invalidate the cache

    def run(self, ctx):
        out = ctx.workdir / "slope" / "slope.tif"
        ...                     # call ctx.progress(fraction) now and then
        return {"slope": out}
```

```toml
[project.entry-points."topolux.stages"]
slope = "my_package.slope:Slope"
```

The pipeline orders stages by what they require and provide, and reruns a
stage when its inputs, options or version change. `ctx.progress()` reports
progress and is where a cancelled run stops.

## An engine

An SfM engine has a `name` and
`run(images, image_dir, workdir, cfg, threads) -> SfmResult`; a dense engine
`run(DenseInput, cfg) -> DenseResult`; a mesh engine
`run(MeshInput, cfg) -> Mesh`. Select one by name in the project file, for
example `[dense] backend = "my_engine"`.

Engines under a license that cannot be linked into Apache-2.0 code (GPL)
should run as a separate process and exchange files, as the COLMAP engine
does.
