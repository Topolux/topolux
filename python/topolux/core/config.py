"""Project configuration.

A project is described by one TOML file (``topolux.toml``). Every section
maps to a Pydantic model, so typos and wrong types fail early with a clear
message. Relative paths are resolved against the folder of the TOML file.
"""

from __future__ import annotations

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProjectSection(_Section):
    name: str = "topolux-project"
    images: Path = Path("images")
    workdir: Path = Path("topolux_out")
    image_extensions: list[str] = Field(default_factory=lambda: [".jpg", ".jpeg", ".tif", ".tiff", ".png"])
    recursive: bool = False
    image_list: Path | None = None  # text file of image names (relative to images) to use; default: all


class CrsSection(_Section):
    # Target CRS of all products, e.g. "EPSG:5254" (TUREF / TM30).
    # None selects the UTM zone of the survey area (needs pyproj).
    target: str | None = None


class PositionsSection(_Section):
    # "exif": GPS tags of the images; "file": positions or trajectory file;
    # "gnss": computed by the [gnss] section from raw receiver data;
    # "none": no camera positions.
    source: Literal["exif", "file", "gnss", "none"] = "exif"
    file: Path | None = None
    format: str = "auto"  # registry name of a position reader, or "auto"
    crs: str = "EPSG:4979"  # CRS of the file (lat, lon, ellipsoidal h by default)
    sigma_h: float | None = None  # override horizontal 1-sigma (m)
    sigma_v: float | None = None  # override vertical 1-sigma (m)
    time_offset_s: float = 0.0  # added to image timestamps before trajectory lookup
    max_time_gap_s: float = 1.0  # max gap of trajectory epochs around an image time


class GnssSection(_Section):
    """Process raw GNSS observations of the aircraft (positions.source = "gnss")."""

    solver: str = "pride_pppar"  # registry name: pride_pppar, rtklib, python or a plugin
    executable: str | None = None  # solver program; default pdp3 / rnx2rtkp
    function: str | None = None  # "module:function" for solver = "python"
    rover_obs: Path | None = None  # RINEX observations of the aircraft receiver
    base_obs: Path | None = None  # RINEX observations of a base station (relative solution)
    nav: list[Path] = Field(default_factory=list)  # broadcast ephemerides
    products: list[Path] = Field(default_factory=list)  # precise orbits, clocks, biases
    antex: Path | None = None
    solution: Literal["ppp", "relative", "spp"] = "ppp"
    config: Path | None = None  # solver configuration file, passed through
    extra_args: list[str] = Field(default_factory=list)
    events: list[Path] = Field(default_factory=list)  # exposure files, e.g. DJI *_Timestamp.MRK
    events_format: Literal["mrk"] = "mrk"
    events_time: Literal["gpst", "utc"] = "gpst"
    events_week: int | None = None  # GPS week for event files that carry none
    apply_offsets: bool = True  # move antenna positions to the camera centre
    sigma_h: float = 0.03  # 1-sigma floor of solved positions (m)
    sigma_v: float = 0.06
    max_time_gap_s: float = 1.0  # max gap of trajectory epochs around an exposure


class MultispectralSection(_Section):
    """Multispectral cameras (one image per band): reflectance maps and indices."""

    enabled: bool = False
    reference_band: str = "auto"  # band used for SfM; auto: Green, else NIR, Red ...
    bands: list[str] = Field(default_factory=list)  # bands in the reflectance map; empty = all
    panel_images: list[Path] = Field(default_factory=list)  # band images of a calibration panel
    panel_reflectance: dict[str, float] = Field(default_factory=dict)  # band -> panel reflectance (0-1)
    irradiance: bool = True  # divide by the sunlight sensor reading of each image
    vignetting: bool = True  # lens vignetting correction from the image metadata
    align: Literal["capture", "rig", "none"] = "capture"  # band offsets per capture, one per band, or none
    indices: list[str] = Field(default_factory=lambda: ["ndvi", "ndre", "gndvi"])
    custom_indices: dict[str, str] = Field(default_factory=dict)  # name -> formula, e.g. "(NIR-Red)/(NIR+Red)"
    resolution: float | None = None  # m; default: the orthomosaic resolution
    image_scale: float = 1.0  # band images are averaged down to this scale


class ThermalSection(_Section):
    """Radiometric thermal cameras: temperature map in degrees Celsius."""

    enabled: bool = False
    emissivity: float | None = None  # overrides the value in the image files
    distance: float | None = None  # m, camera to surface; default: from the files
    reflected_temperature: float | None = None  # deg C
    atmosphere_temperature: float | None = None  # deg C
    humidity: float | None = None  # relative humidity, 0-1
    tiff_scale: float | None = None  # TIFF value -> deg C; default 1 for float, 0.01 for integer (centikelvin)
    tiff_offset: float | None = None  # default 0 for float, -273.15 for integer
    resolution: float | None = None  # m; default: the orthomosaic resolution
    image_scale: float = 1.0
    preview_range: tuple[float, float] | None = None  # deg C for the preview colours; default: 2-98 percentile

    @field_validator("emissivity")
    @classmethod
    def _emissivity(cls, v):
        if v is not None and not 0 < v <= 1:
            raise ValueError("emissivity must be in (0, 1]")
        return v

    @field_validator("humidity")
    @classmethod
    def _humidity(cls, v):
        if v is not None and not 0 <= v <= 1:
            raise ValueError("humidity is a fraction between 0 and 1")
        return v


class ControlSection(_Section):
    file: Path | None = None  # points: name, x, y, z [, sx, sy, sz, role]
    observations: Path | None = None  # image measurements: point, image, u, v
    format: str = "auto"
    crs: str | None = None  # CRS of the points; defaults to the target CRS


class SfmSection(_Section):
    backend: str = "colmap"
    # COLMAP program: "colmap" finds it (PATH, the copy Topolux downloaded, C:\COLMAP, ...);
    # a path or folder picks one. With none found, SfM runs through pycolmap.
    colmap: str = "colmap"
    # Windows: download the official COLMAP build once when none is installed and an
    # NVIDIA GPU is present (GPU matching and dense matching need it)
    auto_download: bool = True
    mapper: Literal["global", "incremental"] = "global"
    camera_model: str = "OPENCV"
    single_camera: bool = False  # force one camera for all images
    max_image_size: int = 3200
    max_num_features: int = 8192
    pairing: Literal["spatial", "exhaustive", "sequential"] = "spatial"
    neighbors: int = 20  # spatial pairing: neighbors per image
    max_pair_distance_m: float | None = None
    sequential_overlap: int = 10
    use_gpu: Literal["auto", "yes", "no"] = "auto"
    extra_args: dict[str, dict[str, Any]] = Field(default_factory=dict)  # per COLMAP command


class GeorefSection(_Section):
    # "auto": GCPs if at least 3 are measured, then camera positions.
    method: Literal["auto", "positions", "gcp", "both", "none"] = "auto"
    ransac_threshold_m: float = 3.0
    ransac_iterations: int = 500


class AdjustSection(_Section):
    # Bundle adjustment after georeferencing. Disabled, the similarity
    # transform of the georef stage is the final orientation.
    enabled: bool = True
    # intrinsics to refine: fx fy cx cy k1 k2 p1 p2 k3, or groups f, pp,
    # radial, tangential, all, none
    refine_intrinsics: list[str] = Field(default_factory=lambda: ["f", "pp", "k1", "k2", "k3", "p1", "p2"])
    # camera positions (GNSS/RTK) as weighted constraints: true, false or
    # "auto" (left out when three or more GCPs are measured and the positions
    # are not RTK/PPK grade, because GNSS height offsets bend the model)
    use_positions: bool | Literal["auto"] = "auto"
    observation_sigma_px: float = 1.0  # tie point measurement sigma
    gcp_sigma_px: float = 0.5  # GCP image measurement sigma
    huber: float = 2.0  # robust loss threshold in sigma units; 0 = plain least squares
    outlier_px: float = 4.0  # tie observations above this many sigma are dropped between rounds
    position_outlier_sigma: float = 5.0  # camera positions off by more sigma are switched off
    rounds: int = 2
    max_iterations: int = 50
    dense_max_dim: int = 1500  # camera parameters solved with dense Cholesky; more uses PCG


class DenseSection(_Section):
    enabled: bool = True
    # "auto": COLMAP PatchMatch when COLMAP has CUDA, otherwise the sparse cloud;
    # "colmap" (needs CUDA) or "sparse"
    backend: str = "auto"
    # Speed against detail. Each preset sets the keys below that are left empty
    # (see docs/dense.md); a key that is set always wins over the preset.
    preset: Literal["fast", "balanced", "quality"] = "balanced"
    resolution: float | None = None  # m, wanted point spacing; sets the image size from the GSD
    max_image_size: int | None = None  # pixels, longest side of the images matched
    geom_consistency: bool | None = None  # second PatchMatch pass that checks depth maps against each other
    geom_iterations: int | None = None  # iterations of that pass, started from the photometric maps
    min_num_pixels: int | None = None  # fusion: depth maps that must agree on a point
    num_iterations: int | None = None  # PatchMatch iterations (COLMAP default 5)
    window_radius: int | None = None  # half size of the matching window in pixels (COLMAP default 5)
    window_step: int | None = None  # 2 uses every second pixel of the window, about 4 times faster
    num_samples: int | None = None  # source images sampled per pixel (COLMAP default 15)
    max_sources: int | None = None  # source images per depth map (COLMAP default 20)
    view_selection: bool | None = None  # compute depth maps only for the images needed to cover the area
    min_views: int | None = None  # view selection: depth maps that must see each tie point
    workers: int = 0  # PatchMatch jobs per GPU; 0 picks from the free GPU memory
    reuse: bool = True  # keep finished depth maps when the settings did not change (resume)


class DsmSection(_Section):
    enabled: bool = True
    resolution: float | None = None  # meters; None = 2 x mean ground sampling distance
    reducer: Literal["max", "mean", "min"] = "max"
    fill_iterations: int = 32  # passes of hole filling, 0 disables it
    source: Literal["dense", "sparse"] = "dense"


class DtmSection(_Section):
    # Ground filter (SMRF) and terrain model on the DSM grid.
    enabled: bool = True
    cell: float = 1.0  # filter cell size (m)
    slope: float = 0.15  # terrain slope tolerance (rise over run)
    window: float = 18.0  # largest object to remove (m), e.g. the widest building
    elevation_threshold: float = 0.5  # m
    elevation_scaling: float = 1.25


class ClassifySection(_Section):
    # Point cloud classes (ASPRS): ground, low/medium/high vegetation, building, noise.
    enabled: bool = True
    voxel: float = 0.5  # m, neighbourhood of the shape features
    ground_threshold: float = 0.3  # m from the terrain model
    low_vegetation_max: float = 0.5  # m above ground
    medium_vegetation_max: float = 2.0  # m above ground
    building_min_height: float = 2.0  # m above ground
    building_min_area: float = 15.0  # m2
    linearity_max: float = 0.8  # thin lines (wires) are not buildings
    scattering_max: float = 0.08  # thickness of a surface: smallest / largest spread
    green_min: float = 0.04  # excess green index; 1 or more turns colour off
    noise_below: float = 1.0  # m under the terrain
    min_neighbours: int = 4


class OrthoSection(_Section):
    enabled: bool = True
    resolution: float | None = None  # meters; None = DSM resolution
    image_scale: float = 0.5  # decode images at this scale (JPEG decodes faster)
    edge_margin: float = 0.02  # fraction of the image border not used
    true_ortho: bool = True  # depth-buffer visibility test against the DSM
    blend: float = 0.05  # seam blending width (score units); 0 = hard seams
    occlusion_tol: float = 1.0  # meters of depth tolerance in the visibility test


class MeshSection(_Section):
    # Surface mesh with a texture atlas from the original images.
    enabled: bool = True
    # "dsm": 2.5D mesh of the DSM (fast, no overhangs); "colmap_poisson":
    # screened Poisson surface of the dense cloud with COLMAP
    backend: str = "dsm"
    max_faces: int = 1_000_000  # the DSM mesh is thinned to stay below this
    texture: Literal["views", "none"] = "views"
    texture_scale: float = 0.5  # decode images at this scale for the atlas
    page_size: int = 4096  # atlas page side in pixels
    poisson_depth: int = 11  # octree depth of the Poisson solver
    poisson_trim: float = 7.0  # trim low-density surface (higher removes more)


class SplatSection(_Section):
    # 3D Gaussian Splatting model for photorealistic viewing (needs a CUDA GPU for gsplat).
    enabled: bool = False
    backend: str = "gsplat"
    iterations: int = 7000  # 30000 for the best quality
    sh_degree: int = 3  # view-dependent colour: 0 (none) to 3
    image_scale: float = 0.5  # training images at this scale of their size
    max_images: int = 0  # 0 = all registered images
    max_points: int = 1_000_000  # starting Gaussians, sampled from the dense cloud
    ssim_weight: float = 0.2
    densify: bool = True
    device: str = "cuda"
    seed: int = 0

    @field_validator("sh_degree")
    @classmethod
    def _sh(cls, v: int) -> int:
        if not 0 <= v <= 4:
            raise ValueError("sh_degree must be 0 to 4")
        return v


class ReportSection(_Section):
    enabled: bool = True


class ComputeSection(_Section):
    threads: int = 0  # 0 = all cores
    native: bool = True  # use the compiled core when it is installed
    tile_size: int = 4096  # raster tile side in cells for DSM and ortho; 0 = whole grid at once

    @field_validator("threads")
    @classmethod
    def _non_negative(cls, v: int) -> int:
        if v < 0:
            raise ValueError("threads must be >= 0")
        return v


class Config(_Section):
    project: ProjectSection = Field(default_factory=ProjectSection)
    crs: CrsSection = Field(default_factory=CrsSection)
    positions: PositionsSection = Field(default_factory=PositionsSection)
    gnss: GnssSection = Field(default_factory=GnssSection)
    multispectral: MultispectralSection = Field(default_factory=MultispectralSection)
    thermal: ThermalSection = Field(default_factory=ThermalSection)
    control: ControlSection = Field(default_factory=ControlSection)
    sfm: SfmSection = Field(default_factory=SfmSection)
    georef: GeorefSection = Field(default_factory=GeorefSection)
    adjust: AdjustSection = Field(default_factory=AdjustSection)
    dense: DenseSection = Field(default_factory=DenseSection)
    dsm: DsmSection = Field(default_factory=DsmSection)
    dtm: DtmSection = Field(default_factory=DtmSection)
    classify: ClassifySection = Field(default_factory=ClassifySection)
    ortho: OrthoSection = Field(default_factory=OrthoSection)
    mesh: MeshSection = Field(default_factory=MeshSection)
    splat: SplatSection = Field(default_factory=SplatSection)
    report: ReportSection = Field(default_factory=ReportSection)
    compute: ComputeSection = Field(default_factory=ComputeSection)

    base_dir: Path = Field(default=Path("."), exclude=True)

    @model_validator(mode="after")
    def _one_camera_kind(self):
        if self.multispectral.enabled and self.thermal.enabled:
            raise ValueError("[multispectral] and [thermal] cannot both be enabled; process them as two projects")
        return self

    def resolve(self, p: Path | None) -> Path | None:
        if p is None:
            return None
        p = Path(p).expanduser()
        return p if p.is_absolute() else (self.base_dir / p).resolve()

    @property
    def workdir(self) -> Path:
        return self.resolve(self.project.workdir)

    @property
    def image_dir(self) -> Path:
        return self.resolve(self.project.images)

    def section(self, name: str) -> dict:
        """JSON-ready dump of one section (used for stage fingerprints)."""
        return getattr(self, name).model_dump(mode="json")


def load_config(path: str | Path) -> Config:
    path = Path(path).resolve()
    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    cfg = Config.model_validate(data)
    cfg.base_dir = path.parent
    return cfg


def default_config_toml(images: str = "images", workdir: str = "topolux_out", crs: str | None = None,
                        positions: str | None = None, control: str | None = None,
                        observations: str | None = None, name: str = "topolux-project") -> str:
    """Text of a commented starter ``topolux.toml``."""
    q = lambda s: '"' + str(s).replace("\\", "/") + '"'  # noqa: E731
    lines = [
        "[project]",
        f"name = {q(name)}",
        f"images = {q(images)}",
        f"workdir = {q(workdir)}",
        "",
        "[crs]",
        f"target = {q(crs)}" if crs else "# target = \"EPSG:5254\"   # default: UTM zone of the area",
        "",
        "[positions]",
    ]
    if positions:
        lines += ['source = "file"', f"file = {q(positions)}", 'crs = "EPSG:4979"']
    else:
        lines += ['source = "exif"   # "file", "gnss" (see [gnss]) or "none"']
    lines += ["", "# [gnss]   # with positions.source = \"gnss\": PPP or PPK of the aircraft receiver",
              '# solver = "pride_pppar"   # or "rtklib"', '# rover_obs = "gnss/rover.obs"',
              '# nav = ["gnss/brdm.nav"]', '# events = ["images/flight_Timestamp.MRK"]']
    lines += ["", "# [multispectral]   # one image per band: reflectance maps and indices", "# enabled = true",
              "", "# [thermal]   # radiometric thermal images: temperature map", "# enabled = true",
              "# emissivity = 0.95"]
    lines += ["", "[control]"]
    if control:
        lines.append(f"file = {q(control)}")
    if observations:
        lines.append(f"observations = {q(observations)}")
    if not control:
        lines.append('# file = "gcp.csv"\n# observations = "gcp_observations.csv"')
    lines += [
        "",
        "[sfm]",
        'mapper = "global"',
        'pairing = "spatial"',
        "",
        "[adjust]",
        "# bundle adjustment with self-calibration and camera position / GCP constraints",
        'refine_intrinsics = ["f", "pp", "k1", "k2", "k3", "p1", "p2"]',
        "",
        "[dense]",
        'backend = "auto"   # COLMAP PatchMatch with CUDA, else the sparse cloud',
        "",
        "[dsm]",
        "# resolution = 0.05",
        "",
        "[dtm]",
        "window = 18.0   # widest building or tree crown to remove (m)",
        "",
        "[ortho]",
        "true_ortho = true",
        "blend = 0.05   # 0 = hard seams",
        "",
        "[mesh]",
        "backend = \"dsm\"   # or \"colmap_poisson\" for a full 3D surface",
        "max_faces = 1000000",
        "texture = \"views\"   # or \"none\"",
        "",
        "[compute]",
        "threads = 0",
        "tile_size = 4096   # raster tile side in cells; bounds memory for large areas",
        "",
    ]
    return "\n".join(lines)


def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if v != v:
            return "nan"
        if v in (float("inf"), float("-inf")):
            return "inf" if v > 0 else "-inf"
        return repr(v)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    s = str(v).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\t", "\\t")
    return f'"{s}"'


def _toml_table(name: str, data: dict, out: list[str]) -> None:
    scalars = {k: v for k, v in data.items() if not isinstance(v, dict) and v is not None}
    tables = {k: v for k, v in data.items() if isinstance(v, dict)}
    if scalars or not tables:
        out.append(f"[{name}]")
        out.extend(f"{_toml_key(k)} = {_toml_value(v)}" for k, v in scalars.items())
        out.append("")
    for k, v in tables.items():
        _toml_table(f"{name}.{_toml_key(k)}", v, out)


def _toml_key(k: str) -> str:
    return k if k.replace("_", "").replace("-", "").isalnum() else _toml_value(k)


def dump_config(cfg: Config, full: bool = False) -> str:
    """TOML text of ``cfg``; only values that differ from the defaults unless ``full``.

    Paths are written as given (relative paths stay relative to the project file).
    """
    data = cfg.model_dump(mode="json", exclude_defaults=not full, exclude={"base_dir"})
    out: list[str] = []
    for section, values in data.items():
        if isinstance(values, dict) and (values or full):
            _toml_table(section, values, out)
    return "\n".join(out).rstrip() + "\n"
