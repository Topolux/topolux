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

from topolux.io.formats import IMAGE_EXTENSIONS


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ImageGroup(_Section):
    """Images in one sub folder of ``project.images`` that need their own settings."""

    folder: str  # sub folder, e.g. "ground" for phone photos next to "air" for drone images
    positions: Literal["exif", "none"] = "exif"  # "none": ignore the GPS tags of these images


class ProjectSection(_Section):
    name: str = "topolux-project"
    # "aerial": drone or aircraft survey with DSM, DTM and orthomosaic.
    # "closerange": terrestrial photogrammetry with any camera, indoors or outdoors, for buildings,
    # rooms and objects: full 3D mesh, local frame with scale bars when there is no usable GPS
    # (see docs/closerange.md). The mode changes the defaults of other sections.
    mode: Literal["aerial", "closerange"] = "aerial"
    # the scenario the project was set up from (see topolux.scenarios); a label only
    scenario: str = ""
    images: Path = Path("images")
    # more photo folders, e.g. a second flight; their photos are named "<folder name>/<photo>"
    extra_images: list[Path] = Field(default_factory=list)
    workdir: Path = Path("topolux_out")
    # JPEG, PNG and TIFF are read directly; HEIC/HEIF (phones) and RAW (DNG, CR2, NEF...) are converted once
    image_extensions: list[str] = Field(default_factory=lambda: list(IMAGE_EXTENSIONS))
    recursive: bool = False  # also take the photos in sub folders of each photo folder
    # leave out a photo that is a second copy of one in another folder (same picture, e.g. DJI
    # "images" and "output"); the copy with a GPS position and more metadata is kept
    skip_copies: bool = True
    image_list: Path | None = None  # text file of image names (relative to images) to use; default: all
    # folder of masks: <image name>.png or <image stem>.png, black where the image is to be ignored
    masks: Path | None = None
    groups: list[ImageGroup] = Field(default_factory=list)  # sub folders with their own settings
    # processing area: polygon file (GeoPackage, GeoJSON, KML/KMZ or DXF); the point cloud,
    # DSM, DTM, orthomosaic and contours are cut to it. DXF is read in the project's system.
    boundary: Path | None = None
    # photos left out of processing, as names relative to the image folder (e.g. from `topolux check`)
    exclude: list[str] = Field(default_factory=list)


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
    # GNSS antenna offset from the camera centre in the camera frame (m): x right,
    # y down, z along the view direction. For cameras fixed to the airframe
    # (e.g. fixed-wing PPK); DJI RTK photo positions already refer to the camera.
    lever_arm: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    # solve the lever arm in the bundle adjustment (needs GCPs or varied flight directions)
    estimate_lever_arm: bool = False
    # solve a timing offset between the photos and the positions in the bundle adjustment
    estimate_time_offset: bool = False

    @field_validator("lever_arm")
    @classmethod
    def _three(cls, v):
        if len(v) != 3:
            raise ValueError("lever_arm needs three values: x, y, z in metres")
        return [float(x) for x in v]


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


class VideoSection(_Section):
    """Video input: key frames of each file become images of the project."""

    files: list[Path] = Field(default_factory=list)  # mp4, mov, ...; frames go to <images>/video_<name>
    scan: bool = False  # also use the videos found in the image folder (on in close-range mode)
    max_fps: float = 4.0  # frames per second examined
    advance: float = 0.2  # new key frame once the view moved this fraction of the frame width
    min_sharpness: float = 0.6  # frames sharper than this fraction of the local median are candidates
    max_frames: int = 0  # per file; 0 = no limit
    focal_35mm: float | None = None  # 35 mm equivalent focal length; default: from the file, else a guess
    max_size: int = 0  # longest side of the saved frames in pixels; 0 = full size
    jpeg_quality: int = 95

    @field_validator("advance")
    @classmethod
    def _advance(cls, v):
        if not 0 < v < 1:
            raise ValueError("advance is a fraction of the frame width between 0 and 1")
        return v


class Distance(_Section):
    a: str  # target or point name
    b: str
    length: float  # m
    sigma: float = 0.001  # m
    check: bool = False  # check distance: reported, not used for the scale

    @field_validator("length")
    @classmethod
    def _positive(cls, v):
        if v <= 0:
            raise ValueError("length must be positive")
        return v


class ScaleSection(_Section):
    """Scale and axes of a project without usable GPS or control points (close range)."""

    observations: Path | None = None  # image measurements of target points: point, image, u, v
    distances: list[Distance] = Field(default_factory=list)  # scale bars and known distances
    # "aruco": find printed ArUco markers (needs opencv-python); marker 7 becomes point "T7"
    targets: Literal["none", "aruco"] = "none"
    dictionary: str = "DICT_4X4_50"  # ArUco dictionary of the printed markers
    target_size: float | None = None  # m, printed marker side; every marker seen then scales the model
    origin: str | None = None  # point at the origin of the local frame
    x_axis: str | None = None  # point on the positive X axis
    plane: str | None = None  # point in the XY plane on the positive Y side
    # vertical axis when no axis points are given: "cameras" uses the up direction of the photos
    up: Literal["cameras", "none"] = "cameras"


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
    # the field of each column of the points file when its header has no usual names: "name", "x", "y",
    # "z", "lat", "lon", "sx", "sy", "sz", "role", or "" to leave a column out; e.g. ["name", "x", "y", "z"]
    columns: list[str] | None = None

    @field_validator("columns")
    @classmethod
    def _known_columns(cls, v):
        if v is None:
            return v
        known = ("name", "x", "y", "z", "lat", "lon", "sx", "sy", "sz", "role", "")
        v = [str(c).strip().lower() for c in v]
        bad = [c for c in v if c not in known]
        if bad:
            raise ValueError(f"unknown control columns {bad}; use {', '.join(k for k in known if k)} or \"\"")
        return v
    # stop a run after the photos are aligned so the points can be marked in them, then continue
    # with the adjustment on the points (as in Pix4D). "auto": when the points file has control
    # or check points and none is marked in two photos yet (and no target detection marks them);
    # "never": run through.
    pause: Literal["auto", "never"] = "auto"


class SfmSection(_Section):
    backend: str = "colmap"
    # take the alignment of the photos from this aligned model (the "model" folder of an SfM step)
    # instead of aligning again; a run in parts sets it for its submodels when the whole block is
    # already aligned
    from_model: Path | None = None
    # the model in from_model is already georeferenced and adjusted (the whole block of a run in parts):
    # georeferencing keeps its frame and its accuracy, and the adjustment is not repeated
    oriented: bool = False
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
    # photos aligned at once when the alignment of the whole block needs more memory than
    # [compute] max_memory_gb allows: the block is aligned in overlapping parts that are joined into
    # one model by the photos they share, and georeferenced and adjusted as one block; 0 = from the
    # memory ([compute] split = "off" always aligns the whole block at once)
    images_per_part: int = 0
    # "auto": spatial for images with positions, exhaustive for small sets, image retrieval for large
    # ones, sequential within video folders; "retrieval": each image with its most similar images
    pairing: Literal["auto", "spatial", "exhaustive", "sequential", "retrieval"] = "spatial"
    neighbors: int = 20  # spatial pairing: neighbors per image
    max_pair_distance_m: float | None = None
    sequential_overlap: int = 10
    retrieval_neighbors: int = 20  # retrieval: most similar images matched with each image
    loop_closure: bool = True  # sequential: also match frames that look alike (revisits)
    use_gpu: Literal["auto", "yes", "no"] = "auto"
    extra_args: dict[str, dict[str, Any]] = Field(default_factory=dict)  # per COLMAP command

    @field_validator("images_per_part")
    @classmethod
    def _part_size(cls, v: int) -> int:
        if v < 0 or 0 < v < 3:
            raise ValueError("images_per_part must be 0 (from the memory) or at least 3")
        return v


class GeorefSection(_Section):
    # "auto": GCPs if at least 3 are measured, then camera positions.
    method: Literal["auto", "positions", "gcp", "both", "none"] = "auto"
    # camera positions with "auto": used only when their noise is small against the size of the block
    # (phone GPS indoors or around one object is left out); "use" or "ignore" decide it
    positions: Literal["auto", "use", "ignore"] = "auto"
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
    # "auto" (left out when three or more GCPs, not on one line, are measured and the positions
    # are not RTK/PPK grade, because GNSS height offsets bend the model)
    use_positions: bool | Literal["auto"] = "auto"
    observation_sigma_px: float = 1.0  # tie point measurement sigma
    gcp_sigma_px: float = 0.5  # GCP image measurement sigma
    huber: float = 2.0  # robust loss threshold in sigma units; 0 = plain least squares
    outlier_px: float = 4.0  # tie observations above this many sigma are dropped between rounds (GCP marks stay)
    position_outlier_sigma: float = 5.0  # camera positions off by more sigma are switched off
    rounds: int = 2
    max_iterations: int = 100
    dense_max_dim: int = 1500  # camera parameters solved with dense Cholesky; more uses PCG
    # conjugate gradient steps per linear solve of the PCG solver; 0 = the number of camera
    # parameters (500 to 10000), enough for the focal length against the flying height in nadir blocks
    pcg_max_iterations: int = 0
    # when the check points get clearly worse in the adjustment (2 x the RMSE after
    # georeferencing and 5 cm or more), the georeferenced model is kept for the later steps
    reject_worse: bool = True
    # standard deviations and correlations of the intrinsics and camera poses
    # for the quality report (inverse of the normal matrix)
    precision: bool = True
    # Rolling shutter: the camera's velocity and rotation during the row-by-row
    # readout are solved for each photo (docs/rolling-shutter.md). "auto" corrects
    # cameras that the table lists as rolling shutter with a known readout time;
    # true also corrects others when readout_ms is set; false switches it off.
    rolling_shutter: bool | Literal["auto"] = "auto"
    readout_ms: float | None = None  # sensor readout time (ms); overrides the camera table


class RigSensor(_Section):
    """One camera of a rig."""

    name: str
    folder: str = ""  # sub folder of project.images with this camera's photos; default: the name
    # rotation of the camera against the reference camera: omega, phi, kappa (deg) about the
    # reference camera's axes (x right, y down, z viewing direction); empty = solved from the photos
    rotation_deg: list[float] | None = None
    offset_m: list[float] | None = None  # camera centre in the reference camera's axes (m)


class RigSection(_Section):
    # Multi-camera rigs such as five-camera oblique heads: cameras fixed to each other that take
    # their photos at the same moment (docs/oblique.md). "auto": on when the photos sit in one sub
    # folder per camera and match up by name and time; "on" with a preset or sensor list; "off".
    mode: Literal["auto", "on", "off"] = "auto"
    # "oblique-5x45", "oblique-5x30" (nadir camera and four tilted ones), "dji-p1-smart-oblique",
    # "dji-m3e-oblique" (one camera turned by the gimbal: oblique handling without a rig)
    preset: str = ""
    frames_by: Literal["auto", "name", "time"] = "auto"  # photos of one moment: same file name or same time
    time_tolerance_s: float = 0.1
    reference: str = ""  # camera whose pose a frame takes; default: the one looking most straight down
    # "solve": rotations and offsets between the cameras are unknowns shared by all frames;
    # "fixed": held at the sensor list's values (needs rotation_deg for every camera)
    constants: Literal["solve", "fixed"] = "solve"
    rotation_sigma_deg: float | None = None  # prior on the sensor list's rotations (with "solve")
    offset_sigma_m: float | None = None  # prior on the sensor list's offsets (with "solve")
    sensors: list[RigSensor] = Field(default_factory=list)


class DenseSection(_Section):
    enabled: bool = True
    # "auto": semi-global matching for nadir surveys (CPU, fast); with a CUDA build of COLMAP,
    # PatchMatch for the quality preset and oblique or close-range blocks, and "hybrid" (SGM for
    # the nadir images, PatchMatch for the oblique ones) for mixed blocks; SGM without CUDA;
    # "sgm", "colmap" (needs CUDA), "hybrid" (needs CUDA) or "sparse"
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
    pairs_per_image: int | None = None  # SGM: stereo partners per image (fast 1, balanced 2, quality 3)
    min_pairs: int | None = None  # SGM: pairs that must agree on a point (fast 1, otherwise 2)
    # SGM matcher: "auto" runs census SGM on an NVIDIA GPU when one passes the start check and
    # OpenCV's SGBM on the CPU otherwise; "opencv" always the CPU; "census" census SGM on the
    # GPU, or on the CPU when there is none
    sgm_matcher: Literal["auto", "opencv", "census"] = "auto"
    reuse: bool = True  # keep finished depth maps when the settings did not change (resume)


class DsmSection(_Section):
    enabled: bool = True
    resolution: float | None = None  # meters; None = 2 x mean ground sampling distance
    reducer: Literal["max", "mean", "min"] = "max"
    fill_iterations: int = 32  # passes of hole filling, 0 disables it
    source: Literal["dense", "sparse"] = "dense"
    # area of the surface model, and so of the terrain model and orthomosaic, when no processing
    # area is drawn: "photos" = around the camera positions (points far outside, such as the horizon
    # seen in oblique photos, are left out); "points" = wherever the points are
    area: Literal["photos", "points"] = "photos"


class DtmSection(_Section):
    # Ground filter (SMRF) and terrain model on the DSM grid.
    enabled: bool = True
    cell: float = 1.0  # filter cell size (m)
    slope: float = 0.15  # terrain slope tolerance (rise over run)
    window: float = 18.0  # largest object to remove (m), e.g. the widest building
    elevation_threshold: float = 0.5  # m
    elevation_scaling: float = 1.25


class ContoursSection(_Section):
    # Contour lines (GeoPackage and DXF) from the terrain model.
    enabled: bool = True
    source: Literal["dtm", "dsm"] = "dtm"  # dtm falls back to the DSM when there is no terrain model
    interval: float = 0.0  # height step (m); 0 = round step from the height range (at most 40 lines)
    major_every: int = 5  # every n-th line is a major (index) contour
    resolution: float = 0.0  # cell size the lines are traced on (m); 0 = DSM cell or interval, whichever is larger
    smooth: int = 0  # corner-cutting passes for rounder lines; moves them slightly off the surface
    min_length: float = 0.0  # drop lines shorter than this (m); 0 = five cells


class CheckSection(_Section):
    # Photo check before processing (`topolux check`): blur, exposure, copies, GPS and overlap.
    # It only warns; photos are left out with [project] exclude.
    enabled: bool = True
    min_sharpness: float = 0.5  # flag photos with less than this share of the detail of overlapping photos
    max_clipped: float = 0.05  # flag photos with more than this share of pure black or pure white pixels
    max_exposure_ev: float = 1.0  # flag photos this many EV brighter or darker than the photos around them
    min_forward_overlap: float = 0.6  # flag lower forward overlap (0.75 or more is recommended)
    min_side_overlap: float = 0.3  # flag lower side overlap (0.6 or more is recommended)
    flight_height: float = 0.0  # height above the ground (m) for photos that do not store it; 0 = from the photos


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
    # polygons that take their colour from a chosen photo (seamline editing), beside topolux.toml;
    # "" turns them off. Changed edits rebuild only the orthomosaic tiles they touch.
    edits: str = "ortho_edits.geojson"


class MeshSection(_Section):
    # Surface mesh with a texture atlas from the original images.
    enabled: bool = True
    # "auto": the DSM mesh for nadir flights, the Poisson surface when a fifth or more of the
    # photos look obliquely (facades for drawing); "dsm": 2.5D mesh of the DSM (fast, no
    # overhangs); "poisson": full 3D screened Poisson surface of the dense cloud (walls,
    # overhangs, objects); "colmap_poisson" is the old name
    backend: str = "auto"
    max_faces: int = 1_000_000  # the DSM mesh is thinned to stay below this
    texture: Literal["views", "none"] = "views"
    texture_scale: float = 0.5  # decode images at this scale for the atlas
    # metres per atlas pixel at most as fine as this; 0 = the orthophoto resolution (the DSM cell
    # unless ortho.resolution is set), so close or oblique views do not fill pages with detail
    texel_size: float = 0.0
    page_size: int = 4096  # atlas page side in pixels
    poisson_depth: int = 11  # octree depth of the Poisson solver
    poisson_trim: float = 7.0  # trim low-density surface (higher removes more)


class SplatSection(_Section):
    # 3D Gaussian Splatting model for photorealistic viewing (needs a CUDA GPU for gsplat).
    enabled: bool = False
    backend: str = "gsplat"
    iterations: int = 7000  # 30000 for the best quality
    sh_degree: int = 3  # view-dependent colour: 0 (none) to 3
    # training images at this scale of their size; 0 = automatic: long side about 1600 px. Either way
    # the scale, and then the number of images, are lowered when the views do not fit the memory budget
    image_scale: float = 0.0
    max_images: int = 0  # 0 = all registered images (fewer when they do not fit the memory budget)
    max_points: int = 1_000_000  # starting Gaussians, sampled from the dense cloud
    max_gaussians: int = 0  # densification stops at this many Gaussians; 0 = automatic from the GPU memory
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

    @field_validator("image_scale")
    @classmethod
    def _scale(cls, v: float) -> float:
        if not 0 <= v <= 1:
            raise ValueError("image_scale must be 0 (automatic) to 1")
        return v


class ReportSection(_Section):
    enabled: bool = True
    pdf: bool = True  # also write report.pdf
    overlap_cell_m: float = 0.0  # cell size of the overlap map; 0 = automatic (about 200 cells across)


class CloudSection(_Section):
    # Files written next to each LAS point cloud (dense cloud, ground points, classes):
    # "copc" is a Cloud Optimized Point Cloud (.copc.laz) that QGIS, CloudCompare and web viewers
    # open at once and read by area and level of detail; "laz" is compressed LAS (.laz).
    formats: list[Literal["copc", "laz"]] = Field(default_factory=lambda: ["copc"])
    # which clouds get these files: "final" only the most complete one (the classified cloud when
    # there is one, else the cloud with the ground points, else the dense cloud; each holds the
    # points of the one before it), "all" every one of them
    export: Literal["final", "all"] = "final"
    max_points_per_node: int = 100_000  # COPC: about this many points in the deepest nodes


class Tiles3dSection(_Section):
    # Files for web maps and 3D viewers: the textured mesh as one glTF binary file (mesh.glb) and
    # as OGC 3D Tiles, the point cloud as 3D Tiles (CesiumJS, web maps, desktop GIS).
    enabled: bool = True
    glb: bool = True  # the whole mesh as one .glb file
    mesh: bool = True  # 3D Tiles of the textured mesh
    cloud: bool = True  # 3D Tiles of the point cloud
    # which point cloud: "auto" = the classified cloud when there is one, else the dense cloud
    cloud_source: Literal["auto", "dense", "ground", "classified"] = "auto"
    faces_per_tile: int = 50_000  # mesh tiles are split until they hold about this many faces
    page_size: int = 2048  # side of a mesh tile's texture page in pixels
    jpeg_quality: int = 85  # texture quality of the mesh tiles (1-100)


class ComputeSection(_Section):
    threads: int = 0  # 0 = all cores
    native: bool = True  # use the compiled core when it is installed
    tile_size: int = 4096  # raster tile side in cells for DSM and ortho; 0 = as large as the memory allows
    # steps that do not depend on each other (e.g. mesh, orthomosaic, ground filter) run at the
    # same time, up to this many; 1 runs one step after the other
    parallel_stages: int = 3
    # memory Topolux may use, in GB; 0 = 75 % of the memory available (computer, container or job
    # limit). Every heavy step sizes its pieces from it (raster bands and tiles, chunks of points,
    # images matched at once) and steps running side by side share it; it also decides whether a
    # large block is processed in parts ("split") and whether a cloud fits in one COPC file.
    max_memory_gb: float = 0.0
    # "auto": a block too large for the memory is processed in parts (submodels), each adjusted on
    # its own and merged at the end; "off": always as one block (needs the memory)
    split: Literal["auto", "off"] = "auto"
    images_per_submodel: int = 0  # 0 = from the memory
    submodel_overlap: float = 50.0  # m
    # keep the working files of finished steps (the undistorted photos and depth maps of the dense
    # cloud); by default they are removed once the step is done and kept only after a failure or a
    # cancel, so that the next run resumes from them
    keep_work: bool = False

    @field_validator("threads", "images_per_submodel")
    @classmethod
    def _non_negative(cls, v: int) -> int:
        if v < 0:
            raise ValueError("threads must be >= 0")
        return v

    @field_validator("max_memory_gb", "submodel_overlap")
    @classmethod
    def _not_negative(cls, v: float) -> float:
        if v < 0:
            raise ValueError("must be >= 0")
        return v

    @field_validator("parallel_stages")
    @classmethod
    def _at_least_one(cls, v: int) -> int:
        if v < 1:
            raise ValueError("parallel_stages must be >= 1")
        return v


CLOSERANGE_DEFAULTS: dict[str, dict] = {
    "sfm": {"pairing": "auto"},
    "video": {"scan": True},
    "dsm": {"enabled": False},
    "dtm": {"enabled": False},
    "contours": {"enabled": False},
    "classify": {"enabled": False},
    "ortho": {"enabled": False},
    "mesh": {"backend": "poisson"},
}


class Config(_Section):
    project: ProjectSection = Field(default_factory=ProjectSection)
    video: VideoSection = Field(default_factory=VideoSection)
    scale: ScaleSection = Field(default_factory=ScaleSection)
    crs: CrsSection = Field(default_factory=CrsSection)
    positions: PositionsSection = Field(default_factory=PositionsSection)
    gnss: GnssSection = Field(default_factory=GnssSection)
    multispectral: MultispectralSection = Field(default_factory=MultispectralSection)
    thermal: ThermalSection = Field(default_factory=ThermalSection)
    control: ControlSection = Field(default_factory=ControlSection)
    sfm: SfmSection = Field(default_factory=SfmSection)
    georef: GeorefSection = Field(default_factory=GeorefSection)
    adjust: AdjustSection = Field(default_factory=AdjustSection)
    rig: RigSection = Field(default_factory=RigSection)
    dense: DenseSection = Field(default_factory=DenseSection)
    dsm: DsmSection = Field(default_factory=DsmSection)
    dtm: DtmSection = Field(default_factory=DtmSection)
    contours: ContoursSection = Field(default_factory=ContoursSection)
    check: CheckSection = Field(default_factory=CheckSection)
    classify: ClassifySection = Field(default_factory=ClassifySection)
    ortho: OrthoSection = Field(default_factory=OrthoSection)
    mesh: MeshSection = Field(default_factory=MeshSection)
    splat: SplatSection = Field(default_factory=SplatSection)
    report: ReportSection = Field(default_factory=ReportSection)
    cloud: CloudSection = Field(default_factory=CloudSection)
    tiles3d: Tiles3dSection = Field(default_factory=Tiles3dSection)
    compute: ComputeSection = Field(default_factory=ComputeSection)

    base_dir: Path = Field(default=Path("."), exclude=True)

    @model_validator(mode="before")
    @classmethod
    def _mode_defaults(cls, data):
        """Close range mode: defaults of the other sections for terrestrial projects; set keys win."""
        if not isinstance(data, dict):
            return data
        project = data.get("project")
        mode = project.get("mode") if isinstance(project, dict) else getattr(project, "mode", None)
        if mode != "closerange":
            return data
        data = dict(data)
        for section, values in CLOSERANGE_DEFAULTS.items():
            cur = data.get(section)
            if cur is not None and not isinstance(cur, dict):
                continue
            merged = dict(values)
            merged.update(cur or {})
            data[section] = merged
        return data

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
        """JSON-ready dump of one section (used for stage fingerprints).

        ``project.boundary`` and ``project.exclude`` are left out: the stages
        they affect add the polygon file and the list of photos to their input
        signature, so drawing an area does not redo the image alignment and
        leaving out a photo redoes only what depends on the photos. The
        ``project.scenario`` label changes nothing that is computed.
        """
        exclude = {"boundary", "exclude", "scenario"} if name == "project" else None
        data = getattr(self, name).model_dump(mode="json", exclude=exclude)
        for key, default in QUIET_DEFAULTS.get(name, {}).items():
            if data.get(key) == default:
                data.pop(key, None)
        return data


# Settings added after a release, left out of the stage fingerprints while they keep their
# default: a project processed with the earlier release is not processed again only because
# the new setting exists.
QUIET_DEFAULTS: dict[str, dict[str, Any]] = {
    "project": {"extra_images": [], "skip_copies": True},
    "control": {"pause": "auto", "columns": None},
    "sfm": {"from_model": None, "oriented": False, "images_per_part": 0},
    "dsm": {"area": "photos"},
}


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
        "[rig]",
        "# multi-camera oblique heads: one sub folder per camera, photos of one moment matched by name",
        'mode = "auto"   # "on" with a preset or sensor list, "off"',
        '# preset = "oblique-5x45"',
        "",
        "[dense]",
        'backend = "auto"   # SGM for nadir flights, COLMAP PatchMatch for oblique views with CUDA',
        "",
        "[dsm]",
        "# resolution = 0.05",
        '# area = "points"   # cover every point, not only around the photos',
        "",
        "[dtm]",
        "window = 18.0   # widest building or tree crown to remove (m)",
        "",
        "[contours]",
        "interval = 0   # contour step (m); 0 = chosen from the height range",
        "",
        "[check]",
        "# photo check before processing (topolux check): blur, exposure, copies, GPS, overlap",
        "min_sharpness = 0.5   # warn when a photo shows less than half the detail of the photos overlapping it",
        "",
        "[ortho]",
        "true_ortho = true",
        "blend = 0.05   # 0 = hard seams",
        "",
        "[mesh]",
        "backend = \"auto\"   # DSM mesh for nadir flights, full 3D (\"poisson\") with oblique photos",
        "max_faces = 1000000",
        "texture = \"views\"   # or \"none\"",
        "",
        "[tiles3d]",
        "# mesh.glb and OGC 3D Tiles of the mesh and the point cloud for web maps and 3D viewers",
        "glb = true",
        "mesh = true",
        "cloud = true",
        "",
        "[compute]",
        "threads = 0",
        "tile_size = 4096   # raster tile side in cells; bounds memory for large areas",
        "",
    ]
    return "\n".join(lines)


def closerange_config_toml(images: str = "images", workdir: str = "topolux_out", videos=(), masks: str | None = None,
                           name: str = "topolux-project") -> str:
    """Text of a commented starter ``topolux.toml`` for a close-range (terrestrial) project."""
    q = lambda s: '"' + str(s).replace("\\", "/") + '"'  # noqa: E731
    lines = [
        "[project]",
        'mode = "closerange"   # any camera, indoor or outdoor, buildings and objects; full 3D mesh',
        f"name = {q(name)}",
        f"images = {q(images)}   # photos (JPEG, HEIC, DNG...) and videos (MP4, MOV) may be mixed",
        f"workdir = {q(workdir)}",
        f"masks = {q(masks)}" if masks else '# masks = "masks"   # <image>.png, black = ignore (background, turntable)',
        "# groups = [{ folder = \"drone\" }, { folder = \"phone\", positions = \"none\" }]",
        "",
        "[video]",
        "# videos in the image folder are used too; key frames are chosen by motion and sharpness",
    ]
    if videos:
        lines.append("files = [" + ", ".join(q(v) for v in videos) + "]")
    lines += [
        "max_fps = 4.0",
        "advance = 0.2   # new key frame after the view moved this fraction of the frame",
        "# focal_35mm = 26   # when the video does not say",
        "",
        "[scale]",
        "# scale bars or known distances (m); targets: printed ArUco markers",
        '# targets = "aruco"',
        "# target_size = 0.10   # marker side (m): every marker then sets the scale",
        '# distances = [{ a = "T1", b = "T2", length = 1.000, sigma = 0.001 }]',
        '# origin = "T1"',
        '# x_axis = "T2"',
        "",
        "[georef]",
        'positions = "auto"   # GPS of the photos is used only when it is good enough for the scene',
        "",
        "[dense]",
        'backend = "auto"',
        "",
        "[mesh]",
        'backend = "poisson"   # full 3D surface of the dense cloud',
        "max_faces = 1000000",
        'texture = "views"',
        "",
        "[compute]",
        "threads = 0",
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
    if isinstance(v, dict):
        return "{" + ", ".join(f"{_toml_key(k)} = {_toml_value(x)}" for k, x in v.items() if x is not None) + "}"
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

    Defaults are those of the project mode, so a close range project does not repeat them.
    Paths are written as given (relative paths stay relative to the project file).
    """
    data = cfg.model_dump(mode="json", exclude={"base_dir"})
    if not full:
        base = Config.model_validate({"project": {"mode": cfg.project.mode}}).model_dump(
            mode="json", exclude={"base_dir"})
        data = _changed(data, base)
        data.setdefault("project", {})
        if cfg.project.mode != "aerial":
            data["project"] = {"mode": cfg.project.mode, **data["project"]}
    out: list[str] = []
    for section, values in data.items():
        if isinstance(values, dict) and (values or full):
            _toml_table(section, values, out)
    return "\n".join(out).rstrip() + "\n"


def _changed(data: dict, base: dict) -> dict:
    out = {}
    for k, v in data.items():
        b = base.get(k)
        if isinstance(v, dict) and isinstance(b, dict):
            sub = _changed(v, b)
            if sub:
                out[k] = sub
        elif v != b:
            out[k] = v
    return out
