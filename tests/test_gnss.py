import numpy as np
import pytest
from PIL import Image
from topolux.core.config import Config
from topolux.core.model import ImageSet
from topolux.core.pipeline import Pipeline, PipelineError
from topolux.core.registry import GNSS_SOLVERS
from topolux.georef.crs import ecef_to_geodetic, enu_rotation, geodetic_to_ecef
from topolux.gnss import GnssJob
from topolux.gnss.events import apply_offsets, assign_images, camera_positions, photo_number, read_mrk
from topolux.gnss.pride import PridePppAr, read_kin
from topolux.gnss.rtklib import Rnx2Rtkp
from topolux.gnss.trajectory import GPS_EPOCH_UNIX, GPS_UTC_LEAP_S, Trajectory
from topolux.stages.gnss import GnssStage
from topolux.stages.importer import ImportStage

LAT, LON, H = 41.02, 28.89, 120.0
WEEK, TOW0 = 2345, 300000.0


def _kin_text(n=10):
    """A PRIDE PPP-AR kin file: header, then MJD SOD X Y Z lat lon h nsat pdop."""
    t0 = GPS_EPOCH_UNIX + WEEK * 604800 + TOW0
    lines = ["Kinematic trajectory", "    END OF HEADER"]
    for k in range(n):
        t = t0 + k
        mjd, sod = divmod(t / 86400.0 + 40587, 1)
        x, y, z = geodetic_to_ecef(LAT, LON + k * 1e-5, H)
        lines.append(f"{int(mjd):5d} {sod * 86400:10.3f} {x:14.4f} {y:14.4f} {z:14.4f} "
                     f"{LAT:14.9f} {LON:14.9f} {H:10.4f} {12:3d} {1.3:5.1f}")
    lines.append("garbage line *")
    return "\n".join(lines) + "\n"


def test_read_kin(tmp_path):
    p = tmp_path / "kin_2024001_rove"
    p.write_text(_kin_text())
    t, xyz, nsat = read_kin(p)
    assert len(t) == 10 and np.all(nsat == 12)
    t_utc0 = GPS_EPOCH_UNIX + WEEK * 604800 + TOW0 - GPS_UTC_LEAP_S
    assert abs(t[0] - t_utc0) < 1e-3
    assert np.allclose(ecef_to_geodetic(xyz)[0], (LAT, LON, H), atol=1e-7)


def _fake_run(writer):
    calls = []

    def run(args, cwd):
        calls.append((list(args), cwd))
        writer(args, cwd)
        return 0

    run.calls = calls
    return run


def test_pride_solver(tmp_path):
    obs, nav = tmp_path / "rove0010.24o", tmp_path / "brdm0010.24p"
    obs.write_text("obs")
    nav.write_text("nav")

    def write(args, cwd):
        (cwd / "2024" / "001").mkdir(parents=True)
        (cwd / "2024" / "001" / "kin_2024001_rove").write_text(_kin_text())

    run = _fake_run(write)
    job = GnssJob(obs, tmp_path / "out", nav=[nav], options={"extra_args": ["-sys", "GE"]})
    traj = PridePppAr(run=run).solve(job)
    args, cwd = run.calls[0]
    assert args[:3] == ["pdp3", "-m", "K"] and args[3:5] == ["-sys", "GE"]
    assert (cwd / "data" / nav.name).exists()  # ephemeris next to the observations
    assert len(traj) == 10 and traj.crs == "EPSG:4979" and np.all(traj.quality == 1)
    assert np.allclose(traj.coords[0], (LAT, LON, H), atol=1e-7)


def test_pride_failure(tmp_path):
    obs = tmp_path / "r.24o"
    obs.write_text("x")
    with pytest.raises(RuntimeError, match="exit 3"):
        PridePppAr(run=lambda a, c: 3).solve(GnssJob(obs, tmp_path / "o"))


def test_rtklib_command(tmp_path):
    rover, base, nav, sp3 = (tmp_path / n for n in ("r.obs", "b.obs", "n.nav", "p.sp3"))
    pos = "% GPST latitude(deg) longitude(deg) height(m) Q ns sdn(m) sde(m) sdu(m)\n" \
          f"{WEEK} {TOW0:.3f} {LAT:.9f} {LON:.9f} {H:.4f} 1 10 0.01 0.02 0.03\n"

    def write(args, cwd):
        out = args[args.index("-o") + 1]
        open(out, "w").write(pos)

    run = _fake_run(write)
    traj = Rnx2Rtkp(run=run).solve(GnssJob(rover, tmp_path / "o", base, [nav], [sp3], solution="relative"))
    args = run.calls[0][0]
    assert args[1:3] == ["-p", "2"] and args[-4:] == [str(rover), str(base), str(nav), str(sp3)]
    assert np.allclose(traj.sigma[0], (0.02, 0.01, 0.03))
    with pytest.raises(RuntimeError, match="base_obs"):
        Rnx2Rtkp(run=run).solve(GnssJob(rover, tmp_path / "o", solution="relative"))


def _mrk_text(numbers, dt=2.0, offset=(-14, 10, 184), week=True):
    lines = []
    for k, n in enumerate(numbers):
        wk = f"[{WEEK}]" if week else ""
        lines.append(f"{n}\t{TOW0 + 1 + k * dt:.6f}\t{wk}\t{offset[0]:6d},N\t{offset[1]:6d},E\t{offset[2]:6d},V\t"
                     f"{LAT:.8f},Lat\t{LON + k * 2e-5:.8f},Lon\t{H:.3f},Ellh\t0.013000, 0.012000, 0.032000\t50,Q")
    return "\n".join(lines) + "\n"


def test_read_mrk(tmp_path):
    p = tmp_path / "f_Timestamp.MRK"
    p.write_text(_mrk_text([1, 2, 3]))
    ev = read_mrk(p)
    assert list(ev.numbers) == [1, 2, 3] and np.all(ev.quality == 1)
    assert np.allclose(ev.offset_enu[0], (0.010, -0.014, -0.184))
    assert abs(ev.times[0] - (GPS_EPOCH_UNIX + WEEK * 604800 + TOW0 + 1 - GPS_UTC_LEAP_S)) < 1e-6
    assert np.allclose(ev.sigma[0], (0.012, 0.013, 0.032))
    p.write_text(_mrk_text([1], week=False))
    with pytest.raises(ValueError, match="events_week"):
        read_mrk(p)
    assert abs(read_mrk(p, week=WEEK, time_system="utc").times[0] - (GPS_EPOCH_UNIX + WEEK * 604800 + TOW0 + 1)) < 1e-6


def test_offsets_and_names():
    llh = np.array([[LAT, LON, H]])
    moved = apply_offsets(llh, np.array([[3.0, 4.0, -2.0]]))
    d = enu_rotation(LAT, LON) @ (geodetic_to_ecef(*moved[0]) - geodetic_to_ecef(*llh[0]))
    assert np.allclose(d, (3, 4, -2), atol=1e-6)
    assert photo_number("DJI_20240101120000_0042_D.JPG") == 42
    assert photo_number("flight1/DJI_0007.JPG") == 7 and photo_number("ortho.tif") is None


def test_assign_two_flights(tmp_path):
    (tmp_path / "f2").mkdir()
    p = tmp_path / "f2" / "x_Timestamp.MRK"
    p.write_text(_mrk_text([1, 2]))
    ev = read_mrk(p)
    m = assign_images(ev, ["f1/DJI_0001.JPG", "f2/DJI_0001.JPG", "f2/DJI_0002.JPG"])
    assert m == {"f2/DJI_0001.JPG": 0, "f2/DJI_0002.JPG": 1}


def test_camera_positions_from_trajectory(tmp_path):
    p = tmp_path / "a_Timestamp.MRK"
    p.write_text(_mrk_text([1, 2, 3], offset=(0, 0, 1000)))
    ev = read_mrk(p)
    t = np.arange(ev.times[0] - 5, ev.times[-1] + 5, 1.0)
    traj = Trajectory(t, np.tile([LAT, LON, H + 10], (len(t), 1)), sigma=np.full((len(t), 3), 0.01))
    llh, sig, ok = camera_positions(ev, traj, sigma_floor=(0.03, 0.03, 0.06))
    assert ok.all() and np.allclose(llh[:, 2], H + 9, atol=1e-4)  # camera 1 m below the antenna
    assert np.allclose(sig, (0.03, 0.03, 0.06))
    llh_rt, _, ok_rt = camera_positions(ev, None)
    assert ok_rt.all() and np.allclose(llh_rt[:, 2], H - 1, atol=1e-4)


@GNSS_SOLVERS.register("test_constant")
class _ConstantSolver:
    name = "test_constant"

    def capabilities(self):
        return None

    def solve(self, job):
        t0 = GPS_EPOCH_UNIX + WEEK * 604800 + TOW0 - GPS_UTC_LEAP_S
        t = t0 + np.arange(0, 30, 0.5)
        lon = LON + (t - t0) * 1e-5
        return Trajectory(t, np.column_stack([np.full(len(t), LAT), lon, np.full(len(t), H)]),
                          sigma=np.full((len(t), 3), 0.01), quality=np.ones(len(t), int))


def _project(tmp_path, n=4):
    img = tmp_path / "images"
    img.mkdir()
    for k in range(1, n + 1):
        Image.new("RGB", (64, 48), (k * 20, 80, 120)).save(img / f"DJI_20240101120000_{k:04d}_D.JPG")
    (img / "x_Timestamp.MRK").write_text(_mrk_text(range(1, n + 1), offset=(0, 0, 0)))
    (tmp_path / "rover.obs").write_text("obs")
    cfg = Config(base_dir=tmp_path)
    cfg.positions.source = "gnss"
    cfg.gnss.solver = "test_constant"
    cfg.gnss.rover_obs = "rover.obs"
    cfg.gnss.events = ["images/x_Timestamp.MRK"]
    return cfg


def test_gnss_stage_feeds_import(tmp_path):
    cfg = _project(tmp_path)
    ctx = Pipeline(cfg, [GnssStage, ImportStage]).run()
    assert ctx.metrics["gnss"]["cameras"] == 4 and ctx.metrics["import"]["positions_matched"] == 4
    iset = ImageSet.load(ctx.artifacts["images"])
    recs = sorted(iset.images.values(), key=lambda r: r.name)
    # exposure k is 1 + 2k s after the trajectory start, 1e-5 deg of longitude per second
    assert np.allclose([r.prior.lon for r in recs], [LON + (1 + 2 * k) * 1e-5 for k in range(4)], atol=1e-9)
    assert all(r.prior.source == "file" and r.prior.sigma == (0.03, 0.03, 0.06) for r in recs)


def test_gnss_stage_errors(tmp_path):
    cfg = _project(tmp_path)
    cfg.gnss.rover_obs = None
    cfg.gnss.events = []
    with pytest.raises(PipelineError, match="rover_obs"):
        Pipeline(cfg, [GnssStage, ImportStage]).run()
    cfg.gnss.events = ["images/x_Timestamp.MRK"]  # events alone: real-time positions
    ctx = Pipeline(cfg, [GnssStage, ImportStage]).run()
    assert ctx.metrics["gnss"]["solver"] == "events" and ctx.metrics["import"]["with_position"] == 4
