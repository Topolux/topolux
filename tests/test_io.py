import numpy as np
import pytest
from PIL import Image
from topolux.gnss.trajectory import Trajectory
from topolux.io.control import read_control
from topolux.io.exif import prior_sigma, read_image_meta
from topolux.io.pointcloud import read_las, read_ply, write_las, write_ply
from topolux.io.positions import PositionTable, read_positions
from topolux.raster.geotiff import GeoInfo, read_geotiff, write_geotiff

XMP = b"""<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF><rdf:Description
 drone-dji:GpsLatitude="+41.0500000" drone-dji:GpsLongtitude="+29.0100000"
 drone-dji:AbsoluteAltitude="+150.25" drone-dji:GimbalYawDegree="-12.5" drone-dji:GimbalPitchDegree="-90.0"
 drone-dji:GimbalRollDegree="+0.00" drone-dji:RtkFlag="50" drone-dji:RtkStdLon="0.012"
 drone-dji:RtkStdLat="0.011" drone-dji:RtkStdHgt="0.020" drone-dji:CalibratedFocalLength="3666.67"
 drone-dji:CalibratedOpticalCenterX="2736.0" drone-dji:CalibratedOpticalCenterY="1824.0"
 drone-dji:FlightXSpeed="+8.20" drone-dji:FlightYSpeed="-1.50" drone-dji:FlightZSpeed="+0.30"/></rdf:RDF></x:xmpmeta>"""


def _jpeg(path, xmp=None):
    exif = Image.Exif()
    exif[0x010F], exif[0x0110] = "DJI", "FC6310"
    exif.get_ifd(0x8825).update({1: "N", 2: (41.0, 2.0, 30.0), 3: "E", 4: (29.0, 0.0, 15.5), 5: 0, 6: 120.5})
    exif.get_ifd(0x8769).update({0x9003: "2026:12:11 10:00:00", 0x9291: "250", 0x9011: "+03:00",
                                 0x920A: 8.8, 0xA405: 24})
    Image.fromarray(np.zeros((30, 40, 3), np.uint8)).save(path, exif=exif, **({"xmp": xmp} if xmp else {}))


def test_exif_gps_and_time(tmp_path):
    _jpeg(tmp_path / "a.jpg")
    m = read_image_meta(tmp_path / "a.jpg")
    assert (m.width, m.height, m.make, m.model) == (40, 30, "DJI", "FC6310")
    assert m.lat == pytest.approx(41 + 2 / 60 + 30 / 3600) and m.lon == pytest.approx(29 + 15.5 / 3600)
    assert m.alt == 120.5 and m.alt_ref == "msl"
    assert m.timestamp == pytest.approx(1796972400.25)  # 07:00:00.25 UTC
    assert prior_sigma(m) == (5.0, 5.0, 10.0)


def test_exif_dji_xmp(tmp_path):
    _jpeg(tmp_path / "b.jpg", XMP)
    m = read_image_meta(tmp_path / "b.jpg")
    assert (m.lat, m.lon, m.alt) == (41.05, 29.01, 150.25)
    assert m.gimbal == (-12.5, -90.0, 0.0) and m.rtk_flag == 50
    assert m.focal_px == pytest.approx(3666.67) and m.principal_point == (2736.0, 1824.0)
    assert prior_sigma(m) == (0.012, 0.011, 0.02)
    assert m.speed == (-1.5, 8.2, -0.3)  # east, north, up from DJI's north, east, down


def test_positions_table_and_trajectory(tmp_path):
    p = tmp_path / "p.csv"
    p.write_text("Image;Easting;Northing;Height;sx\nA.JPG;1;2;3;0.05\nB.JPG;4;5;6;0.05\n")
    t = read_positions(p, crs="EPSG:5254")
    assert isinstance(t, PositionTable) and t.crs == "EPSG:5254"
    assert t.lookup()["B.JPG"][0].tolist() == [4, 5, 6] and t.sigma[0].tolist() == [0.05, 0.05, 0.1]
    q = tmp_path / "t.csv"
    q.write_text("time,lat,lon,h\n100,41.0,29.0,100\n101,41.0,29.00002,102\n105,41,29,100\n")
    tr = read_positions(q)
    assert isinstance(tr, Trajectory)
    c, _, ok = tr.interpolate([100.5, 103.0, 99.0], max_gap_s=1.5)
    assert ok.tolist() == [True, False, False] and c[0, 2] == pytest.approx(101)


def test_rtklib_pos(tmp_path):
    p = tmp_path / "a.pos"
    p.write_text("% program   : RTKLIB\n%  GPST  latitude(deg) longitude(deg)  height(m)  Q  ns  "
                 "sdn(m)  sde(m)  sdu(m)\n"
                 "2026/12/11 07:00:18.000  41.000000000  29.000000000  100.0000  1  12  0.0100  0.0110  0.0200\n"
                 "2026/12/11 07:00:19.000  41.000010000  29.000000000  100.5000  1  12  0.0100  0.0110  0.0200\n")
    tr = read_positions(p)
    assert tr.times[0] == pytest.approx(1796972400.0)  # GPST minus 18 s
    assert tr.sigma[0].tolist() == [0.011, 0.01, 0.02] and tr.quality.tolist() == [1, 1]


def test_control_csv_and_gcp_list(tmp_path):
    (tmp_path / "g.csv").write_text("name,x,y,z,sx,sy,sz,role\nG1,1,2,3,0.01,0.01,0.02,gcp\nC1,4,5,6,,,,cp\n")
    (tmp_path / "o.csv").write_text("point,image,u,v\nG1,a.jpg,10,20\nC1,b.jpg,30,40\n")
    cs = read_control(tmp_path / "g.csv", tmp_path / "o.csv", crs="EPSG:5254")
    assert cs.points["C1"].role == "cp" and len(cs.observations) == 2 and cs.crs == "EPSG:5254"
    (tmp_path / "gcp_list.txt").write_text("WGS84 UTM 35N\n660000 4540000 50 100 200 a.jpg G1\n"
                                           "660000 4540000 50 110 210 b.jpg G1\n660010 4540000 51 5 6 a.jpg\n")
    g = read_control(tmp_path / "gcp_list.txt")
    assert g.crs == "EPSG:32635" and sorted(g.points) == ["G1", "gcp1"] and len(g.observations_of("G1")) == 2


def test_ply_and_las_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    xyz = rng.uniform(-50, 50, (1000, 3))
    rgb = rng.integers(0, 255, (1000, 3), dtype=np.uint8)
    write_ply(tmp_path / "a.ply", xyz.astype(np.float32), rgb, comments=["hello"])
    x2, c2, _ = read_ply(tmp_path / "a.ply")
    np.testing.assert_allclose(x2, xyz, rtol=1e-6)
    np.testing.assert_array_equal(c2, rgb)
    off = np.array([660123.4, 4540456.7, 80.0])
    write_las(tmp_path / "a.las", xyz, rgb, offset=off)
    x3, c3 = read_las(tmp_path / "a.las")[:2]
    np.testing.assert_allclose(x3, xyz + off, atol=6e-4)
    np.testing.assert_array_equal(c3, rgb)


@pytest.mark.parametrize("dtype,bands", [(np.float32, 1), (np.uint8, 4), (np.uint16, 3)])
def test_geotiff_roundtrip(tmp_path, dtype, bands):
    rng = np.random.default_rng(1)
    shape = (300, 517) if bands == 1 else (300, 517, bands)
    a = (rng.uniform(0, 200, shape)).astype(dtype)
    geo = GeoInfo(660000.0, 4540000.0, 0.05, "EPSG:32635", -9999.0 if dtype == np.float32 else None)
    write_geotiff(tmp_path / "a.tif", a, geo, threads=2)
    b, g2 = read_geotiff(tmp_path / "a.tif")
    np.testing.assert_array_equal(a, b)
    assert (g2.x_left, g2.y_top, g2.res, g2.crs) == (660000.0, 4540000.0, 0.05, "EPSG:32635")
    assert g2.nodata == geo.nodata


def test_geotiff_opens_with_pillow(tmp_path):
    a = np.arange(300 * 260 * 3, dtype=np.uint32).reshape(300, 260, 3).astype(np.uint8)
    write_geotiff(tmp_path / "rgb.tif", a, GeoInfo(0, 0, 1))
    with Image.open(tmp_path / "rgb.tif") as im:
        np.testing.assert_array_equal(np.asarray(im), a)
