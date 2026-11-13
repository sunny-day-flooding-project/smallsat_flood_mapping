"""Tests for GeoTIFF I/O, windowed reads and Capella calibration."""

import json  # metadata sidecars

import numpy as np  # array maths
import pytest  # test framework
import tifffile  # write raw / uncompressed files

from capella_flood import raster, workflow  # modules under test
from capella_flood.raster import Raster, TiffCRS, make_epsg_geokeys  # raster types
from conftest import UTM_EPSG, capella_metadata, write_capella_geo  # helpers

UTM = TiffCRS(make_epsg_geokeys(UTM_EPSG))  # test CRS
SRC_T = (1000.0, 0.35, 0.0, 5000.0, 0.0, -0.35)  # 0.35 m grid, like Capella spot GEO
BACKENDS = ["tifffile"] + (["rasterio"] if raster.rasterio is not None else [])  # test both when possible


# --------------------------------------------------------------------------
# GeoTIFF I/O
# --------------------------------------------------------------------------
@pytest.mark.parametrize("read_backend", BACKENDS)
def test_geotiff_round_trip(tmp_path, read_backend):
    """Data, transform, CRS, nodata and description survive write -> read."""
    data = np.arange(12, dtype=np.float32).reshape(3, 4)  # pixel values
    data[0, 0] = np.nan  # one nodata pixel
    src = Raster(data, (500000.0, 2.0, 0.0, 3300000.0, 0.0, -2.0), UTM, float("nan"), '{"a": 1}')  # raster
    path = raster.write_raster(tmp_path / "x.tif", src, backend="tifffile")  # write
    back = raster.read_raster(path, backend=read_backend)  # read with either backend
    np.testing.assert_array_equal(back.data, data)  # pixels (NaN == NaN)
    assert back.transform == pytest.approx(src.transform)  # georeferencing
    assert raster.crs_epsg(back.crs) == UTM_EPSG and np.isnan(back.nodata)  # CRS and nodata
    assert raster.parse_description_json(back) == {"a": 1}  # embedded JSON


def test_pixel_is_point_is_shifted_to_corner(tmp_path):
    """PixelIsPoint tiepoints (e.g. Copernicus DEM) are converted to the corner convention."""
    keys = list(make_epsg_geokeys(4326))  # GeoKeys
    keys[11] = 2  # GTRasterTypeGeoKey = PixelIsPoint
    tags = [(33550, "d", 3, (0.1, 0.1, 0.0), True),  # 0.1 degree pixels
            (33922, "d", 6, (0.0, 0.0, 0.0, -91.0, 30.0, 0.0), True),  # first pixel *centre* at the degree
            (34735, "H", len(keys), tuple(keys), True)]  # CRS keys with PixelIsPoint
    tifffile.imwrite(tmp_path / "p.tif", np.zeros((2, 2), np.float32), extratags=tags)  # raw GeoTIFF
    back = raster.read_raster(tmp_path / "p.tif", backend="tifffile")  # read
    assert back.transform[0] == pytest.approx(-91.05) and back.transform[3] == pytest.approx(30.05)  # half-pixel shift


def test_header_and_window_reads(tmp_path, rng):
    """Header reads skip pixels; windows are clipped and carry their own transform."""
    data = rng.integers(0, 100, (50, 40)).astype(np.uint8)  # pixel values
    path = raster.write_raster(tmp_path / "w.tif", Raster(data, SRC_T, UTM, 255), backend="tifffile")  # deflate file
    h = raster.read_header(path)  # header only
    assert h.data is None and h.shape == (50, 40) and h.meta["dtype"] == np.uint8 and h.nodata == 255
    win = raster.read_window(path, -5, 10, 30, 60)  # partly outside the image
    np.testing.assert_array_equal(win.data, data[0:10, 30:40])  # clipped window
    assert win.transform[0] == pytest.approx(1000.0 + 30 * 0.35) and win.transform[3] == pytest.approx(5000.0)
    assert raster.read_window(path, 60, 70, 0, 5) is None  # entirely outside


@pytest.mark.parametrize("compressed", [False, True])
def test_row_reader_blocks_match_full_read(tmp_path, rng, compressed):
    """RowReader returns the same rows via memory map (uncompressed) or full decode (compressed)."""
    data = rng.integers(1, 60000, (120, 80), dtype=np.uint16)  # raw DNs
    path = tmp_path / "r.tif"  # output file
    if compressed:  # deflate: not memory-mappable
        raster.write_raster(path, Raster(data, SRC_T, UTM), backend="tifffile")
    else:  # plain strips, like Capella GEO products: memory-mappable
        tifffile.imwrite(path, data, extratags=raster._geotiff_tags(Raster(data, SRC_T, UTM), data.dtype))
    with raster.RowReader(path, backend="tifffile") as rd:  # reader under test
        assert isinstance(rd._arr, np.memmap) == (not compressed)  # expected access path
        np.testing.assert_array_equal(rd.read(17, 53), data[17:53])  # a block of rows


def test_missing_codec_gives_install_hint(tmp_path, monkeypatch):
    """LZW tiles without rasterio / imagecodecs fail with an actionable message."""
    path = raster.write_raster(tmp_path / "c.tif", Raster(np.ones((4, 4), np.uint8), SRC_T, UTM), backend="tifffile")

    def fail(*_):
        """Simulate tifffile without the LZW codec."""
        raise KeyError("<COMPRESSION.LZW: 5> requires the 'imagecodecs' package")

    monkeypatch.setattr(raster, "_read_tifffile", fail)  # pretend decoding needs imagecodecs
    monkeypatch.setattr(raster.tifffile, "memmap", lambda *_: (_ for _ in ()).throw(ValueError("compressed")))
    with pytest.raises(RuntimeError, match="pip install rasterio"):
        raster.read_window(path, 0, 2, 0, 2, backend="tifffile")


# --------------------------------------------------------------------------
# Capella metadata and calibration
# --------------------------------------------------------------------------
def test_capella_dn_calibration():
    """sigma0 = (SF * DN)^2, i.e. sigma0_dB = 20 log10(SF * DN)."""
    s0 = raster.to_sigma0(np.array([1000], np.uint16), "capella_dn", 1e-4)  # DN 1000, SF 1e-4
    assert s0[0] == pytest.approx(0.01)  # (0.1)^2
    assert raster.intensity_to_db(s0)[0] == pytest.approx(-20.0)  # 20 log10(0.1)
    with pytest.raises(ValueError):  # uncalibrated DNs are refused
        raster.to_sigma0(np.array([1000]), "capella_dn", None)


@pytest.mark.parametrize("scale,data,expected", [("amplitude", 0.1, 0.01), ("intensity", 0.01, 0.01), ("db", -20.0, 0.01)])
def test_other_input_scales(scale, data, expected):
    """Amplitude, intensity and dB inputs all map to linear sigma0."""
    assert raster.to_sigma0(np.array([data]), scale)[0] == pytest.approx(expected, rel=1e-6)


def test_metadata_from_embedded_json_and_sidecar(tmp_path):
    """Scale factor and geometry come from tag 270, or from *_extended.json."""
    tif = write_capella_geo(tmp_path / "scene.tif", np.full((5, 5), 0.01), 2e-4, (0, 1, 0, 5, 0, -1), incidence=41.5)
    meta = raster.read_capella_metadata(raster.read_header(tif))  # parse tag 270
    assert raster.scale_factor(meta) == 2e-4  # calibration constant
    summary = raster.acquisition_summary(meta)  # geometry
    assert summary["incidence_angle"] == 41.5 and summary["polarization"] == "HH" and summary["look_side"] == "right"
    plain = tmp_path / "plain.tif"  # foreign JSON in tag 270, Capella metadata in the sidecar
    raster.write_raster(plain, Raster(np.ones((2, 2), np.uint16), SRC_T, UTM, None, '{"shape": [2, 2]}'),
                        backend="tifffile")
    (tmp_path / "plain_extended.json").write_text(json.dumps(capella_metadata(3e-4)))  # Capella sidecar naming
    assert raster.scale_factor(raster.read_capella_metadata(raster.read_header(plain))) == 3e-4  # sidecar wins


def test_compatibility_warnings():
    """Mixed polarization and a large incidence spread are reported."""
    a = dict(incidence_angle=30.0, look_side="right", orbit_direction="ascending", polarization="HH")  # scan A
    b = dict(incidence_angle=42.0, look_side="right", orbit_direction="ascending", polarization="VV")  # scan B
    w = raster.compatibility_warnings([a, b], ["pre", "post"])  # checks
    assert any("polarization" in m for m in w) and any("incidence" in m for m in w)  # both caught
    assert raster.compatibility_warnings([a, dict(a, incidence_angle=33.0)]) == []  # compatible pair


def test_block_calibration_matches_whole_image(tmp_path):
    """open_sar's block-wise calibration equals load_sar's whole-image calibration."""
    path = write_capella_geo(tmp_path / "c.tif", np.linspace(0.001, 0.5, 64 * 64).reshape(64, 64), 7e-5, SRC_T)
    cfg = workflow.load_config({})  # defaults
    _, info, calibrate = workflow.open_sar(str(path), cfg)  # header + calibration function
    whole, _ = workflow.load_sar(str(path), cfg)  # whole image
    raw = raster.read_raster(path).data  # raw DNs
    blocks = np.vstack([calibrate(raw[i:i + 10]) for i in range(0, 64, 10)])  # 10-row blocks
    np.testing.assert_array_equal(blocks, whole.data)  # identical (including the NaN fill row)
    assert info["input_scale"] == "capella_dn" and info["scale_factor"] == 7e-5 and np.all(np.isnan(blocks[0]))


def test_missing_scale_factor_fails_early(tmp_path):
    """DN files without a scale factor are rejected with the config key to set."""
    path = raster.write_raster(tmp_path / "n.tif", Raster(np.ones((4, 4), np.uint16), SRC_T, UTM), backend="tifffile")
    with pytest.raises(ValueError, match="scale_factors"):
        workflow.open_sar(str(path), workflow.load_config({}))
