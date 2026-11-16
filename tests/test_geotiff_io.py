"""Tests for GeoTIFF I/O, windowed reads and Capella calibration."""

# Metadata sidecars
import json

# Array math
import numpy as np

# Test framework
import pytest

# Write raw / uncompressed files
import tifffile

# Building blocks under test
from capella_flood.core import geotiff_io

# Stage programs under test
from capella_flood import stage1_map_flooding

# Raster types
from capella_flood.core.geotiff_io import Raster, TiffCRS, build_epsg_geokeys

# Helpers
from conftest import UTM_EPSG, capella_metadata, write_capella_geo

# Test CRS
UTM = TiffCRS(build_epsg_geokeys(UTM_EPSG))
# 0.35 m grid, like Capella spot GEO
SRC_T = (1000.0, 0.35, 0.0, 5000.0, 0.0, -0.35)
# Test both when possible
BACKENDS = ["tifffile"] + (
    ["rasterio"] if geotiff_io.rasterio is not None else []
)


# --------------------------------------------------------------------------
# GeoTIFF I/O
# --------------------------------------------------------------------------
@pytest.mark.parametrize("read_backend", BACKENDS)
def test_geotiff_round_trip(tmp_path, read_backend):
    """Data, transform, CRS, nodata and description survive write -> read."""
    # Pixel values
    data = np.arange(12, dtype=np.float32).reshape(3, 4)
    # One nodata pixel
    data[0, 0] = np.nan
    # Raster
    src = Raster(
        data,
        (500000.0, 2.0, 0.0, 3300000.0, 0.0, -2.0),
        UTM,
        float("nan"),
        '{"a": 1}',
    )
    # Write
    path = geotiff_io.write_raster(tmp_path / "x.tif", src, backend="tifffile")
    # Read with either backend
    back = geotiff_io.read_raster(path, backend=read_backend)
    # Pixels (NaN == NaN)
    np.testing.assert_array_equal(back.data, data)
    # Georeferencing
    assert back.transform == pytest.approx(src.transform)
    # CRS and nodata
    assert geotiff_io.epsg_from_crs(back.crs) == UTM_EPSG and np.isnan(
        back.nodata
    )
    # Embedded JSON
    assert geotiff_io.parse_description_json(back) == {"a": 1}


def test_pixel_is_point_is_shifted_to_corner(tmp_path):
    """PixelIsPoint tiepoints (e.g.

    Copernicus DEM) are converted to the corner convention.
    """
    # GeoKeys
    keys = list(build_epsg_geokeys(4326))
    # GTRasterTypeGeoKey = PixelIsPoint
    keys[11] = 2
    # 0.1 degree pixels
    tags = [
        (33550, "d", 3, (0.1, 0.1, 0.0), True),
        # First pixel *center* at the degree
        (33922, "d", 6, (0.0, 0.0, 0.0, -91.0, 30.0, 0.0), True),
        # CRS keys with PixelIsPoint
        (34735, "H", len(keys), tuple(keys), True),
    ]
    # Raw GeoTIFF
    tifffile.imwrite(
        tmp_path / "p.tif", np.zeros((2, 2), np.float32), extratags=tags
    )
    # Read
    back = geotiff_io.read_raster(tmp_path / "p.tif", backend="tifffile")
    # Half-pixel shift
    assert back.transform[0] == pytest.approx(-91.05) and back.transform[
        3
    ] == pytest.approx(30.05)


def test_header_and_window_reads(tmp_path, rng):
    """Header reads skip pixels.

    Windows are clipped and carry their own transform.
    """
    # Pixel values
    data = rng.integers(0, 100, (50, 40)).astype(np.uint8)
    # Deflate file
    path = geotiff_io.write_raster(
        tmp_path / "w.tif", Raster(data, SRC_T, UTM, 255), backend="tifffile"
    )
    # Header only
    h = geotiff_io.read_raster_header(path)
    assert (
        h.data is None
        and h.shape == (50, 40)
        and h.meta["dtype"] == np.uint8
        and h.nodata == 255
    )
    # Partly outside the image
    win = geotiff_io.read_window(path, -5, 10, 30, 60)
    # Clipped window
    np.testing.assert_array_equal(win.data, data[0:10, 30:40])
    assert win.transform[0] == pytest.approx(
        1000.0 + 30 * 0.35
    ) and win.transform[3] == pytest.approx(5000.0)
    # Entirely outside
    assert geotiff_io.read_window(path, 60, 70, 0, 5) is None


@pytest.mark.parametrize("compressed", [False, True])
def test_row_reader_blocks_match_full_read(tmp_path, rng, compressed):
    """RowBlockReader returns the same rows on every code path.

    Covers the memory map (uncompressed) and the full decode (compressed).
    """
    # Raw DNs
    data = rng.integers(1, 60000, (120, 80), dtype=np.uint16)
    # Output file
    path = tmp_path / "r.tif"
    # Deflate: not memory-mappable
    if compressed:
        geotiff_io.write_raster(
            path, Raster(data, SRC_T, UTM), backend="tifffile"
        )
    # Plain strips, like Capella GEO products: memory-mappable
    else:
        tifffile.imwrite(
            path,
            data,
            extratags=geotiff_io._build_geotiff_tags(
                Raster(data, SRC_T, UTM), data.dtype
            ),
        )
    # Reader under test
    with geotiff_io.RowBlockReader(path, backend="tifffile") as rd:
        # Expected access path
        assert isinstance(rd._arr, np.memmap) == (not compressed)
        # A block of rows
        np.testing.assert_array_equal(rd.read_rows(17, 53), data[17:53])


def test_missing_codec_gives_install_hint(tmp_path, monkeypatch):
    """LZW tiles fail with an actionable message without codecs.

    This is the case without rasterio or imagecodecs.
    """
    path = geotiff_io.write_raster(
        tmp_path / "c.tif",
        Raster(np.ones((4, 4), np.uint8), SRC_T, UTM),
        backend="tifffile",
    )

    def fail(*_):
        """Simulate tifffile without the LZW codec."""
        raise KeyError(
            "<COMPRESSION.LZW: 5> requires the 'imagecodecs' package"
        )

    # Pretend decoding needs imagecodecs
    monkeypatch.setattr(geotiff_io, "_read_band_tifffile", fail)
    monkeypatch.setattr(
        geotiff_io.tifffile,
        "memmap",
        lambda *_: (_ for _ in ()).throw(ValueError("compressed")),
    )
    with pytest.raises(RuntimeError, match="pip install rasterio"):
        geotiff_io.read_window(path, 0, 2, 0, 2, backend="tifffile")


# --------------------------------------------------------------------------
# Capella metadata and calibration
# --------------------------------------------------------------------------
def test_capella_dn_calibration():
    """sigma0 = (SF * DN)^2, i.e. sigma0_dB = 20 log10(SF * DN)."""
    # DN 1000, SF 1e-4
    s0 = geotiff_io.convert_to_sigma0(
        np.array([1000], np.uint16), "capella_dn", 1e-4
    )
    # (0.1)^2
    assert s0[0] == pytest.approx(0.01)
    # 20 log10(0.1)
    assert geotiff_io.intensity_to_db(s0)[0] == pytest.approx(-20.0)
    # Uncalibrated DNs are refused
    with pytest.raises(ValueError):
        geotiff_io.convert_to_sigma0(np.array([1000]), "capella_dn", None)


@pytest.mark.parametrize(
    "scale,data,expected",
    [("amplitude", 0.1, 0.01), ("intensity", 0.01, 0.01), ("db", -20.0, 0.01)],
)
def test_other_input_scales(scale, data, expected):
    """Amplitude, intensity and dB inputs all map to linear sigma0."""
    sigma0 = geotiff_io.convert_to_sigma0(np.array([data]), scale)
    assert sigma0[0] == pytest.approx(expected, rel=1e-6)


def test_metadata_from_embedded_json_and_sidecar(tmp_path):
    """Scale factor and geometry come from tag 270, or from *_extended.json."""
    tif = write_capella_geo(
        tmp_path / "scene.tif",
        np.full((5, 5), 0.01),
        2e-4,
        (0, 1, 0, 5, 0, -1),
        incidence=41.5,
    )
    # Parse tag 270
    meta = geotiff_io.read_capella_metadata(geotiff_io.read_raster_header(tif))
    # Calibration constant
    assert geotiff_io.get_scale_factor(meta) == 2e-4
    # Geometry
    summary = geotiff_io.summarize_acquisition(meta)
    assert (
        summary["incidence_angle"] == 41.5
        and summary["polarization"] == "HH"
        and summary["look_side"] == "right"
    )
    # Foreign JSON in tag 270, Capella metadata in the sidecar
    plain = tmp_path / "plain.tif"
    geotiff_io.write_raster(
        plain,
        Raster(
            np.ones((2, 2), np.uint16), SRC_T, UTM, None, '{"shape": [2, 2]}'
        ),
        backend="tifffile",
    )
    # Capella sidecar naming
    (tmp_path / "plain_extended.json").write_text(
        json.dumps(capella_metadata(3e-4))
    )
    # Sidecar wins
    assert (
        geotiff_io.get_scale_factor(
            geotiff_io.read_capella_metadata(
                geotiff_io.read_raster_header(plain)
            )
        )
        == 3e-4
    )


def test_check_scan_compatibility():
    """Mixed polarization and a large incidence spread are reported."""
    # Scan A
    a = dict(
        incidence_angle=30.0,
        look_side="right",
        orbit_direction="ascending",
        polarization="HH",
    )
    # Scan B
    b = dict(
        incidence_angle=42.0,
        look_side="right",
        orbit_direction="ascending",
        polarization="VV",
    )
    # Checks
    w = geotiff_io.check_scan_compatibility([a, b], ["pre", "post"])
    # Both caught
    assert any("polarization" in m for m in w) and any(
        "incidence" in m for m in w
    )
    # Compatible pair
    assert (
        geotiff_io.check_scan_compatibility([a, dict(a, incidence_angle=33.0)])
        == []
    )


def test_block_calibration_matches_whole_image(tmp_path):
    """Block-wise calibration equals whole-image calibration.

    Compares inspect_sar_scan's calibrate function with load_calibrated_scan.
    """
    path = write_capella_geo(
        tmp_path / "c.tif",
        np.linspace(0.001, 0.5, 64 * 64).reshape(64, 64),
        7e-5,
        SRC_T,
    )
    # Defaults
    cfg = stage1_map_flooding.load_config({})
    # Header + calibration function
    _, info, calibrate = stage1_map_flooding.inspect_sar_scan(str(path), cfg)
    # Whole image
    whole, _ = stage1_map_flooding.load_calibrated_scan(str(path), cfg)
    # Raw DNs
    raw = geotiff_io.read_raster(path).data
    # 10-row blocks
    blocks = np.vstack([calibrate(raw[i : i + 10]) for i in range(0, 64, 10)])
    # Identical (including the NaN fill row)
    np.testing.assert_array_equal(blocks, whole.data)
    assert (
        info["input_scale"] == "capella_dn"
        and info["scale_factor"] == 7e-5
        and np.all(np.isnan(blocks[0]))
    )


def test_missing_scale_factor_fails_early(tmp_path):
    """DN files without a scale factor are rejected.

    The error names the config key to set.
    """
    path = geotiff_io.write_raster(
        tmp_path / "n.tif",
        Raster(np.ones((4, 4), np.uint16), SRC_T, UTM),
        backend="tifffile",
    )
    with pytest.raises(ValueError, match="scale_factors"):
        stage1_map_flooding.inspect_sar_scan(
            str(path), stage1_map_flooding.load_config({})
        )
