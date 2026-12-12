"""Other programs' parameters as anri's tables: quantities and units, DCT's two file formats and several detectors,
the refusals (docs/source/theory/parameters.rst). The maths is checked in tests/theory/test_parameters.py."""

import numpy as np
import pytest

from anri.geom import detector, gonio
from anri.io import dct, imaged11, params, pyfai
from tests.gonio import nscope_frame


def test_quantity_units():
    q = params.quantity(np.array([1.5, 2.0]), "mm", "fitted", su=np.float64(0.1))
    assert q == {"value": [1.5, 2.0], "unit": "mm", "source": "fitted", "su": 0.1}
    assert params.value_in(q, "um").tolist() == [1500.0, 2000.0]
    assert params.wavelength({"value": 12.398419843320026, "unit": "keV"}) == pytest.approx(1.0, abs=1e-15)
    assert params.wavelength({"value": 0.02, "unit": "nm"}) == pytest.approx(0.2, abs=1e-15)
    with pytest.raises(ValueError, match="unknown unit"):
        params.quantity(1.0, "furlong")
    with pytest.raises(ValueError, match="cannot give"):
        params.value_in(q, "deg")


def _dct_fields(n: int) -> dict:
    g = {"pixelsizeu": 0.075, "pixelsizev": 0.075, "detsizeu": 100.0, "detsizev": 80.0, "detrefu": 50.5,
         "detrefv": 40.5, "detdiru": np.array([0.0, -1.0, 0.0]), "detdirv": np.array([0.0, 0.0, -1.0])}  # fmt: skip
    return {"acq": {"energy": 43.0},
            "labgeo": {"beamdir": np.array([1.0, 0.0, 0.0]), "rotdir": np.array([0.0, 0.0, 1.0]),
                       "rotpos": np.zeros(3), "labunit": "mm"},
            "detgeo": [g | {"detrefpos": np.array([100.0 * (i + 1), 0.0, 0.0])} for i in range(n)]}  # fmt: skip


def test_dct_mat_and_h5_agree(tmp_path):
    """The same parameters from a MATLAB v7 file and from DCT's HDF5 copy, one detector and two."""
    import h5py
    from scipy.io import savemat

    for n in (1, 2):
        d = _dct_fields(n)
        mat = str(tmp_path / f"p{n}.mat")
        savemat(mat, {"acq": d["acq"], "labgeo": d["labgeo"],
                      "detgeo": d["detgeo"][0] if n == 1 else np.array(d["detgeo"], dtype=object)})  # fmt: skip
        h5 = str(tmp_path / f"p{n}.h5")
        with h5py.File(h5, "w") as h:
            h["acq/energy"] = 43.0
            for k, v in d["labgeo"].items():
                h[f"labgeo/{k}"] = v
            for i, g in enumerate(d["detgeo"]):
                for k, v in g.items():
                    h[f"detgeo/{k}" if n == 1 else f"detgeo/{i + 1:04d}/{k}"] = v
        a, b = dct.read_parameters(mat, (0, 0, 1)), dct.read_parameters(h5, (0, 0, 1))
        assert a == b
        assert sorted(a["detector"]) == (["dct"] if n == 1 else ["dct_0001", "dct_0002"])
        assert [t["pose"]["distance"]["value"] for t in a["detector"].values()] == pytest.approx(
            [1e5 * (i + 1) for i in range(n)], abs=1e-6
        )
        assert a["detector"][min(a["detector"])]["shape"] == [80, 100]
        named = dct.read_parameters(h5, (0, 0, 1), names=[f"eiger{i}" for i in range(n)])
        assert sorted(named["detector"]) == [f"eiger{i}" for i in range(n)]
        with pytest.raises(ValueError, match="names"):
            dct.read_parameters(h5, (0, 0, 1), names=["a", "b", "c"])


def test_refusals():
    with pytest.raises(ValueError, match="across the beam"):
        gonio.lab_rotation((1, 0, 0), (0, 0, 1), (0.5, 0, 0.5))
    with pytest.raises(ValueError, match="along the beam"):
        gonio.lab_rotation((1, 0, 0), (1, 0, 0))
    with pytest.raises(ValueError, match="not orthogonal"):
        detector.detector_from_basis((0, 0, 75.0), (0, 75.0, 1.0), (1e5, 0, 0), shape=(2000, 2000))
    out = detector.detector_from_basis((0, 0, 75.0), (0, 75.0, 1e-6), (1e5, 0, 0), shape=(2000, 2000))  # a shear of
    assert out["distance"] == pytest.approx(1e5)  # 2.7e-10 rad: within 0.01 pixels over 2000
    with pytest.raises(ValueError, match="downstream"):
        detector.detector_from_basis((0, 0, 75.0), (0, 75.0, 0), (-1e5, 0, 0))
    pars = {"distance": 150.0, "y_size": 0.075, "z_size": 0.075, "y_center": 1.0, "z_center": 1.0, "tilt_x": 0.0,
            "tilt_y": 0.0, "tilt_z": 0.0, "o11": 1, "o12": 0, "o21": 0, "o22": -1, "wavelength": 0.2}  # fmt: skip
    with pytest.raises(ValueError, match="opposite"):
        imaged11.import_pars(pars, "mm", "d", axis=(0, 0, -1))
    with pytest.raises(ValueError, match="omegasign"):
        imaged11.import_pars(pars | {"omegasign": -1.0}, "mm", "d")
    with pytest.raises(ValueError, match="cannot hold"):
        imaged11.export_pars(imaged11.import_pars(pars, "mm", "d", axis=(0, 1, 0)), "d", "mm")

def test_poni_generic(tmp_path):
    """A generic detector's PONI file is read without pyFAI; its wavelength is optional. pyFAI's fast axis runs to
    anri's -y, so orientation 3 is the o-matrix (1, 0, 0, -1)."""
    poni = tmp_path / "a.poni"
    poni.write_text('poni_version: 2\nDetector: Detector\nDetector_config: {"pixel1": 7.5e-05, "pixel2": 7.5e-05, '
                    '"max_shape": [10, 20]}\nDistance: 0.1\nPoni1: 0.0003\nPoni2: 0.0006\nRot1: 0\nRot2: 0\nRot3: 0\n')  # fmt: skip
    tables = pyfai.read_poni(str(poni), "eiger")
    assert "spatial" not in tables["detector"]["eiger"] and "beam" not in tables
    pose = tables["detector"]["eiger"]["pose"]
    assert pose["centre"]["value"] == pytest.approx([3.5, 7.5], abs=1e-9)  # poni / p - 1/2, orientation 3
    assert tables["detector"]["eiger"]["orientation"] == [1, 0, 0, -1]
    assert tables["detector"]["eiger"]["shape"] == [10, 20]


def _corner_file(path: str, n: tuple, offset: float, orientation: object = None,
                 group: str = "entry_0000/pyFAI/Eiger2_CdTe_4M") -> np.ndarray:  # fmt: skip
    """A corner file of an undistorted detector, pixel centres at d + offset (its group added to the file if there);
    returns the corners."""
    import h5py

    p = 75e-6
    s, f = np.mgrid[0 : n[0], 0 : n[1]].astype(np.float64)
    corners = np.zeros((*n, 4, 3), np.float32)
    for k, (u, v) in enumerate(((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))):
        corners[:, :, k, 1], corners[:, :, k, 2] = (s + offset + u) * p, (f + offset + v) * p
    with h5py.File(path, "a") as h:
        g = h.create_group(group)
        g["pixel_size"], g["pixel_corners"], g["max_shape"] = [p, p], corners, list(n)
        if orientation is not None:
            g["orientation"] = orientation
    return corners


def test_spatial_pointer(tmp_path):
    """A corner file's centre_offset is required and cross-checked; read_spatial reads a DataSet's detectorh5 as
    before this change (ImageD11's mean corner over the mean pixel size, less the pixel), and refuses corners of a
    flipped orientation, which ImageD11 misreads."""
    from anri.io import spatial

    n = (4, 6)
    path = str(tmp_path / "edges.h5")
    corners = _corner_file(path, n, 0.5)
    with pytest.raises(KeyError, match="centre_offset"):
        spatial.read({"kind": "nexus", "file": path})
    with pytest.raises(ValueError, match="not near the stated"):
        spatial.read({"kind": "nexus", "file": path, "centre_offset": 0.0})
    dx, dy = spatial.read({"kind": "nexus", "file": "edges.h5", "centre_offset": 0.5}, folder=str(tmp_path), shape=n)
    ulp = (max(n) + 1) * float(np.finfo(np.float32).eps)  # a float32 corner's rounding, in pixels
    assert np.abs(dx).max() <= 2 * ulp and np.abs(dy).max() <= 2 * ulp
    with pytest.raises(ValueError, match="shape"):
        spatial.read({"kind": "nexus", "file": path, "centre_offset": 0.5}, shape=(5, 6))
    with pytest.raises(ValueError, match="kind"):
        spatial.read({"kind": "tiff", "file": path})
    ds = {"detectorh5": path, "detector": "eiger"}
    new_dx, new_dy = imaged11.read_spatial(ds)
    s, f = np.mgrid[0 : n[0], 0 : n[1]]
    old_dy = (corners[:, :, :, 1].mean(2) / np.mean([75e-6, 75e-6]) - s).astype(np.float32)  # the code before
    old_dx = (corners[:, :, :, 2].mean(2) / np.mean([75e-6, 75e-6]) - f).astype(np.float32)
    np.testing.assert_allclose(new_dy, old_dy, rtol=0, atol=2 * ulp)  # float32 corners: the mean now in float64
    np.testing.assert_allclose(new_dx, old_dx, rtol=0, atol=2 * ulp)
    np.testing.assert_allclose(new_dy, 0.5, rtol=0, atol=2 * ulp)  # ImageD11's half pixel, for a file of edges
    flipped = str(tmp_path / "flipped.h5")
    _corner_file(flipped, n, 0.5, orientation=2)
    with pytest.raises(ValueError, match="orientation 2"):
        imaged11.read_spatial({"detectorh5": flipped, "detector": "eiger"})


def test_detectorh5_group(tmp_path):
    """read_spatial reads a DataSet's detectorh5 from entry_0000's one group with pixel corners, whatever it is called
    (pyFAI's "Detector" for the Frelon, ImageD11 knowing only its Eiger's and Pilatus's names); those names choose
    among several groups, and a file whose group cannot be chosen is refused."""
    import h5py

    n = (4, 6)
    ulp = (max(n) + 1) * float(np.finfo(np.float32).eps)
    frelon = str(tmp_path / "frelon.h5")
    _corner_file(frelon, n, 0.5, group="entry_0000/pyFAI/Detector")
    _corner_file(frelon, n, 0.0, group="entry_0001/pyFAI/Detector")  # a later entry: not ImageD11's
    with h5py.File(frelon, "a") as h:
        h["entry_0000/pyFAI/definition_local"] = "pyFAI"  # beside the group, as pyFAI writes it
    dx, dy = imaged11.read_spatial({"detectorh5": frelon, "detector": "frelon3"})
    assert np.abs(dx - 0.5).max() <= 2 * ulp and np.abs(dy - 0.5).max() <= 2 * ulp  # entry_0000's, at o = 0
    both = str(tmp_path / "both.h5")
    _corner_file(both, n, 0.5, group="entry_0000/pyFAI/Detector")
    _corner_file(both, n, 0.0)
    dx, dy = imaged11.read_spatial({"detectorh5": both, "detector": "eiger"})
    assert np.abs(dx).max() <= 2 * ulp and np.abs(dy).max() <= 2 * ulp  # the Eiger's group, by its name
    with pytest.raises(ValueError, match="pixel_corners"):
        imaged11.read_spatial({"detectorh5": both, "detector": "frelon3"})


def test_poni_pointer(tmp_path):
    """A PONI file's distortion file becomes the detector table's pointer: a NexusDetector needs its centre_offset,
    which places the beam centre (poni / p - offset); a spline is pointed to as it is."""
    _corner_file(str(tmp_path / "newSpatial.h5"), (10, 20), 0.0)
    text = ('poni_version: 2.1\\nDetector: NexusDetector\\nDetector_config: {"filename": "newSpatial.h5", '
            '"orientation": 3}\\nDistance: 0.1\\nPoni1: 0.0003\\nPoni2: 0.0006\\nRot1: 0\\nRot2: 0\\nRot3: 0\\n')  # fmt: skip
    (tmp_path / "a.poni").write_text(text.replace("\\n", "\n"))
    with pytest.raises(ValueError, match="centre_offset"):
        pyfai.read_poni(str(tmp_path / "a.poni"), "eiger")
    for offset in (0.0, 0.5):
        table = pyfai.read_poni(str(tmp_path / "a.poni"), "eiger", centre_offset=offset)["detector"]["eiger"]
        assert table["pose"]["centre"]["value"] == pytest.approx([4.0 - offset, 8.0 - offset], abs=1e-9)
        assert table["spatial"] == {"kind": "nexus", "file": str(tmp_path / "newSpatial.h5"),
                                    "group": "entry_0000/pyFAI/Eiger2_CdTe_4M", "centre_offset": offset,
                                    "orientation": 3}  # fmt: skip
    from anri.io import spatial

    with pytest.raises(ValueError, match="not near"):
        spatial.read(pyfai.read_poni(str(tmp_path / "a.poni"), "eiger", centre_offset=0.5)["detector"]["eiger"]["spatial"])
    (tmp_path / "b.poni").write_text("poni_version: 1\nPixelSize1: 7.5e-05\nPixelSize2: 7.5e-05\nDistance: 0.1\n"
                                     "Poni1: 0\nPoni2: 0\nRot1: 0\nRot2: 0\nRot3: 0\nSplineFile: d.spline\n")  # fmt: skip
    from tests.theory.common import write_spline

    knots = [0.0] * 4 + [8.0] * 4
    write_spline(tmp_path / "d.spline", (0.0, 0.0, 8.0, 6.0), (knots, knots, [0.0] * 16), (knots, knots, [0.0] * 16))
    table = pyfai.read_poni(str(tmp_path / "b.poni"), "eiger")["detector"]["eiger"]
    assert table["spatial"] == {"kind": "spline", "file": str(tmp_path / "d.spline")}
    assert table["shape"] == [6, 8]
    dx, dy = spatial.read(table["spatial"], shape=table["shape"])
    assert dx.shape == (6, 8) and not dx.any() and not dy.any()


def test_poni_cli(tmp_path):
    """``python -m anri.io poni`` writes a parameter file's detector as a PONI file and its corner file, and
    refuses to overwrite either (write_poni's FileExistsError, the PONI file or the corner file)."""
    from anri.io.__main__ import main

    _corner_file(str(tmp_path / "newSpatial.h5"), (10, 20), 0.0)
    text = ('poni_version: 2.1\\nDetector: NexusDetector\\nDetector_config: {"filename": "newSpatial.h5", '
            '"orientation": 3}\\nDistance: 0.1\\nPoni1: 0.0003\\nPoni2: 0.0006\\nRot1: 0\\nRot2: 0\\nRot3: 0\\n')  # fmt: skip
    (tmp_path / "a.poni").write_text(text.replace("\\n", "\n"))
    tables = pyfai.read_poni(str(tmp_path / "a.poni"), "eiger", centre_offset=0.0)
    (tmp_path / "a.toml").write_text(params.dumps_tables(params.relative(tables, str(tmp_path))))
    out = str(tmp_path / "w.poni")
    main(["poni", str(tmp_path / "a.toml"), "--out", out])
    import h5py

    with h5py.File(tmp_path / "w_corners.h5", "r") as h:  # compressed as pyFAI writes it, and marked as vertices
        d = h["entry_0000/pyFAI/eiger/pixel_corners"]
        assert (d.dtype, d.compression, d.shuffle, d.attrs["interpretation"]) == (np.float32, "gzip", True, "vertex")
    with pytest.raises(SystemExit, match="exists"):
        main(["poni", str(tmp_path / "a.toml"), "--out", out])
    (tmp_path / "w.poni").unlink()
    with pytest.raises(SystemExit, match="w_corners.h5 exists"):
        main(["poni", str(tmp_path / "a.toml"), "--out", out])
    assert not (tmp_path / "w.poni").exists()


def test_gonio_offsets(tmp_path):
    """An imported axis as offsets of NSCOPE's stages: with ImageD11's wedge and chi, the NSCOPE frame turns the
    sample as ImageD11's stack does, up to one turn about the beam (par-roll-stack: a constant rotation about x, the
    same at every omega); DCT's axis offset goes on dty."""
    from anri.geom import instrument
    from anri.maths.utils import float64

    inst = instrument.load("ESRF_ID11_NSCOPE")
    pars = {"distance": 150.0, "y_size": 0.075, "z_size": 0.075, "y_center": 1.0, "z_center": 1.0, "tilt_x": 0.0,
            "tilt_y": 0.0, "tilt_z": 0.0, "o11": 1, "o12": 0, "o21": 0, "o22": -1, "wavelength": 0.2,
            "wedge": 3.0, "chi": 2.0}  # fmt: skip
    tables = imaged11.import_pars(pars, "mm", "d")
    offs = params.gonio_offsets(tables["gonio"], inst, "rot", "tilt_y", "dty")
    assert sorted(offs) == ["rot", "tilt_y"]  # ImageD11 gives no axis offset: y0 is the DataSet's
    with float64():  # the check is float64's, whatever an earlier test file left set
        new = instrument.frame(inst, {k: v["value"] for k, v in offs.items()}, "rot", "dty")
        old = nscope_frame(-pars["wedge"], pars["chi"], 0.0)
        turns = [np.asarray(gonio.scan_rotation(new, om)) @ np.asarray(gonio.scan_rotation(old, om)).T
                 for om in (0.0, 70.0, 200.0)]  # fmt: skip
    for Q in turns:
        ulps = 4 * np.finfo(float).eps  # products of two rotations, entries <= 1
        np.testing.assert_allclose(Q, turns[0], rtol=0, atol=ulps)
        np.testing.assert_allclose(Q[:, 0], [1.0, 0.0, 0.0], rtol=0, atol=ulps)  # a turn about the beam
    assert abs(turns[0][2, 1]) > 1e-3  # chi made one

    import h5py

    d = _dct_fields(1)
    path = str(tmp_path / "p.h5")
    with h5py.File(path, "w") as h:
        h["acq/energy"] = 43.0
        for k, v in (d["labgeo"] | {"rotpos": np.array([0.0, 0.02, 0.0])}).items():  # the axis 20 um along y
            h[f"labgeo/{k}"] = v
        for k, v in d["detgeo"][0].items():
            h[f"detgeo/{k}"] = v
    offs = params.gonio_offsets(dct.read_parameters(path, (0, 0, 1))["gonio"], inst, "rot", "tilt_y", "dty")
    assert offs["dty"]["value"] == pytest.approx(20.0, abs=1e-9)  # -y0: the axis is at dty - y0 = 20 um at dty 0
    assert offs["tilt_y"]["value"] == 0.0


def test_length_unit_issue_70(tmp_path):
    """Issue #70: ImageD11's lengths have no unit (distance and pixel size only scale together), while anri places
    detector and voxels in one lab frame in micrometres (attenuation, parallax). The same geometry written in mm and
    in um, imported each with its unit, gives the stages the same geometry; a stage reads no .par itself."""
    um = {"distance": 150000.0, "y_size": 75.0, "z_size": 75.0, "y_center": 1030.0, "z_center": 1110.0,
          "tilt_x": 1e-3, "tilt_y": -2e-3, "tilt_z": 3e-3, "o11": -1, "o12": 0, "o21": 0, "o22": -1,
          "wavelength": 0.2, "wedge": 0.0, "chi": 0.0}  # fmt: skip
    mm = {**um, "distance": 150.0, "y_size": 0.075, "z_size": 0.075}
    got = []
    for unit, pars in (("um", um), ("mm", mm)):
        folder = tmp_path / unit
        pj = imaged11.write_pars(str(folder), pars, {})
        with pytest.raises(ValueError, match="anri.io import"):
            params.load_geometry(pj, "ESRF_ID11_NSCOPE", "rot", "dty")
        tables = imaged11.import_files(pj, unit, "eiger", "ESRF_ID11_NSCOPE", "rot", "dty")
        path = folder / "geometry.toml"
        path.write_text(params.dumps_tables(params.relative(tables, str(folder))))
        got.append(params.load_geometry(str(path), "ESRF_ID11_NSCOPE", "rot", "dty")["pars"])
    for k in ("distance", "y_size", "z_size"):  # in micrometres from both: mm x 1e3 rounds by at most an ulp
        assert got[1][k] == pytest.approx(got[0][k], rel=2 * np.finfo(float).eps), k
    assert got[0]["distance"] == 150000.0
    assert {k: got[1][k] for k in got[0] if k not in ("distance", "y_size", "z_size")} == {
        k: got[0][k] for k in got[0] if k not in ("distance", "y_size", "z_size")}
