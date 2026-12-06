"""Other programs' parameters as anri's tables: quantities and units, DCT's two file formats and several detectors,
the refusals (docs/source/theory/parameters.rst). The maths is checked in tests/theory/test_parameters.py."""

import numpy as np
import pytest

from anri.geom import detector, gonio
from anri.io import dct, imaged11, params, pyfai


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


def test_refusals(tmp_path):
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
    poni = tmp_path / "s.poni"
    poni.write_text("poni_version: 1\nPixelSize1: 7.5e-05\nPixelSize2: 7.5e-05\nDistance: 0.1\nPoni1: 0\nPoni2: 0\n"
                    "Rot1: 0\nRot2: 0\nRot3: 0\nSplineFile: /x.spline\n")  # fmt: skip
    with pytest.raises(ValueError, match="spline"):
        pyfai.read_poni(str(poni), "d")


def test_poni_generic(tmp_path):
    """A generic detector's PONI file is read without pyFAI; its wavelength is optional. pyFAI's fast axis runs to
    anri's -y, so orientation 3 is the o-matrix (1, 0, 0, -1)."""
    poni = tmp_path / "a.poni"
    poni.write_text('poni_version: 2\nDetector: Detector\nDetector_config: {"pixel1": 7.5e-05, "pixel2": 7.5e-05, '
                    '"max_shape": [10, 20]}\nDistance: 0.1\nPoni1: 0.0003\nPoni2: 0.0006\nRot1: 0\nRot2: 0\nRot3: 0\n')  # fmt: skip
    tables, spatial = pyfai.read_poni(str(poni), "eiger")
    assert spatial is None and "beam" not in tables
    pose = tables["detector"]["eiger"]["pose"]
    assert pose["centre"]["value"] == pytest.approx([3.5, 7.5], abs=1e-9)  # poni / p - 1/2, orientation 3
    assert tables["detector"]["eiger"]["orientation"] == [1, 0, 0, -1]
    assert tables["detector"]["eiger"]["shape"] == [10, 20]
