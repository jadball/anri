import os
import tempfile
import unittest

import h5py
import jax
import jax.numpy as jnp
import numpy as np

from anri.calib import fit, rings
from tests.gonio import nscope_params

jax.config.update("jax_enable_x64", True)

# a small detector (1024 x 1024 pixels of 150 um) so the rings reach 2theta ~ 40 degrees
TRUE = {"y_center": 515.0, "y_size": 150.0, "tilt_y": -0.0015, "z_center": 508.0, "z_size": 150.0, "tilt_z": 0.002,
        "tilt_x": 0.0, "distance": 150000.0, "o11": -1.0, "o12": 0.0, "o21": 0.0, "o22": -1.0, "wavelength": 0.19,
        "wedge": 0.0, "chi": 0.0}  # fmt: skip
SI = (np.array([5.43094, 5.43094, 5.43094, 90.0, 90.0, 90.0]), 227)


def _image(width: float = 0.03) -> np.ndarray:
    """Silicon's powder rings on the detector, Gaussian in 2theta (width in degrees), seen from the true geometry.

    A pixel records the rings' intensity per unit (2theta, eta) times its own (2theta, eta) area, which grows with
    2theta: a sector's mean 2theta over those counts is then the profile's mean. The profile's value at the pixel's
    centre alone weights the outer side of each ring more and pulls the fitted distance by twice its error.
    """
    s, f = (a.ravel().astype(float) for a in np.mgrid[0:1024, 0:1024])
    pars = fit.base_pars(TRUE)

    def tth_eta(x):
        t, e = rings.pixel_tth_eta(x[:1], x[1:], pars)
        return jnp.concatenate([t, e])

    jac = np.asarray(jax.vmap(jax.jacfwd(tth_eta))(jnp.stack([s, f], 1)))
    area = np.abs(np.linalg.det(np.nan_to_num(jac)))  # eta is undefined on the beam's own pixel
    tth = np.asarray(rings.pixel_tth_eta(s, f, pars)[0])
    t = np.degrees(2 * np.arcsin(rings.ring_ds(*SI, TRUE["wavelength"], 30.0) * TRUE["wavelength"] / 2))
    img = np.exp(-0.5 * ((tth[:, None] - t[None]) / width) ** 2).sum(1) * area / np.median(area)
    return np.where(img > 1e-3, img, 0.0).reshape(1024, 1024)


def _within_errors(test, pars: dict, cov: np.ndarray, n: float = 5.0):
    """Each fitted parameter within n of its own standard errors of the truth.

    The image is noiseless, but sampled at pixel centres: a pixel (0.057 degrees at 150 mm) is wider than the rings
    (0.03), so each sector's mean misses its ring by a sampling error (1e-3 degrees rms here), which the fit's
    covariance (chi^2 from those residuals) measures. Only those errors bound the fit, not a fixed number.
    """
    for k, s in zip(rings.FREE, np.sqrt(np.diag(cov))):
        test.assertLess(abs(pars[k] - TRUE[k]), n * s, k)


def _distance_bound(tol: float) -> float:
    """Largest relative distance error that keeps the outermost ring (30 degrees) within tol degrees of its window."""
    t = np.radians(30.0)
    return np.tan(t + np.radians(tol)) / np.tan(t) - 1


def _start() -> dict:
    p = fit.base_pars(TRUE)
    return dict(p, distance=p["distance"] * 1.005, y_center=p["y_center"] + 2.0, z_center=p["z_center"] - 1.5,
                tilt_y=p["tilt_y"] + 0.002, tilt_z=p["tilt_z"] - 0.002)  # fmt: skip


class TestFitRings(unittest.TestCase):
    def test_recovers_geometry(self):
        """From a wrong distance, centre and tilts, the rings come back to the true geometry."""
        px = rings.lit_pixels(_image())
        ds = rings.ring_ds(*SI, TRUE["wavelength"], 30.0)
        res = rings.fit_rings(px, ds, _start(), log=lambda _: None)
        _within_errors(self, res["pars"], res["cov"])
        self.assertTrue(res["determined"])  # several rings at different 2theta (cal-rings-determine)
        o = rings.ring_offsets(px, ds, res["pars"], 0.05, sep=0.2)  # straight rings: sectors on their ring
        # the sectors' mean absolute offset is no larger than their rms (Jensen), the fit's sampling error
        self.assertLess(np.nansum(np.abs(o["offset"]) * o["intensity"]) / o["intensity"].sum(), res["rms"])

    def test_one_ring_not_determined(self):
        """cal-rings-determine: one ring leaves a centre and a tilt that move it alike, exactly on an untilted detector;
        the detector's 2 mrad tilts break it at their order, so the fit says the pair is weak."""
        px = rings.lit_pixels(_image())
        ds = rings.ring_ds(*SI, TRUE["wavelength"], 30.0)
        res = rings.fit_rings(px, ds[:1], _start(), n_iter=5, log=lambda _: None)
        self.assertTrue(res["weak"])
        big = {k for k, v in res["eigen_vector"].items() if abs(v) > 0.3}
        self.assertTrue(big & {"y_center", "z_center"} and big & {"tilt_y", "tilt_z"}, res["eigen_vector"])

    def test_search_from_far(self):
        """From a centre 70 pixels and a distance 8% off, beyond any ring assignment, the search comes back."""
        px = rings.lit_pixels(_image())
        ds = rings.ring_ds(*SI, TRUE["wavelength"], 30.0)
        p = dict(fit.base_pars(TRUE), y_center=TRUE["y_center"] + 40.0, z_center=TRUE["z_center"] - 60.0,
                 distance=TRUE["distance"] * 1.08)  # fmt: skip
        p, _ = rings.find_centre(px, p, log=lambda _: None)
        # the last grid's step (0.5 px), plus how far the tilts move a ring's centre: an ellipse's centre is
        # R^2 / L tilt from the beam's, to first order, largest for the outermost ring (R = L tan 30 degrees)
        shift = TRUE["distance"] * np.tan(np.radians(30.0)) ** 2 * max(abs(TRUE["tilt_y"]), abs(TRUE["tilt_z"]))
        for k in ("y_center", "z_center"):
            self.assertLessEqual(abs(p[k] - TRUE[k]), 0.5 + shift / TRUE["y_size"], k)
        p, _ = rings.find_distance(px, ds, p, log=lambda _: None)
        self.assertLess(abs(p["distance"] / TRUE["distance"] - 1), _distance_bound(0.1))  # its default window
        res = rings.fit_rings(px, ds, p, log=lambda _: None)
        _within_errors(self, res["pars"], res["cov"])

    def test_stage_on_an_image(self):
        """stage_rings on a dense image writes a geometry that write_pars turns into a pars.json."""
        import fabio

        import anri.io.imaged11 as io
        from anri.calib.diagnostics import read_rings
        from anri.calib.stages import stage_rings, write_pars
        from anri.io.provenance import read_provenance

        cell = {"cell__a": SI[0][0], "cell__b": SI[0][1], "cell__c": SI[0][2], "cell_alpha": 90.0,
                "cell_beta": 90.0, "cell_gamma": 90.0, "cell_lattice_[P,A,B,C,I,F,R]": SI[1]}  # fmt: skip
        with tempfile.TemporaryDirectory() as tmp:
            start = {k: v for k, v in _start().items() if k not in ("lattice", *fit.TRANSLATION)}
            parfile = nscope_params(os.path.join(tmp, "start"), start, {"Si": cell})  # the stage reads TOML only
            img = os.path.join(tmp, "si.edf")
            fabio.edfimage.EdfImage(data=_image().astype(np.float32)).write(img)
            out = stage_rings(img, os.path.join(tmp, "si_rings.h5"), parfile=parfile, log=lambda _: None)
            pars = io.read_pars_json(write_pars(out, os.path.join(tmp, "fitted")))[0]
            with h5py.File(out, "r") as h:
                cov = h["cov"][()]
            d = read_rings(out)  # what the plots draw: the searches and the rings' offsets
            log = read_provenance(out)["log"]  # the stage keeps its log, though nothing was printed
        self.assertEqual(len(d["centre"]["levels"]), 3)
        # the stage searches with its first window (tols[0] = 0.2 degrees): the score is flat while every ring is
        # inside its window, so it places the distance only to within that window
        self.assertLess(abs(d["distance"][np.argmax(d["score"])] / TRUE["distance"] - 1), _distance_bound(0.2))
        self.assertEqual(d["offset"].shape, (len(d["tth"]), 360))
        _within_errors(self, pars, cov)
        self.assertEqual(pars["wavelength"], TRUE["wavelength"])  # not fitted
        self.assertIn(f"-> {out}", log[-1])
