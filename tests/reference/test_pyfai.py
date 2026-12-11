"""Anri's import of pyFAI's geometry agrees with pyFAI itself: its pixel positions, its export to ImageD11, and its
detector files' pixel corners (docs/source/theory/parameters.rst, par-pyfai and par-pyfai-spatial).

Not proofs (tests/theory) nor software tests (tests/unit): evidence that anri reads pyFAI's conventions (lab axes,
orientations, the half pixel) as pyFAI means them. pyFAI >= 2026.9 (its orientation and spline fixes) is a dev
dependency (requirements.yaml) except on Python 3.9, which pyFAI dropped after 2025.3, and on macOS Intel, which has
no wheel for Python 3.14: skipped there only, so a missing pyFAI fails elsewhere.
"""

import os
import platform
import sys
import tempfile
import unittest

import jax
import numpy as np

from anri.geom import detector
from anri.io import imaged11, params, pyfai

jax.config.update("jax_enable_x64", True)

NO_PYFAI = sys.version_info < (3, 10) or (sys.platform == "darwin" and platform.machine() == "x86_64")
if not NO_PYFAI:
    import pyFAI.detectors
    import pyFAI.geometry

_KEYS = ("y_center", "y_size", "tilt_y", "z_center", "z_size", "tilt_z", "tilt_x", "distance", "o11", "o12", "o21", "o22")


def _lab(pars: dict, s: np.ndarray, f: np.ndarray) -> np.ndarray:
    tr = detector.detector_transforms(*[pars[k] for k in _KEYS])
    return np.array([np.asarray(detector.det_to_lab(a, b, *tr)) for a, b in zip(s, f)])


@unittest.skipIf(NO_PYFAI, "pyFAI >= 2026.9 is not a dependency on Python 3.9 or macOS Intel (no wheels)")
class TestPyFAI(unittest.TestCase):
    def test_geometry(self):
        """Every orientation: anri's imported pixels are pyFAI's calc_pos_zyx (t_3, -t_2, t_1), and pyFAI's own
        ImageD11 export (read by anri as ImageD11) puts them in the same place. Lengths ~1.5e5 um: 64 ulps."""
        s, f = np.array([3.0, 150.0, 190.0]), np.array([7.0, 120.0, 280.0])
        atol = 64 * np.finfo(float).eps * 1.5e5
        for orientation in (1, 2, 3, 4):
            det = pyFAI.detectors.Detector(pixel1=75e-6, pixel2=70e-6, max_shape=(200, 300), orientation=orientation)
            g = pyFAI.geometry.Geometry(dist=0.15, poni1=0.0071, poni2=0.0102, rot1=0.02, rot2=-0.03, rot3=0.05,
                                        detector=det, wavelength=1.5e-11)  # fmt: skip
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "g.poni")
                g.save(path)
                tables = pyfai.read_poni(path, "d")
            ours = _lab(params.detector_pars(tables["detector"]["d"]), s, f)
            z, y, x = g.calc_pos_zyx(d1=s, d2=f, corners=False)
            np.testing.assert_allclose(ours, 1e6 * np.stack([z, -x, y], 1), rtol=0, atol=atol)
            theirs = imaged11.import_pars(g.getImageD11(), "um", "d")["detector"]["d"]
            np.testing.assert_allclose(ours, _lab(params.detector_pars(theirs), s, f), rtol=0, atol=atol)

    def test_spatial(self):
        """A NexusDetector file with two pixels moved (orientation 3): pyFAI's pixel positions are anri's imported
        detector at the maps of its pointer, with the file read as pyFAI reads it (centre_offset 0.5); and ImageD11's
        reading of the same file (anri.io.imaged11.read_spatial's) is half a pixel more everywhere. Orientation 2 is
        refused."""
        from anri.io import spatial

        for orientation in (3, 2):
            det = pyFAI.detectors.Detector(pixel1=75e-6, pixel2=75e-6, max_shape=(4, 5), orientation=orientation)
            c = det.get_pixel_corners().copy()
            c[1, 2, :, 1] += 0.3 * 75e-6  # raw pixel (1, 2) moved by 0.3 pixel along slow
            c[2, 3, :, 2] -= 0.2 * 75e-6  # raw pixel (2, 3) by -0.2 pixel along fast
            det._pixel_corners, det.uniform_pixel = c, False
            g = pyFAI.geometry.Geometry(dist=0.1, poni1=1e-4, poni2=2e-4, rot1=0.01, detector=det)
            with tempfile.TemporaryDirectory() as d:
                det.save(os.path.join(d, "det.h5"))
                g.detector = pyFAI.detectors.NexusDetector(os.path.join(d, "det.h5"))
                g.save(os.path.join(d, "g.poni"))
                if orientation != 3:
                    with self.assertRaises(ValueError):
                        pyfai.read_poni(os.path.join(d, "g.poni"), "d", centre_offset=0.5)
                    continue
                table = pyfai.read_poni(os.path.join(d, "g.poni"), "d", centre_offset=0.5)["detector"]["d"]
                dx, dy = spatial.read(table["spatial"], shape=(4, 5))
                # ImageD11's reading (as read_spatial, which needs ID11's group name: here pyFAI's own)
                i_dx, i_dy = spatial.read({"kind": "nexus", "file": os.path.join(d, "det.h5"), "centre_offset": 0.0},
                                          check=False)  # fmt: skip
            s, f = (x.ravel().astype(float) for x in np.mgrid[0:4, 0:5])
            ours = _lab(params.detector_pars(table), s + dy.ravel(), f + dx.ravel())
            z, y, x = g.calc_pos_zyx(d1=s, d2=f, corners=False)
            np.testing.assert_allclose(ours, 1e6 * np.stack([z, -x, y], 1), rtol=0, atol=1e-3)  # float32 corners
            np.testing.assert_allclose(i_dy - dy, 0.5, rtol=0, atol=1e-6)
            np.testing.assert_allclose(i_dx - dx, 0.5, rtol=0, atol=1e-6)

    def test_spline(self):
        """A Fit2D spline in a PONI file: pyFAI's pixel positions are anri's imported detector at the spline's maps
        (par-spatial: the splines at each pixel's centre, f + 1/2, s + 1/2)."""
        import pathlib

        from anri.io import spatial
        from tests.theory.common import write_spline

        r = np.random.default_rng(2)
        knots = [0.0] * 4 + [6.0] * 4
        with tempfile.TemporaryDirectory() as d:
            write_spline(pathlib.Path(d) / "d.spline", (0.0, 0.0, 6.0, 4.0),
                         (knots, knots, list(r.integers(-8, 8, 16) / 8)), (knots, knots, list(r.integers(-8, 8, 16) / 8)))  # fmt: skip
            det = pyFAI.detectors.Detector(pixel1=75e-6, pixel2=75e-6, splinefile=os.path.join(d, "d.spline"))
            g = pyFAI.geometry.Geometry(dist=0.1, poni1=1e-4, poni2=2e-4, rot2=0.02, detector=det)
            g.save(os.path.join(d, "g.poni"))
            table = pyfai.read_poni(os.path.join(d, "g.poni"), "d")["detector"]["d"]
            dx, dy = spatial.read(table["spatial"], shape=table["shape"])
        n = tuple(table["shape"])
        s, f = (x.ravel().astype(float) for x in np.mgrid[0 : n[0], 0 : n[1]])
        ours = _lab(params.detector_pars(table), s + dy.ravel(), f + dx.ravel())
        z, y, x = g.calc_pos_zyx(d1=s, d2=f, corners=False)
        np.testing.assert_allclose(ours, 1e6 * np.stack([z, -x, y], 1), rtol=0, atol=1e-3)  # float32 splines
