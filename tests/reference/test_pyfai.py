"""Anri's import of pyFAI's geometry agrees with pyFAI itself: its pixel positions, its export to ImageD11, and its
detector files' pixel corners (docs/source/theory/parameters.rst, par-pyfai and par-pyfai-spatial).

Not proofs (tests/theory) nor software tests (tests/unit): evidence that anri reads pyFAI's conventions (lab axes,
orientations, the half pixel) as pyFAI means them. Skipped without pyFAI, which anri does not need.
"""

import os
import tempfile
import unittest

import jax
import numpy as np

from anri.geom import detector
from anri.io import imaged11, params, pyfai

jax.config.update("jax_enable_x64", True)

try:
    import pyFAI.detectors
    import pyFAI.geometry

    HAVE_PYFAI = True
except ImportError:  # pragma: no cover
    HAVE_PYFAI = False

_KEYS = ("y_center", "y_size", "tilt_y", "z_center", "z_size", "tilt_z", "tilt_x", "distance", "o11", "o12", "o21", "o22")


def _lab(pars: dict, s: np.ndarray, f: np.ndarray) -> np.ndarray:
    tr = detector.detector_transforms(*[pars[k] for k in _KEYS])
    return np.array([np.asarray(detector.det_to_lab(a, b, *tr)) for a, b in zip(s, f)])


@unittest.skipIf(not HAVE_PYFAI, "pyFAI is not installed")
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
                tables, _ = pyfai.read_poni(path, "d")
            ours = _lab(params.detector_pars(tables["detector"]["d"]), s, f)
            z, y, x = g.calc_pos_zyx(d1=s, d2=f, corners=False)
            np.testing.assert_allclose(ours, 1e6 * np.stack([z, -x, y], 1), rtol=0, atol=atol)
            theirs = imaged11.import_pars(g.getImageD11(), "um", "d")["detector"]["d"]
            np.testing.assert_allclose(ours, _lab(params.detector_pars(theirs), s, f), rtol=0, atol=atol)

    def test_spatial(self):
        """A NexusDetector file (orientation 3) with one pixel moved: anri's maps are zero elsewhere and the move
        there; ImageD11's reading of the same file (anri.io.imaged11.read_spatial's) is half a pixel more everywhere.
        Orientation 2 is refused."""
        for orientation in (3, 2):
            det = pyFAI.detectors.Detector(pixel1=75e-6, pixel2=75e-6, max_shape=(4, 5), orientation=orientation)
            c = det.get_pixel_corners().copy()
            c[1, 2, :, 1] += 0.3 * 75e-6  # raw pixel (1, 2) moved by 0.3 pixel along slow
            c[2, 3, :, 2] -= 0.2 * 75e-6  # raw pixel (2, 3) by -0.2 pixel along fast
            det._pixel_corners, det.uniform_pixel = c, False
            g = pyFAI.geometry.Geometry(dist=0.1, poni1=1e-4, poni2=2e-4, detector=det)
            with tempfile.TemporaryDirectory() as d:
                det.save(os.path.join(d, "det.h5"))
                nexus = pyFAI.detectors.NexusDetector(os.path.join(d, "det.h5"))
                g.detector = nexus
                g.save(os.path.join(d, "g.poni"))
                if orientation != 3:
                    with self.assertRaises(ValueError):
                        pyfai.read_poni(os.path.join(d, "g.poni"), "d")
                    continue
                _, (dx, dy) = pyfai.read_poni(os.path.join(d, "g.poni"), "d")
            want_y, want_x = np.zeros((4, 5)), np.zeros((4, 5))
            want_y[1, 2], want_x[2, 3] = 0.3, -0.2
            np.testing.assert_allclose(dy, want_y, rtol=0, atol=1e-6)  # float32 corners
            np.testing.assert_allclose(dx, want_x, rtol=0, atol=1e-6)
            s = np.mgrid[0:4, 0:5][0]
            i_dy = c[:, :, :, 1].mean(2) / 75e-6 - s  # ImageD11's get_e2dx_from_h5
            np.testing.assert_allclose(i_dy - dy, 0.5, rtol=0, atol=1e-6)
