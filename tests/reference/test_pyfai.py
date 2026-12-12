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


def _moved(folder: str, orientation: int, moved: bool = True):  # a pyFAI.geometry.Geometry
    """A 4 x 5 detector in one orientation, saved as g.poni in folder: with two raw pixels moved, a NexusDetector
    (det.h5): (1, 2) by 0.3 pixel along slow and (2, 3) by -0.2 pixel along fast; otherwise a generic Detector."""
    det = pyFAI.detectors.Detector(pixel1=75e-6, pixel2=70e-6, max_shape=(4, 5), orientation=orientation)
    g = pyFAI.geometry.Geometry(dist=0.1, poni1=1e-4, poni2=2e-4, rot1=0.01, rot2=-0.02, rot3=0.03, detector=det,
                                wavelength=1.5e-11)  # fmt: skip
    if moved:
        c = det.get_pixel_corners().copy()
        c[1, 2, :, 1] += 0.3 * 75e-6
        c[2, 3, :, 2] -= 0.2 * 70e-6
        det._pixel_corners, det.uniform_pixel = c, False
        det.save(os.path.join(folder, "det.h5"))
        g.detector = pyFAI.detectors.NexusDetector(os.path.join(folder, "det.h5"))
    g.save(os.path.join(folder, "g.poni"))
    return g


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
        """A NexusDetector file with two pixels moved, in every orientation: pyFAI's pixel positions are anri's
        imported detector at the maps of its pointer, with the file read as pyFAI reads it (centre_offset 0.5,
        par-pyfai-oriented); and ImageD11's reading of the same file (anri.io.imaged11.read_spatial's, orientation 3
        only) is half a pixel more everywhere."""
        from anri.io import spatial

        for orientation in (1, 2, 3, 4):
            with tempfile.TemporaryDirectory() as d:
                g = _moved(d, orientation)
                table = pyfai.read_poni(os.path.join(d, "g.poni"), "d", centre_offset=0.5)["detector"]["d"]
                dx, dy = spatial.read(table["spatial"], shape=(4, 5))
                if orientation == 3:  # ImageD11's reading (as read_spatial, which needs ID11's group name)
                    i_dx, i_dy = spatial.read({"kind": "nexus", "file": os.path.join(d, "det.h5"), "centre_offset": 0.0},
                                              check=False)  # fmt: skip
                    np.testing.assert_allclose(i_dy - dy, 0.5, rtol=0, atol=1e-6)
                    np.testing.assert_allclose(i_dx - dx, 0.5, rtol=0, atol=1e-6)
            s, f = (x.ravel().astype(float) for x in np.mgrid[0:4, 0:5])
            ours = _lab(params.detector_pars(table), s + dy.ravel(), f + dx.ravel())
            z, y, x = g.calc_pos_zyx(d1=s, d2=f, corners=False)
            np.testing.assert_allclose(ours, 1e6 * np.stack([z, -x, y], 1), rtol=0, atol=1e-3)  # float32 corners

    def test_write(self):
        """anri.io.pyfai.write_poni, read by pyFAI: in every orientation, with and without a distortion file, the
        written PONI file puts every pixel where the PONI file anri read put it (par-pyfai-write), and pyFAI's pixel
        corners, which its split-pixel integration uses, are around the same centres (par-pyfai-oriented: in
        orientations 1, 2 and 4 pyFAI indexes a corner file's centres and its corners differently, so a file is
        written in orientation 3). Float32 corners of a 0.1 m detector: 1e-3 um."""
        s, f = (x.ravel().astype(float) for x in np.mgrid[0:4, 0:5])
        for orientation in (1, 2, 3, 4):
            for moved in (True, False):
                with tempfile.TemporaryDirectory() as d:
                    g = _moved(d, orientation, moved)
                    tables = pyfai.read_poni(os.path.join(d, "g.poni"), "d", centre_offset=0.5)
                    pyfai.write_poni(tables, "d", os.path.join(d, "w.poni"))
                    w = pyFAI.load(os.path.join(d, "w.poni"))
                    theirs = np.stack(w.calc_pos_zyx(d1=s, d2=f, corners=False), 1)
                    centres = np.stack(w.calc_pos_zyx(corners=False), -1)
                    corners = np.stack(w.calc_pos_zyx(corners=True), -1).mean(2)  # [4, 5, (z, y, x)]
                np.testing.assert_allclose(theirs, np.stack(g.calc_pos_zyx(d1=s, d2=f, corners=False), 1),
                                           rtol=0, atol=1e-9)  # fmt: skip
                np.testing.assert_allclose(corners, centres, rtol=0, atol=1e-9)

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
