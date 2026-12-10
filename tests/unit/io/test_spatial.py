from __future__ import annotations

import os
import tempfile
import unittest

import fabio
import h5py
import numpy as np

from anri.io import params, spatial


def _corner_file(path: str, n: tuple, o: float, shift: tuple, p: float = 46.2e-6) -> np.ndarray:
    """A NexusDetector file of n pixels in the convention o (pixel d's corners at d + o -/+ 1/2), every pixel moved by
    shift (slow, fast) plus a small gradient; returns its corners' displacements [n_s + 1, n_f + 1, 2] (o = 1/2)."""
    i, j = np.mgrid[0 : n[0] + 1, 0 : n[1] + 1].astype(np.float64)
    disp = np.stack([shift[0] + 0.01 * j, shift[1] - 0.02 * i], -1)  # each corner's displacement (slow, fast)
    corners = np.zeros((*n, 4, 3))
    for k, (u, v) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
        s, f = i[u : u + n[0], v : v + n[1]], j[u : u + n[0], v : v + n[1]]
        dd = disp[u : u + n[0], v : v + n[1]]
        corners[:, :, k, 1] = (s + o - 0.5 + dd[..., 0]) * p
        corners[:, :, k, 2] = (f + o - 0.5 + dd[..., 1]) * p
    with h5py.File(path, "w") as h:
        h["entry_0000/pyFAI/det/pixel_size"] = [p, p]
        h["entry_0000/pyFAI/det/pixel_corners"] = corners
    return disp


class TestCornerCheck(unittest.TestCase):
    def test_taper_detector(self):
        """A corner file displaced by pixels on average (a taper detector's) says nothing of its offset: it is read
        with either stated, the two readings half a pixel apart; one of the other convention, displaced by a fraction
        of a pixel, is refused, as before."""
        n = (6, 5)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "taper.h5")
            _corner_file(path, n, 0.5, (-3.04, 1.30))
            half = spatial.read({"kind": "nexus", "file": path, "centre_offset": 0.5}, shape=n)
            zero = spatial.read({"kind": "nexus", "file": path, "centre_offset": 0.0}, shape=n)
            for a, b in zip(zero, half):
                np.testing.assert_allclose(a - b, 0.5, rtol=0, atol=1e-5)
            small = os.path.join(d, "module.h5")
            _corner_file(small, n, 0.0, (0.05, -0.05))
            spatial.read({"kind": "nexus", "file": small, "centre_offset": 0.0}, shape=n)
            with self.assertRaises(ValueError):
                spatial.read({"kind": "nexus", "file": small, "centre_offset": 0.5}, shape=n)

    def test_edf_corners_as_nexus(self):
        """The same corners as a NexusDetector file (o = 1/2) and as EDF maps one larger each way give the same maps,
        and a parameter file naming the EDF maps reads them at its detector's shape."""
        n = (6, 5)
        with tempfile.TemporaryDirectory() as d:
            disp = _corner_file(os.path.join(d, "c.h5"), n, 0.5, (-3.04, 1.30))
            fabio.edfimage.edfimage(disp[..., 1]).write(os.path.join(d, "dx.edf"))
            fabio.edfimage.edfimage(disp[..., 0]).write(os.path.join(d, "dy.edf"))
            nexus = spatial.read({"kind": "nexus", "file": os.path.join(d, "c.h5"), "centre_offset": 0.5}, shape=n)
            edf = spatial.read({"kind": "edf", "file": [os.path.join(d, "dx.edf"), os.path.join(d, "dy.edf")]}, shape=n)
            for a, b in zip(nexus, edf):
                self.assertEqual(a.shape, n)
                np.testing.assert_allclose(a, b, rtol=0, atol=1e-5)
            with open(os.path.join(d, "det.toml"), "w") as f:
                f.write('[detector.frelon]\nshape = [6, 5]\norientation = [1, 0, 0, -1]\n'
                        'pixel_size = { value = [46.2, 46.2], unit = "um" }\n'
                        'pose = { distance = { value = 200.0, unit = "mm" }, centre = { value = [3.0, 2.5], unit = "px" },'
                        ' tilts = { value = [0.0, 0.0, 0.0], unit = "rad" } }\n'
                        '[detector.frelon.spatial]\nkind = "edf"\nfile = ["dx.edf", "dy.edf"]\n'
                        '[beam]\nwavelength = { value = 0.2293, unit = "angstrom" }\n')  # fmt: skip
            got = params.detector_files(params.load_geometry(os.path.join(d, "det.toml")))["spatial"]
            for a, b in zip(got, edf):
                np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
