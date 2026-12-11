import os
import tempfile
import unittest

import h5py
import numpy as np

from anri.geom import instrument
from anri.io import bliss


def _master(path: str, motors: dict) -> None:
    """A Bliss-like master file: scan 1.1 with positioners_start, each motor (value, units or None)."""
    with h5py.File(path, "w") as h:
        g = h.create_group("1.1/instrument/positioners_start")
        for m, (value, unit) in motors.items():
            d = g.create_dataset(m, data=value)
            if unit is not None:
                d.attrs["units"] = unit


class TestBliss(unittest.TestCase):
    def setUp(self):
        self.inst = instrument.load("ESRF_ID11_TDXRD")
        self.motors = {"difftz": (-33.1, None), "diffty": (10.6, None), "diffry": (0.0, "deg"), "diffrz": (12.0, "deg"),
                       "samry": (-1.5, "deg"), "samrx": (0.0, None), "samtx": (5.3, "mm"), "samty": (8.1, None),
                       "samtz": (np.array([0.0, 0.0]), None)}  # fmt: skip
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "master.h5")

    def tearDown(self):
        self.dir.cleanup()

    def test_positions(self):
        _master(self.path, self.motors)
        p = bliss.positions(self.path, "1.1", self.inst, skip=("diffrz", "diffty"))
        self.assertNotIn("diffrz", p)  # scanned
        self.assertNotIn("diffty", p)
        self.assertEqual(p["difftz"], -33.1)
        self.assertEqual(p["samtz"], 0.0)  # an array: its first value
        q = instrument.readings(self.inst, p, skip=("diffrz", "diffty"))
        self.assertEqual(q["difftz"], -33100.0)  # mm to um

    def test_units_disagree(self):
        _master(self.path, {**self.motors, "samtx": (5300.0, "um")})
        with self.assertRaises(ValueError):
            bliss.positions(self.path, "1.1", self.inst)

    def test_missing(self):
        motors = dict(self.motors)
        del motors["samrx"]
        _master(self.path, motors)
        with self.assertRaises(KeyError):
            bliss.positions(self.path, "1.1", self.inst)

    def test_optional(self):
        nscope = instrument.load("ESRF_ID11_NSCOPE")
        _master(self.path, {"dty": (1.0, "um"), "rot": (0.0, "deg"), "ntx": (1.0, "mm"), "nty": (2.0, None),
                            "ntz": (3.0, None), "px": (50.0, "um")})  # fmt: skip
        p = bliss.positions(self.path, "1.1", nscope, skip=("rot", "dty"))
        self.assertEqual(p, {"px": 50.0, "ntx": 1.0, "nty": 2.0, "ntz": 3.0})


if __name__ == "__main__":
    unittest.main()


class TestFillingMode(unittest.TestCase):
    def test_read(self):
        """The ring's filling mode as recorded (bytes or str), None where the scan has none."""
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "master.h5")
            with h5py.File(path, "w") as h:
                h["1.1/instrument/machine/filling_mode"] = b"4 bunch "
                h["2.1/instrument/machine/filling_mode"] = "7/8 multibunch"
                h.create_group("3.1/instrument")
            self.assertEqual(bliss.filling_mode(path, "1.1::[0:10]"), "4 bunch")
            self.assertEqual(bliss.filling_mode(path, "2.1"), "7/8 multibunch")
            self.assertIsNone(bliss.filling_mode(path, "3.1"))
