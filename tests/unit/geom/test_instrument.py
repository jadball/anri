import os
import tempfile
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from anri.geom import gonio, instrument

jax.config.update("jax_enable_x64", True)


class TestInstrument(unittest.TestCase):
    def test_load(self):
        for name in instrument.INSTRUMENTS:
            inst = instrument.load(name)
            names = [s["name"] for s in inst["stages"]]
            self.assertIn(inst["omega"], names)
            self.assertEqual(len(instrument.stack(inst)), len(names))
        self.assertEqual(instrument.for_dty_motor("dty"), "NSCOPE")
        self.assertEqual(instrument.for_dty_motor("diffty"), "TDXRD")
        with self.assertRaises(ValueError):
            instrument.for_dty_motor("samty")

    def test_load_path(self):
        text = """
            name = "one"  # a comment
            omega = "om"
            dty = "y"

            [[stage]]
            name = "y"
            kind = "translation"
            axis = [0, 1, 0]
            unit = "mm"

            [[stage]]
            name = "om"
            kind = "rotation"
            axis = [0, 0, -1]
            motor = false
            optional = true
        """
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "one.toml")
            with open(path, "w") as f:
                f.write(text)
            got = instrument.load(path)
        self.assertEqual(got["text"], text)
        self.assertEqual(got["name"], "one")
        self.assertEqual(got["stages"][0]["unit"], "mm")
        self.assertEqual(got["stages"][1]["pivot"], [0.0, 0.0, 0.0])
        self.assertFalse(got["stages"][1]["motor"])
        self.assertTrue(got["stages"][1]["optional"])
        self.assertIsNone(got["wedge"])
        for bad in (
            'colour = "blue"',
            text + "\n[[stage]]\nname = 'x'\nkind = 'rotation'\naxis = [1, 0, 0]\nmotr = 1\n",
        ):
            with self.assertRaises(ValueError):  # unknown keys, at the top or in a stage
                instrument.parse(bad)

    def test_check_refuses(self):
        base = {"name": "x", "omega": "om", "dty": "y"}
        om = {"name": "om", "kind": "rotation", "axis": [0, 0, 1]}
        y = {"name": "y", "kind": "translation", "axis": [0, 1, 0]}
        for stages in (
            [y, {**om, "axis": [0, 0, 2]}],  # not a unit axis
            [y, {**om, "unit": "mm"}],  # a length unit on a rotation
            [y, om, {**y}],  # a repeated name
            [om, y],  # dty above omega
            [y, {**om, "kind": "translation"}],  # omega a translation
            [{**y, "pivot": [1, 0, 0]}, om],  # a translation with a pivot
            [{**y, "kind": "screw"}, om],  # an unknown kind
        ):
            with self.assertRaises(ValueError):
                instrument.check({**base, "stages": stages})

    def test_readings(self):
        inst = instrument.load("NSCOPE")
        pos = {"dty": 5.0, "rot": 30.0, "ntx": 1.5, "nty": -0.25, "ntz": 2.0}
        q = instrument.readings(inst, pos)
        names = [s["name"] for s in inst["stages"]]
        self.assertEqual(q[names.index("ntx")], 1500.0)  # mm to um, exactly
        self.assertEqual(q[names.index("dty")], 5.0)
        self.assertEqual(q[names.index("px")], 0.0)  # optional, absent
        self.assertEqual(q[names.index("wedge")], 0.0)  # no motor
        q = instrument.readings(inst, pos, skip=("rot",))
        self.assertEqual(q[names.index("rot")], 0.0)
        with self.assertRaises(KeyError):
            instrument.readings(inst, {"dty": 5.0, "rot": 30.0})  # ntx ... missing
        self.assertEqual(instrument.to_internal(1.0, "mrad", True), np.degrees(1e-3))
        with self.assertRaises(ValueError):
            instrument.to_internal(1.0, "inch", False)

    def test_offsets(self):
        tdxrd = instrument.load("TDXRD")
        self.assertEqual(instrument.offsets(tdxrd, 1.0, 2.0, 3.0), {"diffry": 1.0, "chi": 2.0, "diffty": -3.0})
        with self.assertRaises(KeyError):
            instrument.frame(tdxrd, None, {"wedge": 1.0})  # NSCOPE's name, not TDXRD's
        bare = instrument.check({"name": "b", "stages": [{"name": "om", "kind": "rotation", "axis": [0, 0, 1]}],
                                 "omega": "om"})  # fmt: skip
        self.assertEqual(instrument.offsets(bare), {})
        with self.assertRaises(ValueError):
            instrument.offsets(bare, wedge=1.0)

    def test_frame_moves(self):
        """Readings of stages a scan does not move enter the frame; the omega and dty readings do not."""
        inst = instrument.load("TDXRD")
        pos = {s["name"]: 0.0 for s in inst["stages"] if s["motor"]}
        f0 = instrument.frame(inst, pos)
        f1 = instrument.frame(inst, {**pos, "diffrz": 40.0, "diffty": 1.0})
        for k in f0:
            np.testing.assert_array_equal(f0[k], f1[k])
        f2 = instrument.frame(inst, {**pos, "samtz": 0.002, "difftz": -0.001})  # mm
        np.testing.assert_allclose(f2["t_A"], [0.0, 0.0, 2.0], atol=1e-12)  # above omega: A
        np.testing.assert_allclose(f2["t_L"], [0.0, 0.0, -1.0], atol=1e-12)  # below: L

    def test_dtype_and_grad(self):
        """float32 offsets give a float32 frame; the frame is differentiable in the offsets (calibration)."""
        inst = instrument.load("NSCOPE")
        f = instrument.frame(inst, None, instrument.offsets(inst, jnp.float32(1.0), jnp.float32(0.5), jnp.float32(2.0)))
        self.assertTrue(all(v.dtype == jnp.float32 for v in f.values()))

        def x(w):
            fr = instrument.frame(inst, None, instrument.offsets(inst, w, 0.3, 2.0))
            return gonio.scan_to_lab(jnp.array([100.0, 0.0, 0.0]), fr, 0.0, 0.0)[2]

        g = jax.grad(x)(0.4)  # the wedge tips the point at x = 100 along z: a gradient that is not zero
        self.assertTrue(np.isfinite(g) and g != 0.0)


if __name__ == "__main__":
    unittest.main()
