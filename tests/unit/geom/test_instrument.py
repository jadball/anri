import os
import tempfile
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from anri.geom import gonio, instrument

jax.config.update("jax_enable_x64", True)

SCANS = {"NSCOPE": ("rot", "dty"), "TDXRD": ("diffrz", "diffty"), "ID03": ("omega", "diffty")}  # omega, dty motors


class TestInstrument(unittest.TestCase):
    def test_load(self):
        for name in instrument.INSTRUMENTS:
            inst = instrument.load(name)
            self.assertEqual(len(instrument.stack(inst)), len(inst["stages"]))
            self.assertEqual(instrument.find(*SCANS[name]), name)
        self.assertEqual(instrument.motor_unit("dty"), "um")
        self.assertEqual(instrument.motor_unit("diffty"), "mm")  # TDXRD and ID03 agree
        with self.assertRaises(ValueError):
            instrument.motor_unit("foo")  # no instrument has it
        with self.assertRaises(ValueError):
            instrument.find("rot", "diffty")
        with self.assertRaises(ValueError):
            instrument.find("diffty")  # a translation, not a rotation to turn
        self.assertEqual(instrument.find("mu"), "ID03")  # a rocking scan of mu, no dty

    def test_load_path(self):
        text = """
            name = "one"  # a comment

            [[stage]]
            motor = "y"
            kind = "translation"
            axis = [0, 1, 0]
            unit = "mm"

            [[stage]]
            kind = "rotation"
            axis = [1, 0, 0]

            [[stage]]
            motor = "om"
            kind = "rotation"
            axis = [0, 0, -1]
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
        self.assertIsNone(got["stages"][1]["motor"])
        self.assertEqual(got["stages"][2]["pivot"], [0.0, 0.0, 0.0])
        self.assertTrue(got["stages"][2]["optional"])
        for bad in (
            'colour = "blue"',
            text + "\n[[stage]]\nkind = 'rotation'\naxis = [1, 0, 0]\nmotr = 'x'\n",
        ):
            with self.assertRaises(ValueError):  # unknown keys, at the top or in a stage
                instrument.parse(bad)

    def test_check_refuses(self):
        base = {"name": "x"}
        om = {"motor": "om", "kind": "rotation", "axis": [0, 0, 1]}
        y = {"motor": "y", "kind": "translation", "axis": [0, 1, 0]}
        for stages in (
            [y, {**om, "axis": [0, 0, 2]}],  # not a unit axis
            [y, {**om, "unit": "mm"}],  # a length unit on a rotation
            [y, om, {**y}],  # a repeated motor
            [{**y, "pivot": [1, 0, 0]}, om],  # a translation with a pivot
            [{**y, "kind": "screw"}, om],  # an unknown kind
        ):
            with self.assertRaises(ValueError):
                instrument.check({**base, "stages": stages})
        inst = instrument.check({**base, "stages": [om, y]})
        with self.assertRaises(ValueError):
            instrument.scan_stages(inst, "om", "y")  # dty above omega
        with self.assertRaises(ValueError):
            instrument.scan_stages(inst, "y")  # omega a translation
        with self.assertRaises(KeyError):
            instrument.scan_stages(inst, "phi")  # no such motor
        self.assertEqual(instrument.scan_stages(inst, "om"), (0, None))

    def test_readings(self):
        inst = instrument.load("NSCOPE")
        pos = {"dty": 5.0, "rot": 30.0, "ntx": 1.5, "nty": -0.25, "ntz": 2.0}
        q = instrument.readings(inst, pos)
        motors = [s["motor"] for s in inst["stages"]]
        self.assertEqual(q[motors.index("ntx")], 1500.0)  # mm to um, exactly
        self.assertEqual(q[motors.index("dty")], 5.0)
        self.assertEqual(q[motors.index("px")], 0.0)  # optional, absent
        self.assertEqual(q[1], 0.0)  # no motor
        q = instrument.readings(inst, pos, skip=("rot",))
        self.assertEqual(q[motors.index("rot")], 0.0)
        with self.assertRaises(KeyError):
            instrument.readings(inst, {"dty": 5.0, "rot": 30.0})  # ntx ... missing
        self.assertEqual(instrument.to_internal(1.0, "mrad", True), np.degrees(1e-3))
        with self.assertRaises(ValueError):
            instrument.to_internal(1.0, "inch", False)

    def test_offsets(self):
        """One offset per stage, added to its reading; any other number of them is refused."""
        tdxrd = instrument.load("TDXRD")
        offs = [0.0] * len(tdxrd["stages"])
        offs[1], offs[3] = -3.0, 2.0  # diffty: -y0; the tilt about x
        f = instrument.frame(tdxrd, *SCANS["TDXRD"], None, offs)
        np.testing.assert_allclose(f["t_L"], [0.0, -3.0, 0.0], atol=1e-12)
        with self.assertRaises(ValueError):
            instrument.frame(tdxrd, *SCANS["TDXRD"], None, [1.0])

    def test_frame_moves(self):
        """Readings of stages a scan does not move enter the frame; the omega and dty readings do not."""
        inst = instrument.load("TDXRD")
        pos = {s["motor"]: 0.0 for s in inst["stages"] if s["motor"]}
        f0 = instrument.frame(inst, "diffrz", "diffty", pos)
        f1 = instrument.frame(inst, "diffrz", "diffty", {**pos, "diffrz": 40.0, "diffty": 1.0})
        for k in f0:
            np.testing.assert_array_equal(f0[k], f1[k])
        f2 = instrument.frame(inst, "diffrz", "diffty", {**pos, "samtz": 0.002, "difftz": -0.001})  # mm
        np.testing.assert_allclose(f2["t_A"], [0.0, 0.0, 2.0], atol=1e-12)  # above omega: A
        np.testing.assert_allclose(f2["t_L"], [0.0, 0.0, -1.0], atol=1e-12)  # below: L

    def test_dtype_and_grad(self):
        """float32 offsets give a float32 frame; the frame is differentiable in the offsets (calibration)."""
        inst = instrument.load("NSCOPE")
        offs = [jnp.float32(x) for x in (-2.0, 1.0, 0.5)] + [jnp.float32(0.0)] * 7
        f = instrument.frame(inst, "rot", "dty", None, offs)
        self.assertTrue(all(v.dtype == jnp.float32 for v in f.values()))

        def x(w):
            fr = instrument.frame(inst, "rot", "dty", None, [-2.0, w, 0.3] + [0.0] * 7)
            return gonio.scan_to_lab(jnp.array([100.0, 0.0, 0.0]), fr, 0.0, 0.0)[2]

        g = jax.grad(x)(0.4)  # the tilt about y tips the point at x = 100 along z: a gradient that is not zero
        self.assertTrue(np.isfinite(g) and g != 0.0)


if __name__ == "__main__":
    unittest.main()
