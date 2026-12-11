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
            self.assertEqual(len(instrument.stack(inst)), len(inst["stages"]))
        self.assertEqual(instrument.motor_unit("dty"), "um")
        self.assertEqual(instrument.motor_unit("diffty"), "mm")  # TDXRD and ID03 agree
        with self.assertRaises(ValueError):
            instrument.motor_unit("foo")  # no instrument has it

    def test_load_path(self):
        text = """
            name = "one"  # a comment

            [[stage]]
            motor = "y"
            kind = "translation"
            axis = [0, 1, 0]
            unit = "mm"

            [[stage]]
            name = "tilt"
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
        self.assertEqual([st["name"] for st in got["stages"]], ["y", "tilt", "om"])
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
            [y, {"kind": "rotation", "axis": [1, 0, 0]}, om],  # no motor and no name
            [y, {**om, "name": "omega"}],  # a motor and a name
            [y, {"name": "om", "kind": "rotation", "axis": [1, 0, 0]}, om],  # a name repeating a motor
            [{**y, "pivot": [1, 0, 0]}, om],  # a translation with a pivot
            [{**y, "kind": "screw"}, om],  # an unknown kind
        ):
            with self.assertRaises(ValueError):
                instrument.check({**base, "stages": stages})

    def test_readings(self):
        inst = instrument.load("ESRF_ID11_NSCOPE")
        pos = {"dty": 5.0, "rot": 30.0, "ntx": 1.5, "nty": -0.25, "ntz": 2.0}
        q = instrument.readings(inst, pos)
        self.assertEqual(q["ntx"], 1500.0)  # mm to um, exactly
        self.assertEqual(q["dty"], 5.0)
        self.assertNotIn("px", q)  # optional, absent
        self.assertNotIn("tilt_y", q)  # no motor
        q = instrument.readings(inst, pos, skip=("rot",))
        self.assertNotIn("rot", q)
        with self.assertRaises(KeyError):
            instrument.readings(inst, {"dty": 5.0, "rot": 30.0})  # ntx ... missing
        self.assertEqual(instrument.to_internal(1.0, "mrad", True), np.degrees(1e-3))
        with self.assertRaises(ValueError):
            instrument.to_internal(1.0, "inch", False)

    def test_stack_motion(self):
        """Readings below the scanned stage enter L, those above it A (gonio.scan_frame); a motor's unit converts."""
        inst = instrument.load("ESRF_ID11_TDXRD")
        pos = {s["motor"]: 0.0 for s in inst["stages"] if s["motor"]}
        q = instrument.readings(inst, {**pos, "samtz": 0.002, "difftz": -0.001}, skip=("diffrz", "diffty"))  # mm
        f = instrument.frame(inst, q, "diffrz", "diffty")
        np.testing.assert_array_equal(f["t_A"], [0.0, 0.0, 2.0])  # above omega: A (mm to um, exact)
        np.testing.assert_array_equal(f["t_L"], [0.0, 0.0, -1.0])  # below: L

        qa = jnp.asarray([q.get(s["name"], 0.0) for s in inst["stages"]])
        g = gonio.scan_frame(instrument.stack(inst), qa, instrument.index(inst, "diffrz"),
                             instrument.index(inst, "diffty"))  # fmt: skip
        for k in f:
            np.testing.assert_array_equal(f[k], g[k])

    def test_coords(self):
        """Coordinates by stage name; an unknown name is refused; a traced one goes through frame (a fit varies it)."""
        inst = instrument.load("ESRF_ID11_NSCOPE")
        with self.assertRaises(KeyError):
            instrument.frame(inst, {"wedge": 1.0}, "rot", "dty")
        with self.assertRaises(KeyError):
            instrument.index(inst, "diffrz")

        def t_L(y0: jax.Array) -> jax.Array:
            return instrument.frame(inst, {"dty": -y0}, "rot", "dty")["t_L"][1]

        self.assertEqual(float(jax.grad(t_L)(3.0)), -1.0)  # t_L = (0, -y0, 0)

    def test_gonio_frame(self):
        """gonio_frame: the offsets, and the dty offset -y0 (y0 given, or the offsets' own)."""
        inst = instrument.load("ESRF_ID11_NSCOPE")
        desc = {"instrument": inst, "omega": "rot", "dty": "dty", "offsets": {"tilt_y": 0.5, "dty": 2.0}}
        f = instrument.gonio_frame(desc, 3.0)
        g = instrument.frame(inst, {"tilt_y": 0.5, "dty": -3.0}, "rot", "dty")
        for k in f:
            np.testing.assert_array_equal(f[k], g[k])
        f = instrument.gonio_frame({**desc, "readings": {"ntx": 4.0}})
        g = instrument.frame(inst, {"tilt_y": 0.5, "dty": 2.0, "ntx": 4.0}, "rot", "dty")
        for k in f:
            np.testing.assert_array_equal(f[k], g[k])

    def test_omega_offset(self):
        """The scanned stage's offset is in A: the frame takes its reading (frm-reduce)."""
        inst = instrument.load("ESRF_ID11_NSCOPE")
        v = jnp.array([1.0, 2.0, 3.0])
        a = gonio.scan_to_lab(v, instrument.frame(inst, {"rot": 30.0}, "rot", "dty"), 10.0, 0.0)
        b = gonio.scan_to_lab(v, instrument.frame(inst, {}, "rot", "dty"), 40.0, 0.0)
        # rotations by 30 + 10 and by 40 deg round differently: a few ulps of the vector's length
        np.testing.assert_allclose(a, b, rtol=0, atol=8 * np.finfo(float).eps * float(jnp.linalg.norm(v)))

    def test_axis_offsets(self):
        """axis_offsets refuses an axis the tilt cannot reach, a tilt above omega and a dty above a rotation."""
        inst = instrument.load("ESRF_ID11_NSCOPE")
        got = instrument.axis_offsets(inst, [0.0, 0.0, 1.0], "rot", "tilt_y", "dty", 5.0)
        self.assertEqual(got, {"tilt_y": 0.0, "dty": 5.0})
        with self.assertRaises(ValueError):
            instrument.axis_offsets(inst, [0.0, 0.1, 1.0], "rot", "tilt_y")  # out of the plane of x and z
        with self.assertRaises(ValueError):
            instrument.axis_offsets(inst, [0.0, 0.0, 1.0], "tilt_y", "rot")  # rot is above tilt_y
        tdxrd = instrument.load("ESRF_ID11_TDXRD")
        with self.assertRaises(ValueError):
            instrument.axis_offsets(tdxrd, [0.0, 0.0, 1.0], "diffrz", "diffry", "samtx")  # above the rotations


if __name__ == "__main__":
    unittest.main()
