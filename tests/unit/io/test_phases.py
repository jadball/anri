from __future__ import annotations

import json
import os
import tempfile
import unittest
import warnings

import h5py
import numpy as np

from anri.io import imaged11, phases

CIF_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "cif")

# P2_1/c (14) in its standard setting, and the same group as P2_1/n (axes chosen otherwise: other absences in h0l), and
# P2_1/c with its origin moved by (1/4, 0, 1/4) (the same absences)
OPS = {
    "c": ("x,y,z", "-x,y+1/2,-z+1/2", "-x,-y,-z", "x,-y+1/2,z+1/2"),
    "n": ("x,y,z", "-x+1/2,y+1/2,-z+1/2", "-x,-y,-z", "x+1/2,-y+1/2,z+1/2"),
    "shifted": ("x,y,z", "-x+1/2,y+1/2,-z", "-x+1/2,-y,-z+1/2", "x,-y+1/2,z+1/2"),
}


def p21c(path: str, ops: tuple) -> str:
    ops_text = "\n".join(f"'{o}'" for o in ops)
    with open(path, "w") as f:
        f.write(f"""data_test
_cell_length_a 5.1
_cell_length_b 6.2
_cell_length_c 7.3
_cell_angle_alpha 90
_cell_angle_beta 101.234567
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 1 21/c 1'
_symmetry_Int_Tables_number 14
loop_
_symmetry_equiv_pos_as_xyz
{ops_text}
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_U_iso_or_equiv
_atom_site_occupancy
Fe1 Fe 0.1 0.2 0.3 0.01 1.0
""")
    return path


class TestPhases(unittest.TestCase):
    def setUp(self):
        warnings.simplefilter("ignore")  # Dans Diffraction's warnings on CIF items

    def test_parse(self):
        self.assertIsNone(phases.parse(None))
        want = {"Ni": "a/Ni.cif", "TiN": "TiN.par"}
        self.assertEqual(phases.parse("Ni=a/Ni.cif, TiN=TiN.par"), want)
        self.assertEqual(phases.parse(["Ni=a/Ni.cif", "TiN=TiN.par"]), want)
        self.assertEqual(phases.parse(want), want)
        self.assertEqual(list(phases.parse("B=b.cif,A=a.cif")), ["B", "A"])  # order kept: the main phase first
        with self.assertRaises(ValueError):
            phases.parse("Ni.cif")
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "run.toml")
            with open(path, "w") as f:
                f.write('[phases]\nNi = "a/Ni.cif"\nTiN = "TiN.par"\n\n[histogram]\nrings = 4\n')
            self.assertEqual(phases.parse(path), want)

    def test_load_cif_and_par(self):
        with tempfile.TemporaryDirectory() as d:
            par = os.path.join(d, "Fe.par")
            imaged11.write_par(par, imaged11.cell_from_lattice([2.87, 2.87, 2.87, 90, 90, 90], 229))
            logged = []
            got = phases.load({"Si": os.path.join(CIF_DIR, "Si.cif"), "Fe": par}, logged.append)
        self.assertEqual(list(got), ["Si", "Fe"])
        self.assertEqual((got["Si"]["kind"], got["Si"]["space_group"]), ("cif", 227))
        self.assertIsNotNone(got["Si"]["structure"])
        self.assertEqual((got["Fe"]["kind"], got["Fe"]["space_group"], got["Fe"]["structure"]), ("par", 229, None))
        np.testing.assert_array_equal(got["Fe"]["lattice"], [2.87, 2.87, 2.87, 90, 90, 90])
        self.assertIn("no CIF", logged[1])
        np.testing.assert_array_equal(phases.structure_factors(got["Fe"], np.eye(3, dtype=int), 0.2), 1.0)
        self.assertIsNone(phases.attenuation(got["Fe"], 0.2))
        self.assertGreater(phases.attenuation(got["Si"], 0.2), 0)

    def test_setting(self):
        """A CIF in another setting of its number is refused; another origin is not."""
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(phases.load({"c": p21c(os.path.join(d, "c.cif"), OPS["c"])})["c"]["space_group"], 14)
            phases.load({"s": p21c(os.path.join(d, "s.cif"), OPS["shifted"])})
            with self.assertRaisesRegex(ValueError, "absences"):
                phases.load({"n": p21c(os.path.join(d, "n.cif"), OPS["n"])})

    def test_from_pars(self):
        with tempfile.TemporaryDirectory() as d:
            imaged11.write_pars(d, {"distance": 1.0}, {"Fe": imaged11.cell_from_lattice([2.87] * 3 + [90] * 3, 229)})
            with open(os.path.join(d, "pars.json")) as f:
                self.assertIn("phases", json.load(f))
            self.assertEqual(phases.from_pars(os.path.join(d, "pars.json")), {"Fe": os.path.join(d, "Fe.par")})

    def test_write_read(self):
        with tempfile.TemporaryDirectory() as d:
            got = phases.load({"Si": os.path.join(CIF_DIR, "Si.cif")})
            path = os.path.join(d, "x.h5")
            with h5py.File(path, "w") as h:
                phases.write(h, got)
            with h5py.File(path, "r") as h:
                back = phases.read(h)
        with open(os.path.join(CIF_DIR, "Si.cif")) as f:
            self.assertEqual(back["Si"]["text"], f.read())
        self.assertEqual(back["Si"]["sha256"], got["Si"]["sha256"])
        self.assertEqual(back["Si"]["space_group"], 227)
        np.testing.assert_array_equal(back["Si"]["lattice"], got["Si"]["lattice"])

    def test_write_cif(self):
        """Only the cell changes, in full precision; the space group and atoms read back as they were."""
        with tempfile.TemporaryDirectory() as d:
            src = p21c(os.path.join(d, "c.cif"), OPS["c"])
            lp = [5.1051, 6.20620001, 7.3073, 90.0, 101.234567, 90.0]
            out = phases.write_cif(src, os.path.join(d, "out.cif"), lp)
            a, b = phases.load({"a": src, "b": out}).values()
        np.testing.assert_array_equal(b["lattice"], lp)
        self.assertEqual(b["space_group"], 14)
        self.assertEqual(sorted(b["structure"].Symmetry.symmetry_operations),
                         sorted(a["structure"].Symmetry.symmetry_operations))  # fmt: skip
        for k in ("u", "v", "w", "uiso", "occupancy"):
            np.testing.assert_array_equal(getattr(b["structure"].Atoms, k), getattr(a["structure"].Atoms, k))


if __name__ == "__main__":
    unittest.main()
