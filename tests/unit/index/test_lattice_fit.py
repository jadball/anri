"""Unit tests of anri.index.lattice and the lattice stage: each phase's lattice from a powder pattern."""

from __future__ import annotations

import os
import tempfile
import unittest
import warnings

import h5py
import jax.numpy as jnp
import numpy as np

import anri.io
from anri.index import lattice, stages
from anri.maths.utils import float64

CIF = os.path.join(os.path.dirname(__file__), "..", "..", "data", "cif")
WL = 12.398419843320026 / 43.6
# Ti-6Al-4V-like: alpha (P6_3/mmc) with a and c moved from pure Ti's by different amounts, and beta (Im-3m)
TRUE = {"alpha": ([2.925, 2.925, 4.670, 90.0, 90.0, 120.0], 194), "beta": ([3.20, 3.20, 3.20, 90.0, 90.0, 90.0], 229)}
BETA_START = [3.22, 3.22, 3.22, 90.0, 90.0, 90.0]


def pattern(lo: float = 5.0, hi: float = 14.0, step: float = 0.005, seed: int = 0) -> tuple:
    """A noisy two-phase pattern made by lattice.model at TRUE: widths 0.012 and 0.03 tan(theta) deg."""
    rng = np.random.default_rng(seed)
    tth = np.arange(lo, hi, step) + step / 2
    y = np.zeros_like(tth)
    with float64():
        T = lattice.chebyshev(2 * (tth - lo) / (hi - lo) - 1, 2)
        for n, (lp, sg) in TRUE.items():
            li = lattice.lines(lp, sg, WL, hi + 1)
            c = np.asarray(lattice.two_theta(li["p"], li["q"], WL))
            sig = np.hypot(0.012, 0.03 * np.tan(np.radians(c) / 2))
            area = rng.uniform(0.5, 2.0, len(c)) * (1.0 if n == "alpha" else 0.6)
            bg = jnp.array([0.05, 0.01, 0.0]) if n == "alpha" else jnp.zeros(3)
            y += np.asarray(lattice.model(tth - step / 2, step, c, sig, area, T, bg))
    sigma = 0.01 + 0.02 * np.sqrt(y)
    return tth, y + rng.normal(0.0, 1.0, len(y)) * sigma, sigma


def starts(alpha_lattice: np.ndarray, hi: float, beta: list = BETA_START) -> dict:
    out = {}
    for n, lp, sg in (("alpha", alpha_lattice, 194), ("beta", beta, 229)):
        out[n] = lattice.lines(lp, sg, WL, hi * 1.02 + 1)
        out[n]["lattice"] = np.asarray(lp, float)
    return out


def quiet(msg: str) -> None:
    pass


class TestFit(unittest.TestCase):
    def setUp(self):
        warnings.simplefilter("ignore")  # Dans Diffraction's warnings on CIF items

    def test_recovers_two_phases(self):
        """From pure Ti's CIF (a 0.4 % and c 0.6 % off) and beta 0.6 % off, both lattices come back within a few
        esds, with chi^2 per degree of freedom near 1 and line strains within theirs."""
        tth, y, sigma = pattern()
        ti = anri.io.phases.load({"alpha": os.path.join(CIF, "Ti.cif")})["alpha"]["lattice"]
        res = lattice.fit(tth, y, sigma, starts(ti, 14.0), WL, log=quiet)
        nu = len(y) - res["n_free"]  # chi^2 / nu of a fit to Gaussian noise: mean 1, sd sqrt(2 / nu)
        self.assertLess(abs(res["chi2"] / nu - 1), 5 * np.sqrt(2 / nu))
        for n, r in res["phases"].items():
            want = np.array(TRUE[n][0])
            np.testing.assert_allclose(r["lattice"][:3], want[:3], atol=float(4 * r["lattice_esd"][:3].max()))
            np.testing.assert_array_equal(r["lattice"][3:], want[3:])  # angles the space group fixes
            self.assertEqual(float(r["lattice_esd"][3:].max()), 0.0)
            # a = b within the space group, to the rounding of G = inv(G*) (_lattice_of): each element of an inverse
            # is good to n cond(G*) eps relatively (n = 3), and the square root halves that
            Gs = np.einsum("k,kij->ij", r["p"], lattice.lines(r["lattice_start"], TRUE[n][1], WL, 5.0)["basis"])
            eps = np.finfo(float).eps
            self.assertLessEqual(abs(r["lattice"][0] - r["lattice"][1]), 1.5 * np.linalg.cond(Gs) * eps * r["lattice"][0])
            iso = r["isolated"]
            self.assertGreater(iso.sum(), 2)
            self.assertLess(float(np.max(np.abs(r["strain"][iso]) / r["strain_esd"][iso])), 4.0)
            self.assertGreaterEqual(float(r["area"].min()), 0.0)  # the areas are bounded below by zero
        self.assertTrue(all(s[2] for s in res["steps"][-2:]))  # the fits reported (the levels are a start)

    def test_start(self):
        """The start (lattice.rst, the blurred grid) finds beta from either side, 1.6 % out, beyond the start of the
        other test: both lattices come back as there."""
        tth, y, sigma = pattern()
        ti = anri.io.phases.load({"alpha": os.path.join(CIF, "Ti.cif")})["alpha"]["lattice"]
        for b in (3.15, 3.25):
            res = lattice.fit(tth, y, sigma, starts(ti, 14.0, [b, b, b, 90.0, 90.0, 90.0]), WL, log=quiet)
            for n, r in res["phases"].items():
                np.testing.assert_allclose(r["lattice"][:3], TRUE[n][0][:3], atol=float(4 * r["lattice_esd"][:3].max()))

    def test_rank(self):
        """A hexagonal phase whose only line in range is 100 does not determine c: refused."""
        tth = np.arange(6.2, 6.7, 0.005) + 0.0025
        start = starts(np.array(TRUE["alpha"][0]), 7.0)
        with self.assertRaisesRegex(ValueError, "determine 1 of its 2"):
            lattice.fit(tth, np.ones_like(tth), np.ones_like(tth), {"alpha": start["alpha"]}, WL, log=quiet)

    def test_lattice_not_allowed(self):
        """A lattice the space group does not allow (a cubic phase with a != b) is refused."""
        with self.assertRaisesRegex(ValueError, "not one space group 229 allows"):
            lattice.lines([3.2, 3.3, 3.2, 90, 90, 90], 229, WL, 15.0)


class TestStage(unittest.TestCase):
    def setUp(self):
        warnings.simplefilter("ignore")

    def test_stage(self):
        """The stage reads the phases the powder stage recorded, writes the fitted lattices as CIFs that load back
        with the same structure, and records where they came from."""
        tth, y, sigma = pattern()
        with tempfile.TemporaryDirectory() as tmp:
            beta = anri.io.phases.write_cif(os.path.join(CIF, "Fe.cif"), os.path.join(tmp, "beta.cif"), BETA_START)
            table = {"alpha": os.path.join(CIF, "Ti.cif"), "beta": beta}
            powder = os.path.join(tmp, "x_powder.h5")
            with h5py.File(powder, "w") as h:
                anri.io.provenance.write_provenance(h, "powder", None, {}, {"wavelength": WL})
                anri.io.phases.write(h, anri.io.phases.load(table))
                h["tth"], h["intensity"], h["sigma"] = tth, y, sigma
                h["coverage"] = np.ones_like(tth)
            out = stages.stage_lattice(powder, tth_max=14.0, log=quiet)
            self.assertEqual(out, os.path.join(tmp, "x_powder_lattice.h5"))
            prov = anri.io.provenance.read_provenance(out)
            self.assertEqual(prov["stage"], "lattice")
            with h5py.File(out, "r") as h:
                files = {n: h[f"phases/{n}"].attrs["file"] for n in TRUE}
                fitted = {n: h[f"phases/{n}"].attrs["lattice"] for n in TRUE}
                self.assertEqual(h["model"].shape, h["tth"].shape)
                self.assertEqual(list(anri.io.phases.read(h)), ["alpha", "beta"])
            got = anri.io.phases.load(files)
            for n in TRUE:
                self.assertEqual(files[n], os.path.join(tmp, f"x_powder_lattice_{n}.cif"))
                np.testing.assert_array_equal(got[n]["lattice"], fitted[n])
                np.testing.assert_allclose(got[n]["lattice"][:3], TRUE[n][0][:3], rtol=1e-4)
                self.assertEqual(got[n]["space_group"], TRUE[n][1])
            with open(files["alpha"]) as f:
                self.assertIn(f"lattice fitted by {out}", f.read())
            np.testing.assert_array_equal(prov["results"]["files"], [files["alpha"], files["beta"]])
            only = stages.stage_lattice(powder, os.path.join(tmp, "b.h5"), select="beta", tth_max=14.0, log=quiet)
            with h5py.File(only, "r") as h:
                self.assertEqual(list(h["phases"]), ["beta"])
            with self.assertRaisesRegex(ValueError, "not among"):
                stages.stage_lattice(powder, os.path.join(tmp, "c.h5"), select="gamma", log=quiet)


if __name__ == "__main__":
    unittest.main()
