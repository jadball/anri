"""anri.calib.detector.fit_spots stops where it should (theory page, detector, :eq:`det-stop`): converged, its Newton
decrement below TOL, its parameters stable to well within their standard errors, in float32 (the stage's precision)
and float64; in float64 at the truth within its errors (validation, level 4).

The other detector tests turn on x64 for their whole process, and under pytest-xdist a worker may run them before this
file: the float32 test sets float32 itself.
"""

import unittest

import numpy as np

from anri.calib import detector
from anri.maths.utils import float32, float64
from tests.detector_case import rendered_spots

SHARED = detector.SHARED[:6]


def _fit(case: tuple, start: dict) -> dict:
    groups, crystal, geom, row, det, _ = case
    return detector.fit_spots(groups, crystal, geom, row, det, start, knots=1, max_iter=60)


def _starts(res: dict) -> dict:
    return {**{k: res[k] for k in SHARED}, "length": float(res["length"][0])}


class TestStop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with float32():  # the same case whatever an earlier file in this process set (x64 under pytest-xdist)
            cls.case = rendered_spots(8)
        truth = cls.case[-1]
        cls.start = {"bandwidth": truth["bandwidth"] * 1.3, "ky": truth["ky"] * 0.7, "kz": truth["kz"] * 1.4,
                     "core": truth["core"] * 1.3, "wing": truth["wing"] * 0.8, "fraction": 0.15, "length": 80.0}  # fmt: skip

    def _check(self, first: dict, again: dict, tol: float) -> None:
        """Both fits converged; each shared value moved, between them, by less than twice the bound of det-stop: each
        within sqrt(2 tol) of its standard error of the optimum."""
        for r in (first, again):
            self.assertTrue(r["converged"], f"stopped by {r['stop']}, decrement {r['decrement']:.3g}")
            self.assertLess(r["decrement"], tol)
        bound = 2 * np.sqrt(2 * tol)
        for k in SHARED:
            self.assertLess(abs(again[k] - first[k]), bound * first[k + "_se"], k)
        self.assertLess(abs(again["length"][0] - first["length"][0]), bound * first["length_se"][0])

    def test_float64(self):
        """In float64 the rounding is far below TOL: the fit converges, at the truth within its errors."""
        with float64():
            first = _fit(self.case, self.start)
            again = _fit(self.case, _starts(first))
        self._check(first, again, detector.TOL)
        truth = self.case[-1]
        for k in SHARED:  # the truth within 4 standard errors (validation)
            self.assertLess(abs(first[k] - truth[k]), 4 * first[k + "_se"], k)

    def test_float32(self):
        """In float32 (the stage's precision, no omega offset to round: det-omega-zero) the fit converges below TOL,
        and a refit agrees within the bound."""
        with float32():  # whatever an earlier file in this process set
            first = _fit(self.case, self.start)
            again = _fit(self.case, _starts(first))
        self.assertEqual(np.asarray(first["groups"][0]["lam"]).dtype, np.float32)
        self._check(first, again, detector.TOL)


if __name__ == "__main__":
    unittest.main()
