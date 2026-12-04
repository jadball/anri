"""Anri's ID11 instruments agree with DCT's diffractometer definitions (tests/data/dct, DCT's own file).

Not proofs (tests/theory) nor software tests (tests/unit): evidence that anri's stacks follow the conventions of
DCT's (axes, signs, order), read through anri.io.dct. DCT has no dty, chi or difftz stage: they are at zero here.
"""

import os
import unittest

import jax
import numpy as np

from anri.geom import gonio, instrument
from anri.io import dct

jax.config.update("jax_enable_x64", True)

DEFINITIONS = os.path.join(os.path.dirname(__file__), "..", "data", "dct", "diffractometer_definitions.json")


class TestDCT(unittest.TestCase):
    def test_id11(self):
        r = np.random.default_rng(0)
        for station, endstation, readings in (
            (
                "TDXRD",
                "tdxrd",
                {"diffry": 1.7, "samry": -1.53, "samrx": 0.8, "samtx": 5.33, "samty": 8.07, "samtz": -0.2},
            ),
            ("NSCOPE", "nscope", {"ntx": 0.12, "nty": -0.3, "ntz": 1.1}),
        ):
            ours, theirs = instrument.load(station), dct.instrument(DEFINITIONS, "esrf_id11", endstation)
            pos = {s["motor"]: 0.0 for s in ours["stages"] if s["motor"]}
            pos.update(readings)
            omega = "diffrz" if station == "TDXRD" else "rot"
            f_ours, f_theirs = (
                gonio.scan_frame(instrument.stack(i), instrument.readings(i, p, skip=(omega,)),
                                 [s["motor"] for s in i["stages"]].index(omega), None)
                for i, p in ((ours, pos), (theirs, {k: v for k, v in pos.items() if k in readings}))
            )  # fmt: skip
            for _ in range(3):
                v, om = r.normal(size=3) * 100, r.uniform(-180, 180)
                a = gonio.scan_to_lab(v, f_ours, om, 0.0)
                b = gonio.scan_to_lab(v, f_theirs, om, 0.0)
                # the same stages in the same order, the zero ones exact: rounding of a few products of |lab|
                np.testing.assert_allclose(a, b, rtol=0, atol=64 * np.finfo(float).eps * np.abs(b).max())


if __name__ == "__main__":
    unittest.main()
