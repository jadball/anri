import os
import unittest

from anri.io import dct

DEFINITIONS = os.path.join(os.path.dirname(__file__), "..", "..", "data", "dct", "diffractometer_definitions.json")


class TestDCTDefinitions(unittest.TestCase):
    def test_read(self):
        tdxrd = dct.instrument(DEFINITIONS, "esrf_id11")  # the default endstation
        self.assertEqual(tdxrd["name"], "DCT esrf_id11 tdxrd")
        self.assertEqual([s["motor"] for s in tdxrd["stages"]][:4], ["diffry", "diffrz", "samry", "samrx"])
        self.assertEqual((tdxrd["omega"], tdxrd["dty"]), ("diffrz", None))
        self.assertTrue(all(s["motor"] for s in tdxrd["stages"]))
        id03 = dct.instrument(DEFINITIONS, "esrf_id03")  # no endstations; a left-handed base tilt
        self.assertEqual(id03["stages"][0]["axis"], [0.0, -1.0, 0.0])
        id19 = dct.instrument(DEFINITIONS, "esrf_id19")  # a turntable alone
        self.assertEqual(len(id19["stages"]), 4)


if __name__ == "__main__":
    unittest.main()
