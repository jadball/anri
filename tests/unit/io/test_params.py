from __future__ import annotations

import argparse
import os
import tempfile
import unittest

import numpy as np

from anri.io import params


def stage_x(source: str, out: str | None = None, *, n: int = 3, step: float | None = None, name: str = "a",
            bins: tuple = (0.5, 0.25), rings: int | list[int] = 6, flag: bool = True,
            phases: str | dict | None = None, command: str | None = None, origin: dict | None = None,
            log=print) -> str:  # fmt: skip
    """A stage.

    Parameters
    ----------
    source
        Input file
    n
        A count, :func:`len` of
        something
    step
        A step, ``deg``
    """
    return source


class TestParams(unittest.TestCase):
    def test_options(self):
        o = params.options(stage_x, skip=("source",))
        self.assertEqual(list(o), ["n", "step", "name", "bins", "rings", "flag", "phases"])
        self.assertEqual(o["n"]["help"], "A count, len of something")
        self.assertEqual(o["step"]["help"], "A step, deg")
        self.assertEqual(o["n"]["default"], 3)

    def _parse(self, argv):
        p = argparse.ArgumentParser()
        params.add_options(p, stage_x)
        return vars(p.parse_args(argv))

    def test_command_line(self):
        self.assertEqual(self._parse([]), {})  # nothing given: nothing set, so resolve can tell a default
        g = self._parse(["f.h5", "--n", "4", "--step", "none", "--bins", "1", "2", "--rings", "9,10", "--no-flag"])
        self.assertEqual(g, {"source": "f.h5", "n": 4, "step": None, "bins": [1.0, 2.0], "rings": [9, 10],
                             "flag": False})  # fmt: skip
        self.assertEqual(self._parse(["--step", "0.5"])["step"], 0.5)
        self.assertEqual(self._parse(["--phases", "A=a.cif,B=b.par"])["phases"], {"A": "a.cif", "B": "b.par"})
        self.assertEqual(self._parse(["--phases", "run.toml"])["phases"], "run.toml")
        with self.assertRaises(SystemExit):
            self._parse(["--n", "x"])

    def test_resolve(self):
        kwargs, sources = params.resolve(stage_x, {"n": 5, "bins": [1.0, 2.0], "other": 1},
                                         {"n": 4, "step": "none", "name": "b"}, skip=("source",))  # fmt: skip
        self.assertEqual(kwargs, {"n": 5, "step": None, "name": "b", "bins": (1.0, 2.0), "rings": 6, "flag": True,
                                  "phases": None})  # fmt: skip
        self.assertEqual(sources, {"n": "command line", "step": "file", "name": "file", "bins": "command line",
                                   "rings": "default", "flag": "default", "phases": "default"})  # fmt: skip
        with self.assertRaises(KeyError):
            params.resolve(stage_x, {}, {"nope": 1}, skip=("source",))
        with self.assertRaises(KeyError):
            params.resolve(stage_x, {}, {})  # source is required

    def test_shared_table(self):
        """[phases] is the phases option of every stage that takes it, and of no other."""
        tables = {"phases": {"A": "a.cif"}, "x": {"n": 4}}
        self.assertEqual(params.stage_table(tables, "x", stage_x), {"n": 4, "phases": {"A": "a.cif"}})

        def stage_y(source: str, *, m: int = 1) -> str:
            return source

        self.assertEqual(params.stage_table(tables, "y", stage_y), {})
        with self.assertRaises(KeyError):
            params.stage_table({"phases": {"A": "a"}, "x": {"phases": {"B": "b"}}}, "x", stage_x)

    def test_gonio_options(self):
        """[gonio]'s instrument and roles are the options of those names of every stage that takes them."""

        def stage_g(source: str, *, instrument: str | None = None, omega: str | None = None, n: int = 1) -> str:
            return source

        tables = {"gonio": {"instrument": "ESRF_ID11_NSCOPE", "omega": "rot", "dty": "dty", "offsets": {}}, "g": {"n": 2}}
        self.assertEqual(params.stage_table(tables, "g", stage_g), {"n": 2, "instrument": "ESRF_ID11_NSCOPE", "omega": "rot"})
        self.assertEqual(params.stage_table(tables, "x", stage_x), {})
        kwargs, sources = params.resolve(stage_g, {"omega": "diffrz"}, params.stage_table(tables, "g", stage_g),
                                         skip=("source",))  # fmt: skip
        self.assertEqual((kwargs["omega"], sources["omega"], sources["instrument"]), ("diffrz", "command line", "file"))
        with self.assertRaises(KeyError):
            params.stage_table({"gonio": {"omega": "rot"}, "g": {"omega": "rot"}}, "g", stage_g)

    def test_scan_gonio_skips_group_record(self):
        """A fitted offsets group's record (calib params: ``group``, ``correlation``) is not read as a stage."""
        from anri.geom import instrument

        inst = instrument.load("ESRF_ID11_NSCOPE")
        offsets = {"rot": {"value": 0.05, "unit": "deg"}, "dty": {"value": -1.5, "unit": "um"},
                   "group": {"fit": "abc", "partners": [], "held": []}, "correlation": [[1.0, 0.1], [0.1, 1.0]]}  # fmt: skip
        g = params.scan_gonio({"gonio": {"offsets": offsets}}, inst, "rot", "dty")
        self.assertEqual(g["offsets"], {"rot": 0.05, "dty": -1.5})
        with self.assertRaises(KeyError):  # a real unknown stage is still refused
            params.scan_gonio({"gonio": {"offsets": {"nostage": {"value": 1.0, "unit": "deg"}}}}, inst, "rot", "dty")

    def test_record(self):
        values = {"source": "f", "out": None, "n": 3, "step": None, "name": "c", "bins": [0.5, 0.25], "rings": 6,
                  "flag": True, "phases": None, "command": None, "origin": None, "log": print}  # fmt: skip
        opts, sources, text = params.record(stage_x, values, skip=("source",))
        self.assertEqual(opts["step"], None)
        self.assertEqual(sources["name"], "call")
        self.assertEqual(sources["bins"], "default")
        self.assertIsNone(text)
        origin = {"sources": dict.fromkeys(opts, "file"), "text": "[x]\n"}
        self.assertEqual(params.record(stage_x, values, origin, skip=("source",))[1:], (origin["sources"], "[x]\n"))

    def test_round_trip(self):
        tables = {"phases": {"A": "a.cif"}, "x": {"n": 3, "step": None, "bins": (0.5, 0.25), "rings": [9, 10],
                                                  "flag": False}}  # fmt: skip
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "p.toml")
            with open(path, "w", encoding="utf-8") as f:
                f.write(params.dumps(tables))
            read, text = params.read(path)
        self.assertIn('step = "none"', text)
        kwargs, _ = params.resolve(stage_x, {}, params.stage_table(read, "x", stage_x), skip=("source",))
        self.assertEqual({k: kwargs[k] for k in tables["x"]}, tables["x"])
        self.assertEqual(kwargs["phases"], {"A": os.path.join(d, "a.cif")})  # relative to the parameter file


if __name__ == "__main__":
    unittest.main()


def _files(folder: str, files: dict) -> None:
    for name, text in files.items():
        path = os.path.join(folder, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)


POSE = ('[detector.eiger.pose]\ngroup = { fitted = "si.h5", id = "1" }\n'
        'distance = { value = 1.5e5, unit = "um" }\ncentre = { value = [1.0, 2.0], unit = "px" }\n'
        "correlation = [[1.0, 0.1], [0.1, 1.0]]\n")  # fmt: skip


class TestLoad(unittest.TestCase):
    def test_bases_and_paths(self):
        """Bases from other folders; paths relative to the file naming them; the merged text loads to the same tables."""
        with tempfile.TemporaryDirectory() as d:
            _files(d, {"tiers/eiger.toml": '[detector.eiger.spatial]\nkind = "nexus"\nfile = "newSpatial.h5"\n'
                                           'centre_offset = 0.0\n[phases]\nSi = "Si.cif"\n',
                       "exp/block.toml": 'base = ["../tiers/eiger.toml"]\n[fit]\nn = 4\n',
                       "tiers/newSpatial.h5": "corners"})  # fmt: skip  (read for its hash only, here)
            got = params.load(os.path.join(d, "exp", "block.toml"))
            self.assertEqual(got["tables"]["detector"]["eiger"]["spatial"]["file"], os.path.join(d, "tiers", "newSpatial.h5"))
            self.assertEqual(got["tables"]["phases"]["Si"], os.path.join(d, "tiers", "Si.cif"))
            tables, text = params.read(os.path.join(d, "exp", "block.toml"))
            self.assertEqual(params.tomllib.loads(text), tables)
            self.assertIn("detector.eiger.spatial <- " + os.path.join(d, "tiers", "eiger.toml"), text)
            self.assertEqual(params.detector(tables), ("eiger", tables["detector"]["eiger"]))
            with self.assertRaises(KeyError):
                params.detector(tables, "pilatus")

    def test_instrument_path(self):
        """gonio.instrument is a built-in instrument, or a path relative to the file that names it."""
        with tempfile.TemporaryDirectory() as d:
            _files(d, {"tiers/station.toml": '[gonio]\ninstrument = "mine.toml"\n',
                       "tiers/nscope.toml": '[gonio]\ninstrument = "ESRF_ID11_NSCOPE"\n',
                       "a.toml": 'base = ["tiers/station.toml"]\n', "b.toml": 'base = ["tiers/nscope.toml"]\n'})  # fmt: skip
            got = params.load(os.path.join(d, "a.toml"))["tables"]["gonio"]["instrument"]
            self.assertEqual(got, os.path.join(d, "tiers", "mine.toml"))
            self.assertEqual(params.load(os.path.join(d, "b.toml"))["tables"]["gonio"]["instrument"], "ESRF_ID11_NSCOPE")

    def test_refusals(self):
        with tempfile.TemporaryDirectory() as d:
            _files(d, {"a.toml": 'base = ["b.toml"]\n', "b.toml": 'base = ["a.toml"]\n',
                       "c.toml": 'base = "b.toml"\n',
                       "u.toml": '[beam]\nwavelength = { value = 0.2, unit = "furlong" }\n',
                       "n.toml": '[beam]\nwavelength = { value = 0.2 }\n',
                       "t.toml": '[beam]\nwavelength = 0.2\n', "t2.toml": 'base = ["t.toml"]\n[beam.wavelength]\nx = 1\n'})  # fmt: skip
            for name, match in (("a.toml", "build on themselves"), ("c.toml", "list"), ("u.toml", "unknown unit"),
                                ("n.toml", "no unit"), ("t2.toml", "table here")):  # fmt: skip
                with self.assertRaisesRegex(ValueError, match):
                    params.load(os.path.join(d, name))

    def test_groups(self):
        """A group is replaced whole or not at all; a pointer (spatial) is replaced whole."""
        with tempfile.TemporaryDirectory() as d:
            _files(d, {"pose.toml": POSE + '[detector.eiger.spatial]\nkind = "nexus"\nfile = "x.h5"\ncentre_offset = 0.0\n',
                       "part.toml": 'base = ["pose.toml"]\n[detector.eiger.pose]\ndistance = { value = 1.6e5, unit = "um" }\n',
                       "all.toml": 'base = ["pose.toml"]\n[detector.eiger.pose]\ndistance = { value = 1.6e5, unit = "um" }\n'
                                   'centre = { value = [3.0, 4.0], unit = "px" }\n',
                       "refit.toml": 'base = ["pose.toml"]\n' + POSE.replace('id = "1"', 'id = "2"').replace("1.5e5", "1.7e5"),
                       "edf.toml": 'base = ["pose.toml"]\n[detector.eiger.spatial]\nkind = "edf"\nfile = ["x.edf", "y.edf"]\n'})  # fmt: skip
            with self.assertRaisesRegex(ValueError, r"sets \['distance'\] of the group detector.eiger.pose"):
                params.load(os.path.join(d, "part.toml"))
            got = params.load(os.path.join(d, "all.toml"))
            pose = got["tables"]["detector"]["eiger"]["pose"]
            self.assertEqual(sorted(pose), ["centre", "distance"])  # the old group and its correlation dropped
            self.assertTrue(any("dropped with its group" in n for n, _, _ in got["overrides"]))
            pose = params.load(os.path.join(d, "refit.toml"))["tables"]["detector"]["eiger"]["pose"]
            self.assertEqual((pose["group"]["id"], pose["distance"]["value"]), ("2", 1.7e5))
            spatial = params.load(os.path.join(d, "edf.toml"))["tables"]["detector"]["eiger"]["spatial"]
            self.assertEqual(sorted(spatial), ["file", "kind"])  # no stale centre_offset

    def test_groups_side_by_side(self):
        """Groups of different quantities share a table; only a quantity set in one group but not its others collides."""
        wl = '[beam]\ngroup = { fitted = "cal.h5", id = "1" }\nwavelength = { value = 0.2, unit = "angstrom" }\n'
        spreads = ('[beam]\ngroup = { fitted = "det.h5", id = "2" }\nbandwidth = { value = 1e-3, unit = "1" }\n'
                   'fwhm = { value = 2.0, unit = "um" }\ncorrelation = [[1.0, -0.8], [-0.8, 1.0]]\n')  # fmt: skip
        with tempfile.TemporaryDirectory() as d:
            _files(d, {"cal.toml": wl + 'polarisation = { value = 0.99, unit = "1" }\n', "both.toml": 'base = ["cal.toml"]\n' + spreads,
                       "bad.toml": 'base = ["both.toml"]\n[beam]\nbandwidth = { value = 2e-3, unit = "1" }\n',
                       "new_wl.toml": 'base = ["both.toml"]\n' + wl.replace('id = "1"', 'id = "3"')})  # fmt: skip
            got = params.load(os.path.join(d, "both.toml"))
            beam = got["tables"]["beam"]
            g = params.groups(beam)
            self.assertEqual([(r["id"], sorted(r["quantities"])) for r in g],
                             [("1", ["polarisation", "wavelength"]), ("2", ["bandwidth", "fwhm"])])  # fmt: skip
            self.assertEqual(g[1]["correlation"][0][1], -0.8)
            self.assertNotIn("correlation", beam)  # each group's inside its record
            tables, text = params.read(os.path.join(d, "both.toml"))
            self.assertEqual(params.tomllib.loads(text), tables)  # the merged text reads back
            with open(os.path.join(d, "merged.toml"), "w") as f:
                f.write(text)
            self.assertEqual(params.groups(params.load(os.path.join(d, "merged.toml"))["tables"]["beam"]), g)
            with self.assertRaisesRegex(ValueError, r"sets \['bandwidth'\] of the group beam"):
                params.load(os.path.join(d, "bad.toml"))
            with self.assertRaisesRegex(ValueError, r"sets \['wavelength'\] of the group beam"):
                params.load(os.path.join(d, "new_wl.toml"))  # the calibration's group also holds the polarisation


    def test_group_names_members(self):
        """A record naming its quantities has those only: the day's wedge, copied into a block beside the block's own
        dty, leaves dty free to change."""
        block = ('[gonio.offsets]\ngroup = { fitted = "rot.h5", id = "1", quantities = ["diffry"] }\n'
                 'diffry = { value = 0.01, unit = "deg", source = "fitted" }\ncorrelation = [[1.0]]\n'
                 'diffty = { value = -14000.0, unit = "um" }\n')  # fmt: skip
        with tempfile.TemporaryDirectory() as d:
            _files(d, {"block.toml": block, "moved.toml": 'base = ["block.toml"]\n[gonio.offsets]\ndiffty = { value = -13990.0, unit = "um" }\n',
                       "redone.toml": 'base = ["block.toml"]\n[gonio.offsets]\ndiffry = { value = 0.0, unit = "deg" }\n'})  # fmt: skip
            g = params.groups(params.load(os.path.join(d, "block.toml"))["tables"]["gonio"]["offsets"])
            self.assertEqual([r["quantities"] for r in g], [["diffry"]])
            offsets = params.load(os.path.join(d, "moved.toml"))["tables"]["gonio"]["offsets"]
            self.assertEqual((offsets["diffty"]["value"], [r["quantities"] for r in params.groups(offsets)]),
                             (-13990.0, [["diffry"]]))  # fmt: skip
            redone = params.load(os.path.join(d, "redone.toml"))  # its every member set again: replaced whole
            self.assertEqual(params.groups(redone["tables"]["gonio"]["offsets"]), [])

    def test_layout_refusals(self):
        """The convergence in [beam], a sensor of one quantity and two optics tables are refused, saying where."""
        with tempfile.TemporaryDirectory() as d:
            _files(d, {"conv.toml": '[beam]\nconvergence = { value = [8e-5, 8e-5], unit = "rad" }\n',
                       "sensor.toml": '[detector.eiger]\nsensor = { value = [111.0, 750.0], unit = "um" }\n',
                       "al.toml": "[optics.al_crl]\nlenses = 102\n", "si.toml": "[optics.si_lens]\nrow = 3\n",
                       "two.toml": 'base = ["al.toml", "si.toml"]\n'})  # fmt: skip
            for name, match in (("conv.toml", r"\[optics.al_crl\] convergence"), ("sensor.toml", "thickness"),
                                ("two.toml", "2 optics tables")):  # fmt: skip
                with self.assertRaisesRegex(ValueError, match):
                    params.load(os.path.join(d, name))

    def test_tiers(self):
        """Each quantity's tier, from its name."""
        want = {"gonio.instrument": "station", "gonio.offsets.dty": "block", "detector.eiger.shape": "detector",
                "detector.eiger.sensor.thickness": "detector", "detector.eiger.max_rate": "detector",
                "detector.eiger.sensor.absorption": "detector_energy", "detector.eiger.psf.core": "detector_energy",
                "detector.eiger.threshold": "detector_energy", "beam.wavelength": "beam", "beam.bandwidth": "beam",
                "beam.fwhm": "block", "optics.al_crl.convergence": "optics", "detector.eiger.pose.tilts[0]": "setup",
                "phases.Fe": None}  # fmt: skip
        self.assertEqual({q: params.tier(q) for q in want}, want)

    def test_partners(self):
        """par-partners on hand-written files: two lenses at one energy (the theory page's worked example) load; a
        chain mixing one fit's groups with another's is refused, naming both, unless accepted (logged); a held value
        changed since is refused."""
        def group(fid: str, partners: list, held: dict) -> str:
            h = ", ".join(f'"{q}" = ' + (f'"{r}"' if isinstance(r, str) else "{ " + r[0] + " }") for q, r in held.items())
            return f'group = {{ fitted = "{fid}.h5", id = "{fid}", partners = {partners!r}, held = {{ {h} }} }}\n'.replace("'", '"')

        nominal = ('value = 750.0, unit = "um", source = "nominal"',)  # a held value (a fit id is a string)
        pose = ['detector.eiger.pose.distance']
        spreads = ["beam.bandwidth", "optics.al_crl.convergence", "detector.eiger.psf.core"]
        files = {
            "det.toml": '[detector.eiger.sensor]\nthickness = { value = 750.0, unit = "um", source = "nominal" }\n',
            # the Al rotation: wavelength and the Al setup's pose
            "beam.toml": "[beam]\n" + group("rotAl", pose, {}) + 'wavelength = { value = 0.23, unit = "angstrom" }\n',
            "al_setup.toml": "[detector.eiger.pose]\n" + group("rotAl", ["beam.wavelength"], {})
                             + 'distance = { value = 1.5e5, unit = "um" }\n',
            # the Si rotation, holding the Al rotation's wavelength
            "si_setup.toml": "[detector.eiger.pose]\n" + group("rotSi", [], {"beam.wavelength": "rotAl"})
                             + 'distance = { value = 1.6e5, unit = "um" }\n',
            # the Al detector fit: bandwidth, the Al lens's convergence and the core, holding the sensor
            "beam_det.toml": 'base = ["beam.toml"]\n[beam]\n' + group("detAl", spreads[1:], {
                "detector.eiger.sensor.thickness": nominal, "beam.wavelength": "rotAl"})
                + 'bandwidth = { value = 1e-3, unit = "1" }\n',
            "al.toml": "[optics.al_crl]\n" + group("detAl", [spreads[0], spreads[2]], {"beam.wavelength": "rotAl"})
                       + 'convergence = { value = [6e-5, 6e-5], unit = "rad" }\n',
            "det_e.toml": "[detector.eiger.psf]\n" + group("detAl", spreads[:2], {"beam.wavelength": "rotAl"})
                          + 'core = { value = 0.2, unit = "px" }\n',
            # the Si detector fit, the point spread and bandwidth held
            "si.toml": "[optics.si_lens]\n" + group("detSi", [], {"beam.bandwidth": "detAl", "detector.eiger.psf.core":
                                                                  "detAl", "detector.eiger.sensor.thickness": nominal})
                       + 'convergence = { value = [8e-5, 7e-5], unit = "rad" }\n',
            # a later bandwidth, from a fit of its own
            "beam_new.toml": 'base = ["beam.toml"]\n[beam]\n' + group("detNew", [], {})
                             + 'bandwidth = { value = 2e-3, unit = "1" }\n',
            "det_thick.toml": '[detector.eiger.sensor]\nthickness = { value = 500.0, unit = "um", source = "nominal" }\n',
        }  # fmt: skip
        chains = {"al_block.toml": ["det.toml", "beam_det.toml", "al.toml", "det_e.toml", "al_setup.toml"],
                  "si_block.toml": ["det.toml", "beam_det.toml", "si.toml", "det_e.toml", "si_setup.toml"],
                  "mixed.toml": ["det.toml", "beam_new.toml", "al.toml", "det_e.toml", "al_setup.toml"],
                  "thick.toml": ["det_thick.toml", "beam_det.toml", "si.toml", "det_e.toml", "si_setup.toml"]}  # fmt: skip
        with tempfile.TemporaryDirectory() as d:
            _files(d, files)
            _files(d, {n: f"base = {b!r}\n".replace("'", '"') for n, b in chains.items()})
            for ok in ("al_block.toml", "si_block.toml"):
                self.assertEqual(params.load(os.path.join(d, ok))["accepted"], [])
            with self.assertRaisesRegex(ValueError, "(optics.al_crl.convergence|detector.eiger.psf.core) was fitted with "
                                                    "beam.bandwidth from fit detAl; this chain has it from fit detNew"):  # fmt: skip
                params.load(os.path.join(d, "mixed.toml"))
            with self.assertRaisesRegex(ValueError, r"holding detector.eiger.sensor.thickness = 750.0 um \(nominal\); "
                                                    "this chain has 500.0 um"):  # fmt: skip
                params.load(os.path.join(d, "thick.toml"))
            _files(d, {"accepted.toml": 'base = ["mixed.toml"]\naccept = ["optics.al_crl.convergence", '
                                        '"detector.eiger.psf.core"]\n'})  # fmt: skip
            logged = []
            _, text = params.read(os.path.join(d, "accepted.toml"), logged.append)
            self.assertEqual(sum("accepted" in m for m in logged), 2)
            self.assertIn('accept = ["optics.al_crl.convergence", "detector.eiger.psf.core"]', text)  # the record
            self.assertEqual(params.tomllib.loads(text)["accept"], ["optics.al_crl.convergence", "detector.eiger.psf.core"])
            self.assertIn("fit detSi", params.fits(os.path.join(d, "si_block.toml")))
            _files(d, {"old.toml": '[beam]\ngroup = { fitted = "x.h5", id = "1", held = ["beam.bandwidth"] }\n'
                                   'wavelength = { value = 0.2, unit = "angstrom" }\n'})  # fmt: skip
            with self.assertRaisesRegex(ValueError, "write the calibration again"):
                params.load(os.path.join(d, "old.toml"))


GEOMETRY = ('[gonio]\ninstrument = "ESRF_ID11_TDXRD"\nomega = "diffrz"\ndty = "diffty"\n'
            '[gonio.offsets]\ndiffry = { value = 0.0213, unit = "deg" }\ndiffty = { value = -0.0123, unit = "mm" }\n'
            '[beam]\nwavelength = { value = 70.0, unit = "keV" }\n'
            '[detector.eiger]\norientation = [-1, 0, 0, -1]\npixel_size = { value = [75.0, 75.0], unit = "um" }\n'
            'mask = "mask.edf"\nshape = [2162, 2068]\n'
            '[detector.eiger.pose]\ndistance = { value = 0.15, unit = "m" }\n'
            'centre = { value = [1095.0, 1027.0], unit = "px" }\ntilts = { value = [1.0, 2.0, 3.0], unit = "mrad" }\n'
            '[phases]\nFe = "Fe.cif"\n')  # fmt: skip


class TestFileHashes(unittest.TestCase):
    """Distortion files and masks by content (parameters page, "Files by content")."""

    def _files(self, d):
        for name, data in (("dx.edf", b"dx"), ("dy.edf", b"dy"), ("mask.edf", b"mask")):
            with open(os.path.join(d, name), "wb") as f:
                f.write(data)
        return params._sha256(os.path.join(d, "dx.edf")), params._sha256(os.path.join(d, "mask.edf"))

    def test_filled_checked_refused(self):
        with tempfile.TemporaryDirectory() as d:
            hx, hm = self._files(d)
            p = os.path.join(d, "det.toml")
            with open(p, "w") as f:
                f.write('[detector.eiger]\nmask = "mask.edf"\n'
                        '[detector.eiger.spatial]\nkind = "edf"\nfile = ["dx.edf", "dy.edf"]\n')  # fmt: skip
            det = params.load(p)["tables"]["detector"]["eiger"]
            self.assertEqual(det["mask"], {"file": os.path.join(d, "mask.edf"), "sha256": hm})  # a path becomes a table
            self.assertEqual(det["spatial"]["sha256"][0], hx)
            self.assertEqual(params.mask_path(det), os.path.join(d, "mask.edf"))
            text = params.read(p)[1]
            self.assertIn(hm, text)  # the merged file a stage stores holds the hashes
            with open(p, "w") as f:  # a right hash passes, a wrong one is refused
                f.write(f'[detector.eiger]\nmask = {{ file = "mask.edf", sha256 = "{hm}" }}\n')
            params.load(p)
            with open(p, "w") as f:
                f.write('[detector.eiger]\nmask = { file = "mask.edf", sha256 = "0000" }\n')
            with self.assertRaises(ValueError):
                params.load(p)
            with open(p, "w") as f:  # one hash for two files
                f.write(f'[detector.eiger.spatial]\nkind = "edf"\nfile = ["dx.edf", "dy.edf"]\nsha256 = "{hx}"\n')
            with self.assertRaises(ValueError):
                params.load(p)

    def test_mask_goes_whole(self):
        """A later file's mask replaces the earlier one whole: its hash is not kept for another file."""
        with tempfile.TemporaryDirectory() as d:
            _, hm = self._files(d)
            with open(os.path.join(d, "other.edf"), "wb") as f:
                f.write(b"other")
            with open(os.path.join(d, "base.toml"), "w") as f:
                f.write(f'[detector.eiger]\nmask = {{ file = "mask.edf", sha256 = "{hm}" }}\n')
            p = os.path.join(d, "top.toml")
            with open(p, "w") as f:
                f.write('base = ["base.toml"]\n[detector.eiger]\nmask = "other.edf"\n')
            det = params.load(p)["tables"]["detector"]["eiger"]
            self.assertEqual(det["mask"]["file"], os.path.join(d, "other.edf"))
            self.assertEqual(det["mask"]["sha256"], params._sha256(os.path.join(d, "other.edf")))


class TestGeometry(unittest.TestCase):
    def test_load_geometry(self):
        """A parameter file's geometry: ImageD11's keys in its units, the offsets by stage kind, y0 = -dty's offset."""
        with tempfile.TemporaryDirectory() as d:
            _files(d, {"g/block.toml": GEOMETRY, "g/nogonio.toml": GEOMETRY.split("[beam]")[0].replace(
                "instrument", "# instrument") + "[beam]" + GEOMETRY.split("[beam]")[1],
                       "g/mask.edf": "a mask"})  # fmt: skip  (a stage's geometry needs its files)
            g = params.load_geometry(os.path.join(d, "g", "block.toml"), "ESRF_ID11_TDXRD", "diffrz", "diffty")
            p = g["pars"]
            self.assertEqual((p["distance"], p["y_center"], p["z_center"], p["o11"], p["wedge"], p["chi"]),
                             (150000.0, 1027.0, 1095.0, -1, 0.0, 0.0))  # fmt: skip
            eps = np.finfo(np.float64).eps  # mrad to rad through degrees: two products, each rounded
            np.testing.assert_allclose([p["tilt_x"], p["tilt_y"], p["tilt_z"]], [1e-3, 2e-3, 3e-3], rtol=4 * eps, atol=0)
            self.assertEqual(p["wavelength"], params.HC / 70.0)  # the same quotient
            self.assertEqual(g["gonio"]["offsets"], {"diffry": 0.0213, "diffty": -12.3})  # degrees and micrometres
            self.assertEqual((g["y0"], g["detector"], g["shape"]), (12.3, "eiger", [2162, 2068]))
            self.assertEqual((g["mask"], g["phases"]), (os.path.join(d, "g", "mask.edf"), {"Fe": os.path.join(d, "g", "Fe.cif")}))
            self.assertIn("[detector.eiger.pose]", g["text"])
            lab = params.load_geometry(os.path.join(d, "g", "block.toml"))  # no instrument: the lab only
            self.assertEqual((lab["gonio"], lab["y0"], lab["pars"]), (None, None, p))
            with self.assertRaisesRegex(ValueError, "is for the instrument"):
                params.load_geometry(os.path.join(d, "g", "block.toml"), "ESRF_ID11_NSCOPE", "rot", "dty")
            with self.assertRaisesRegex(KeyError, "has no stage 'diffry'"):  # no gonio.instrument: offsets checked
                params.load_geometry(os.path.join(d, "g", "nogonio.toml"), "ESRF_ID11_NSCOPE", "rot", "dty")

    def test_geometry_file_option(self):
        """A file with [beam] or [detector] is the parfile of every stage that takes one, given once."""

        def stage_p(source: str, *, parfile: str | None = None) -> str:
            return source

        tables = {"beam": {"wavelength": {"value": 0.2, "unit": "angstrom"}}, "p": {}}
        self.assertEqual(params.stage_table(tables, "p", stage_p, "run.toml"), {"parfile": os.path.abspath("run.toml")})
        self.assertEqual(params.stage_table(tables, "p", stage_p), {})  # no path: tables alone
        self.assertEqual(params.stage_table({"p": {}}, "p", stage_p, "run.toml"), {})  # no geometry in it
        with self.assertRaises(KeyError):
            params.stage_table({**tables, "p": {"parfile": "x.json"}}, "p", stage_p, "run.toml")

    def test_write_tables(self):
        """Tables written one quantity a line, paths relative to the file, read back to the same tables."""
        with tempfile.TemporaryDirectory() as d:
            _files(d, {"g/block.toml": GEOMETRY})
            tables = params.load(os.path.join(d, "g", "block.toml"))["tables"]
            text = params.dumps_tables(params.relative(tables, os.path.join(d, "out")), "# a header")
            self.assertTrue(text.startswith("# a header\n"))
            self.assertIn('diffry = { value = 0.0213, unit = "deg" }', text)
            self.assertIn('mask = "../g/mask.edf"', text)
            _files(d, {"out/block.toml": text})
            self.assertEqual(params.load(os.path.join(d, "out", "block.toml"))["tables"], tables)


class TestResponse(unittest.TestCase):
    def test_response(self):
        """The beam's spreads and the detector's response in anri's units; None where absent; given() prefers the
        option and refuses a value nothing gives."""
        q = params.quantity
        tables = {"beam": {"bandwidth": q(3e-4, "1"), "profile": "box", "size": q([0.6, 0.4], "mm"),
                           "fwhm": q(2.0, "um")},
                  "optics": {"slits": {"convergence": q([0.08, 0.05], "mrad")}},
                  "detector": {"eiger": {"shape": [2162, 2068],
                                         "sensor": {"absorption": q(0.111, "mm"), "thickness": q(0.75, "mm")},
                                         "psf": {"core": q(0.29, "px"), "wing": q(1.28, "px"), "fraction": q(0.32, "1")}}}}  # fmt: skip
        r = params.response(tables)
        self.assertEqual((r["bandwidth"], r["profile"], r["fwhm"], r["shape"], r["psf"], r["psf_wing"]),
                         (3e-4, "box", 2.0, (2162, 2068), 0.29, (0.32, 1.28)))  # fmt: skip
        np.testing.assert_allclose(r["convergence"], (8e-5, 5e-5), rtol=4 * np.finfo(float).eps)
        np.testing.assert_allclose(r["size"], (600.0, 400.0), rtol=4 * np.finfo(float).eps)
        np.testing.assert_allclose(r["sensor"], (111.0, 750.0), rtol=4 * np.finfo(float).eps)
        self.assertEqual(r["optics"], "slits")
        none = params.response({})
        self.assertTrue(all(v is None for v in none.values()))
        self.assertEqual(params.given("bandwidth", 1e-3, r), 1e-3)
        self.assertEqual(params.given("bandwidth", None, r), 3e-4)
        with self.assertRaisesRegex(ValueError, "give bandwidth"):
            params.given("bandwidth", None, none)
        del tables["detector"]["eiger"]["psf"]["fraction"]
        with self.assertRaises(KeyError):  # a wing without its fraction
            params.response(tables)

    def test_tuple_options(self):
        """A tuple-or-None option takes one or more values, or none for None."""

        def stage(source: str, *, sensor: tuple | None = None, free: tuple = ("a", "b")) -> None:
            """A stage."""

        p = argparse.ArgumentParser()
        params.add_options(p, stage)
        g = vars(p.parse_args(["f", "--sensor", "111", "750", "--free", "a", "b", "c"]))
        self.assertEqual(params.resolve(stage, g)[0], {"source": "f", "sensor": (111.0, 750.0), "free": ("a", "b", "c")})
        g = vars(p.parse_args(["f", "--sensor", "none"]))
        self.assertIsNone(params.resolve(stage, g)[0]["sensor"])


class TestImaged11Files(unittest.TestCase):
    def test_import_export(self):
        """ImageD11's files to a parameter file and back: the same geometry, the wedge read back from the offsets."""
        from anri.io import imaged11

        pars = {"distance": 152736.2, "y_center": 1027.43, "z_center": 1095.31, "y_size": 75.0, "z_size": 75.0,
                "tilt_x": 0.00213, "tilt_y": -0.00451, "tilt_z": 0.00087, "o11": -1, "o12": 0, "o21": 0, "o22": -1,
                "wavelength": 0.17712, "wedge": -0.0213, "chi": 0.0}  # fmt: skip
        cell = {"cell__a": 2.8665, "cell__b": 2.8665, "cell__c": 2.8665, "cell_alpha": 90.0, "cell_beta": 90.0,
                "cell_gamma": 90.0, "cell_lattice_[P,A,B,C,I,F,R]": 229}  # fmt: skip
        with tempfile.TemporaryDirectory() as d:
            start = imaged11.write_pars(os.path.join(d, "start"), pars, {"Fe": cell})
            tables = imaged11.import_files(start, "um", "eiger", "ESRF_ID11_TDXRD", "diffrz", "diffty")
            self.assertEqual(tables["phases"], {"Fe": os.path.join(d, "start", "Fe.par")})
            self.assertEqual(tables["gonio"]["offsets"]["diffry"]["value"], 0.0213)  # minus the wedge, on diffry
            path = os.path.join(d, "exp.toml")
            with open(path, "w") as f:
                f.write(params.dumps_tables(params.relative(tables, d)))
            back = imaged11.read_pars_json(imaged11.export_file(path, os.path.join(d, "out"), "um"))
            self.assertEqual(back[1], "Fe")
            self.assertEqual({k: back[0][k] for k in pars if k != "wedge"}, {k: v for k, v in pars.items() if k != "wedge"})
            self.assertEqual(back[0]["wedge"], -0.0213)  # the offset written, negated
            self.assertEqual(back[2]["cell_lattice_[P,A,B,C,I,F,R]"], 229)
