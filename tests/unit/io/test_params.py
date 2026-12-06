from __future__ import annotations

import argparse
import os
import tempfile
import unittest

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
                       "exp/block.toml": 'base = ["../tiers/eiger.toml"]\n[fit]\nn = 4\n'})  # fmt: skip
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
