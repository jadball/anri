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
        self.assertEqual(kwargs["phases"], {"A": "a.cif"})


if __name__ == "__main__":
    unittest.main()
