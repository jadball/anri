import os
import tempfile
import unittest

import h5py
import jax
import numpy as np

import anri.io
from anri.io.imaged11 import (
    axis_wedge,
    beam_from_pars,
    entries_from_tensormap,
    geom_from_pars,
    gonio_from_pars,
    motor_grid,
    write_dataset,
    write_pars,
    write_peaks_table,
    write_scan,
    write_zero_distortion,
)
from anri.maths.utils import float64
from anri.simulate.stages import simulate_sparse
from tests.gonio import nscope, nscope_pars

jax.config.update("jax_enable_x64", True)

# Peaks per render call. render_row pads a call to at least 1024 peaks per device so that real scans compile few
# shapes; these tests render a few hundred peaks per row, so a small batch renders them without that padding.
BATCH = 256

QUARTZ_FLYXDM_H5 = os.path.join(
    os.path.dirname(__file__), "..", "..", "data", "phantoms", "quartz_flyxdm", "quartz_flyxdm_tmap.h5"
)


class TestWriteScan(unittest.TestCase):
    def test_imaged11_reads_back(self):
        from ImageD11.sparseframe import SparseScan

        det_shape = (20, 30)
        omega, dty = np.arange(5) + 0.5, np.full(5, 2.0)
        frame = np.array([0, 2, 2, 2])
        pixel = np.array([3, 0, 45, 599])
        counts = np.array([5, 2, 300, 2])
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sparse.h5")
            with h5py.File(path, "w") as hout:
                n = write_scan(hout, "1.1", frame, pixel, counts, omega, dty, det_shape)
                with self.assertRaises(ValueError):  # an expected value is not a recorded count
                    write_scan(hout, "2.1", frame, pixel, counts + 0.5, omega, dty, det_shape)
            self.assertEqual(n, 4)
            scan = SparseScan(path, "1.1")
            np.testing.assert_array_equal(scan.nnz, [1, 0, 3, 0, 0])
            np.testing.assert_array_equal(scan.row, [0, 0, 1, 19])
            np.testing.assert_array_equal(scan.col, [3, 0, 15, 29])
            np.testing.assert_array_equal(scan.intensity, [5, 2, 300, 2])
            self.assertEqual(scan.shape, (5, 20, 30))


class TestDataset(unittest.TestCase):
    def test_load(self):
        from ImageD11.sinograms.dataset import load

        omega, dty = motor_grid((0.0, 2.0), 0.5, (-1.0, 1.0), 0.5)
        self.assertEqual(omega.shape, (5, 4))
        with tempfile.TemporaryDirectory() as tmp:
            sparse = os.path.join(tmp, "s_sparse.h5")
            with h5py.File(sparse, "w") as hout:
                for i in range(5):
                    write_scan(
                        hout, f"{i + 1}.1", np.zeros(0, int), np.zeros(0, int), np.zeros(0), omega[i], dty[i], (4, 4)
                    )
            dsfile = write_dataset(sparse, tmp, "s", "d", y0=0.25)
            self.assertEqual(dsfile, os.path.join(tmp, "s", "s_d", "s_d_dataset.h5"))
            ds = load(dsfile)
            self.assertEqual(os.path.dirname(ds.pksfile), os.path.dirname(dsfile))
            self.assertEqual(ds.shape, (5, 4))
            np.testing.assert_allclose(ds.omega, omega)
            np.testing.assert_allclose(ds.dty, dty)
            np.testing.assert_allclose(ds.ybincens, dty[:, 0])
            with h5py.File(dsfile, "r") as f:
                self.assertEqual(f.attrs["y0"], 0.25)
            # the paths it records, moved elsewhere
            moved = anri.io.imaged11.read_dataset(dsfile, remap={tmp: "/elsewhere"})
            self.assertEqual(moved["sparsefile"], os.path.join("/elsewhere", "s_sparse.h5"))
            # one scan's frames read back
            px = anri.io.imaged11.read_sparse_frames(sparse, "2.1::[1:4]", range(2))
            self.assertEqual((px["shape"], len(px["row"])), ((4, 4), 0))


class TestGeometry(unittest.TestCase):
    def test_par_or_pars_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            geo = {"distance": 150e3, "wavelength": 0.28}
            parfile = anri.io.imaged11.write_pars(tmp, geo, {"Fe": {"cell__a": 2.87}, "Au": {"cell__a": 4.08}})
            self.assertEqual(anri.io.imaged11.read_geometry(parfile)["distance"], 150e3)  # two phases: no phase needed
            self.assertEqual(anri.io.imaged11.read_geometry(os.path.join(tmp, "geometry.par"))["wavelength"], 0.28)


class TestSpatial(unittest.TestCase):
    def test_edf_maps_move_the_pixels(self):
        """A DataSet's e2dx/e2dy maps (read_dataset -> read_spatial) move each pixel as ImageD11 moves its peaks."""
        from fabio.edfimage import EdfImage

        from anri.io.imaged11 import read_dataset, read_spatial, stream_sparse

        det_shape = (20, 30)
        dx = np.fromfunction(lambda s, f: 0.01 * f, det_shape, dtype=np.float32)  # along fast
        dy = np.fromfunction(lambda s, f: -0.02 * s, det_shape, dtype=np.float32)  # along slow
        omega, dty = motor_grid((0.0, 2.0), 0.5, (0.0, 0.0), 1.0)
        with tempfile.TemporaryDirectory() as tmp:
            paths = os.path.join(tmp, "e2dx.edf"), os.path.join(tmp, "e2dy.edf")
            for path, m in zip(paths, (dx, dy)):
                EdfImage(data=m).write(path)
            sparse = os.path.join(tmp, "s_sparse.h5")
            pixel = np.array([0, 31, 2 * 30 + 7, 19 * 30 + 29])
            with h5py.File(sparse, "w") as h:
                write_scan(h, "1.1", np.arange(4), pixel, np.full(4, 5), omega[0], dty[0], det_shape)
            ds = read_dataset(write_dataset(sparse, tmp, "s", "d", y0=0.0, e2dxfile=paths[0], e2dyfile=paths[1]))
            self.assertEqual((ds["e2dxfile"], ds["e2dyfile"], ds["detectorh5"]), (*paths, ""))
            spatial = read_spatial(ds)
            np.testing.assert_allclose(spatial[0], dx)
            np.testing.assert_allclose(spatial[1], dy)
            slow, fast, _, _, _ = next(stream_sparse(sparse, [-0.5, 0.5], "rot_center", "dty", 100, spatial=spatial))
            s0, f0 = pixel // 30, pixel % 30
            e32 = np.finfo(np.float32).eps  # one float32 sum: half an ulp of it
            np.testing.assert_allclose(slow, s0 + dy[s0, f0], rtol=e32)
            np.testing.assert_allclose(fast, f0 + dx[s0, f0], rtol=e32)
            self.assertIsNone(read_spatial({"e2dxfile": "", "e2dyfile": "", "detectorh5": "", "splinefile": ""}))
            with self.assertRaises(FileNotFoundError):  # splines are read now (tests/unit/io/test_imports.py)
                read_spatial({"splinefile": os.path.join(tmp, "missing.spline")})


class TestEntriesFromTensorMap(unittest.TestCase):
    def test_quartz(self):
        from ImageD11.sinograms.geometry import recon_to_sample
        from ImageD11.sinograms.tensor_map import TensorMap

        tmap = TensorMap.from_h5(QUARTZ_FLYXDM_H5)
        entries = entries_from_tensormap(tmap)
        self.assertEqual(len(entries["ubi"]), 6818)
        # map cell (y, x) is recon cell (x, ny - 1 - y)
        _, ny, nx = tmap.shape
        y, x = np.argwhere(tmap.labels[0] >= 0)[0]
        sx, sy = recon_to_sample(x, ny - 1 - y, (nx, ny), tmap.steps[1])
        k = np.flatnonzero(np.all(np.isclose(entries["pos"][:, :2], [sx, sy]), axis=1))
        self.assertEqual(k.size, 1)
        np.testing.assert_array_equal(entries["ubi"][k[0]], tmap.UBI[0, y, x])
        np.testing.assert_array_equal(entries["density"], 1.0)

    def test_square_voxels(self):
        from ImageD11.sinograms.tensor_map import TensorMap

        tmap = TensorMap.from_h5(QUARTZ_FLYXDM_H5)
        tmap.steps = (1.0, 0.787, 0.5)
        with self.assertRaises(ValueError):
            entries_from_tensormap(tmap)

    def test_density_map(self):
        from ImageD11.sinograms.tensor_map import TensorMap

        tmap = TensorMap.from_h5(QUARTZ_FLYXDM_H5)
        density = np.where(tmap.labels >= 0, 0.5, 0.0)
        density[0, 40:50, 40:50] = 0.0  # a pore
        tmap.add_map("density", density)
        entries = entries_from_tensormap(tmap)
        n_pore = int(np.sum(tmap.labels[0, 40:50, 40:50] >= 0))
        self.assertEqual(np.sum(entries["density"] == 0.0), n_pore)
        self.assertEqual(np.sum(entries["density"] == 0.5), len(entries["density"]) - n_pore)


class TestSimulateSparse(unittest.TestCase):
    def test_rows_without_peaks(self):
        import anri.crystal

        pars = {
            "y_center": 1049.9, "y_size": 75.0, "tilt_y": 0.0, "z_center": 1116.5, "z_size": 75.0, "tilt_z": 0.0,
            "tilt_x": 0.0, "distance": 150e3, "o11": -1, "o12": 0, "o21": 0, "o22": -1, "wavelength": 0.2883,
        }  # fmt: skip
        geom = geom_from_pars(*nscope_pars(pars), 0.0, 0.0, 0.0, 0.0, sig_beam=0.5, voxel_size=1.0)
        B = np.asarray(anri.crystal.lattice.lpars_to_B(np.array([2.8694, 2.8694, 2.8694, 90.0, 90.0, 90.0])))
        entries = {"ubi": np.linalg.inv(B)[None], "pos": np.zeros((1, 3)), "density": np.ones(1)}
        omega, dty = motor_grid((0.0, 10.0), 0.25, (100.0, 101.0), 1.0)  # the beam never reaches the voxel
        with tempfile.TemporaryDirectory() as tmp:
            stats = simulate_sparse(os.path.join(tmp, "sparse.h5"), entries, np.array([[1.0, 1.0, 0.0]]), np.ones(1),
                                    geom, omega, dty, (2162, 2068), batch=BATCH)  # fmt: skip
        np.testing.assert_array_equal(stats["n_peaks"], 0)
        np.testing.assert_array_equal(stats["n_pixels"], 0)
        np.testing.assert_array_equal(stats["captured_min"], 1.0)

    def test_small_grain(self):
        from ImageD11.sparseframe import SparseScan

        import anri.crystal
        import anri.geom

        pars = {
            "y_center": 1049.9, "y_size": 75.0, "tilt_y": -2e-3,
            "z_center": 1116.5, "z_size": 75.0, "tilt_z": 3e-3, "tilt_x": 1e-3,
            "distance": 150e3, "o11": -1, "o12": 0, "o21": 0, "o22": -1,
            "wavelength": 12.398419843320026 / 43.0, "wedge": 0.0, "chi": 0.0,
        }  # fmt: skip
        geom = geom_from_pars(*nscope_pars(pars), 0.0, pars["wavelength"] * 1e-3, 1e-3, 1e-3, sig_beam=0.5, voxel_size=1.0)
        U = np.asarray(
            anri.maths.rotation.rot_z(25.0) @ anri.maths.rotation.rot_x(35.0) @ anri.maths.rotation.rot_y(10.0)
        )
        B = np.asarray(anri.crystal.lattice.lpars_to_B(np.array([2.8694, 2.8694, 2.8694, 90.0, 90.0, 90.0])))
        i, j = np.mgrid[0:4, 0:4]
        pos = np.stack([i.ravel() - 1.5, j.ravel() - 1.5, np.zeros(16)], 1)
        entries = {"ubi": np.repeat(np.linalg.inv(U @ B)[None], 16, 0), "pos": pos, "density": np.full(16, 50.0)}
        hkls = np.array([[1.0, 1.0, 0.0], [-1.0, -1.0, 0.0], [2.0, 0.0, 0.0]])
        omega, dty = motor_grid((0.0, 180.0), 0.25, (-3.0, 3.0), 1.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sparse.h5")
            stats = simulate_sparse(
                path, entries, hkls, np.ones(3), geom, omega, dty, (2162, 2068), window=(5, 17, 17), batch=BATCH
            )
            self.assertGreater(stats["n_pixels"].sum(), 0)
            with h5py.File(path, "r") as f:
                self.assertEqual(sorted(f, key=float), [f"{k}.1" for k in range(1, 8)])
            for k, n in enumerate(stats["n_pixels"]):
                scan = SparseScan(path, f"{k + 1}.1")
                self.assertEqual(scan.nnz.sum(), n)
                self.assertTrue(np.all(scan.intensity > 1))

    def test_imaged11_peaks(self):
        """The whole pipeline: simulate, write pars, zero distortion, DataSet and peaks table; ImageD11 makes the 2D peaks."""
        from ImageD11.sinograms.dataset import load

        import anri.crystal
        import anri.geom

        pars = {
            "y_center": 1049.9, "y_size": 75.0, "tilt_y": 0.0,
            "z_center": 1116.5, "z_size": 75.0, "tilt_z": 0.0, "tilt_x": 0.0,
            "distance": 150e3, "o11": -1, "o12": 0, "o21": 0, "o22": -1,
            "wavelength": 12.398419843320026 / 43.0, "wedge": 0.0, "chi": 0.0,
        }  # fmt: skip
        a = 2.8694
        cell = {"cell__a": a, "cell__b": a, "cell__c": a, "cell_alpha": 90.0, "cell_beta": 90.0, "cell_gamma": 90.0}
        cell["cell_lattice_[P,A,B,C,I,F,R]"] = 229
        geom = geom_from_pars(*nscope_pars(pars), 0.0, pars["wavelength"] * 1e-3, 1e-3, 1e-3, sig_beam=0.5, voxel_size=1.0)
        B = np.asarray(anri.crystal.lattice.lpars_to_B(np.array([a, a, a, 90.0, 90.0, 90.0])))
        U = np.asarray(anri.maths.rotation.rot_z(25.0) @ anri.maths.rotation.rot_x(35.0))
        entries = {"ubi": np.linalg.inv(U @ B)[None], "pos": np.zeros((1, 3)), "density": np.full(1, 100.0)}
        hkls = np.array([[1.0, 1.0, 0.0], [-1.0, 1.0, 0.0], [0.0, 1.0, 1.0]])
        omega, dty = motor_grid((0.0, 180.0), 0.25, (-1.0, 1.0), 1.0)
        with tempfile.TemporaryDirectory() as tmp:
            sparse = os.path.join(tmp, "sparse.h5")
            simulate_sparse(
                sparse, entries, hkls, np.ones(3), geom, omega, dty, (2162, 2068), window=(5, 17, 17), batch=BATCH
            )
            parfile = write_pars(os.path.join(tmp, "pars"), pars, {"Fe": cell})
            e2dx, e2dy = write_zero_distortion(os.path.join(tmp, "pars"), (2162, 2068))
            dsfile = write_dataset(sparse, tmp, "fe", "sim", y0=0.0, parfile=parfile, e2dxfile=e2dx, e2dyfile=e2dy)
            pksfile = write_peaks_table(dsfile, nproc=1)
            ds = load(dsfile)
            self.assertEqual(pksfile, ds.pksfile)
            self.assertIn("Fe", ds.get_phases_from_disk().unitcells)
            cf = ds.get_cf_2d()
            self.assertGreater(cf.nrows, 0)
            np.testing.assert_allclose(cf.sc, cf.s_raw)
            np.testing.assert_allclose(cf.fc, cf.f_raw)
            ds.update_colfile_pars(cf, phase_name="Fe")  # needs t_x, t_y, t_z and omegasign, which write_pars adds
            tth_110 = 2 * np.degrees(np.arcsin(pars["wavelength"] * np.sqrt(2) / (2 * a)))
            self.assertLess(np.median(np.abs(cf.tth - tth_110)), 0.05)


class TestGeomFromPars(unittest.TestCase):
    def test_beam_direction(self):
        np.testing.assert_allclose(beam_from_pars({"wavelength": 0.3})["k_in_lab"], [1.0, 0.0, 0.0])
        k = beam_from_pars({"wavelength": 0.3}, k_in_lab=[2.0, 0.0, 0.1])["k_in_lab"]
        np.testing.assert_allclose(k, np.array([2.0, 0.0, 0.1]) / np.hypot(2.0, 0.1))
        pars = {
            "y_center": 1024.0, "y_size": 75.0, "tilt_y": 0.0, "z_center": 1024.0, "z_size": 75.0, "tilt_z": 0.0,
            "tilt_x": 0.0, "distance": 150e3, "o11": 1, "o12": 0, "o21": 0, "o22": 1, "wavelength": 0.3,
        }  # fmt: skip
        geom = geom_from_pars(*nscope_pars(pars), 0.0, 0.0, 0.0, 0.0, sig_beam=0.5, voxel_size=1.0, k_in_lab=[2.0, 0.0, 0.1])
        np.testing.assert_allclose(geom["k_in_lab"], k)

    def test_beam_widths(self):
        pars = {
            "y_center": 1024.0, "y_size": 75.0, "tilt_y": 0.0, "z_center": 1024.0, "z_size": 75.0, "tilt_z": 0.0,
            "tilt_x": 0.0, "distance": 150e3, "o11": 1, "o12": 0, "o21": 0, "o22": 1, "wavelength": 0.3,
        }  # fmt: skip
        with self.assertRaises(ValueError):
            geom_from_pars(*nscope_pars(pars), 0.0, 0.0, 0.0, 0.0, sig_beam=0.0, voxel_size=1.0)
        with self.assertRaises(ValueError):  # cubes need a vertical profile
            geom_from_pars(*nscope_pars(pars), 0.0, 0.0, 0.0, 0.0, sig_beam=0.5, voxel_size=1.0, voxel_3d=True)
        geom = geom_from_pars(*nscope_pars(pars), 0.0, 0.0, 0.0, 0.0, 0.5, 1.0, width_beam=100.0, sig_beam_v=0.2, voxel_3d=True)
        self.assertEqual(
            (geom["width_beam"], geom["sig_beam_v"], geom["width_beam_v"], geom["voxel_3d"]), (100.0, 0.2, 0.0, True)
        )

    def test_gonio_from_pars(self):
        """wedge on NSCOPE's tilt_y (anri's sign), read back by axis_wedge; chi on the detector; omegasign refused."""
        pars = {"distance": 150e3, "y_size": 75.0, "z_size": 75.0, "y_center": 1.0, "z_center": 1.0, "tilt_x": 0.0,
                "tilt_y": 0.0, "tilt_z": 0.0, "o11": 1, "o12": 0, "o21": 0, "o22": -1, "wavelength": 0.2,
                "wedge": 2.5, "chi": 0.0}  # fmt: skip
        gonio, out = gonio_from_pars(pars, nscope(), "rot", "dty")
        self.assertEqual(gonio["offsets"]["tilt_y"], -2.5)
        self.assertEqual((out["wedge"], out["chi"], out["tilt_x"]), (0.0, 0.0, 0.0))
        with float64():
            axis = anri.geom.instrument.gonio_frame(gonio, 0.0)["R_L"][:, 2]
        self.assertEqual(axis_wedge(axis), 2.5)  # measured: exact in float64
        _, out = gonio_from_pars({**pars, "chi": 1.0}, nscope(), "rot", "dty")
        self.assertNotEqual(out["tilt_x"], 0.0)  # chi turns the detector about the beam
        with self.assertRaises(ValueError):
            gonio_from_pars({**pars, "omegasign": -1.0}, nscope(), "rot", "dty")
        with self.assertRaises(ValueError):  # wedge must have gone to the goniometer
            geom_from_pars(pars, gonio, 0.0, 0.0, 0.0, 0.0, sig_beam=0.5, voxel_size=1.0)


class TestPrefetch(unittest.TestCase):
    def test_order_errors_and_early_stop(self):
        from anri.io.imaged11 import prefetch

        self.assertEqual(list(prefetch(range(100), depth=3)), list(range(100)))

        def broken():
            yield 1
            raise RuntimeError("disk on fire")

        it = prefetch(broken())
        self.assertEqual(next(it), 1)
        with self.assertRaisesRegex(RuntimeError, "disk on fire"):
            next(it)
        for x in prefetch(iter(range(10**9))):  # stopping early must not hang
            if x == 5:
                break


class TestDtyUnits(unittest.TestCase):
    """dty is in micrometres in anri, in its motor's unit in ImageD11's files: mm for TDXRD's diffty."""

    def _dataset(self, path: str, motor: str) -> None:
        with h5py.File(path, "w") as h:
            h.attrs.update({"dtymotor": motor, "omegamotor": "diffrz", "y0": 0.5})
            h["ybincens"], h["ybinedges"], h["obinedges"] = [0.0, 1.0], [-0.5, 0.5, 1.5], [0.0, 1.0]
            h["dty"] = [[0.0, 0.0], [1.0, 1.0]]

    def test_read(self):
        from anri.io.imaged11 import read_dataset

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "ds.h5")
            self._dataset(path, "diffty")
            ds = read_dataset(path)
            self.assertEqual(ds["y0"], 500.0)
            np.testing.assert_array_equal(ds["ybinedges"], [-500.0, 500.0, 1500.0])
            np.testing.assert_array_equal(ds["dty"], [[0.0, 0.0], [1000.0, 1000.0]])
            self.assertEqual(ds["dty_scale"], 1000.0)
            self._dataset(path, "dty")  # NSCOPE: micrometres already
            self.assertEqual(read_dataset(path)["y0"], 0.5)
            self._dataset(path, "foo")  # no instrument has it: the unit must be given
            with self.assertRaises(ValueError):
                read_dataset(path)
            self.assertEqual(read_dataset(path, dty_unit="mm")["y0"], 500.0)

    def test_write_and_stream(self):
        """write_scan writes diffty in mm; stream_sparse reads it back in micrometres."""
        from anri.io.imaged11 import stream_sparse

        omega, dty = np.arange(3) + 0.5, np.array([-300.0, 200.0, 700.0])  # micrometres
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "s.h5")
            with h5py.File(path, "w") as h:
                write_scan(
                    h, "1.1", np.arange(3), np.arange(3), np.full(3, 5), omega, dty, (20, 30), "diffrz", "diffty"
                )
            with h5py.File(path, "r") as h:
                np.testing.assert_allclose(h["1.1/measurement/diffty"][()], dty / 1000.0)
            edges = np.array([-500.0, 0.0, 500.0])
            row = next(iter(stream_sparse(path, edges, "diffrz", "diffty", 100)))[3]
            np.testing.assert_array_equal(row, [0, 1, -1])


class TestStreamMonitor(unittest.TestCase):
    def test_normalised_frame_by_frame(self):
        from anri.io.imaged11 import stream_sparse

        det_shape = (20, 30)
        omega, dty = np.arange(4) + 0.5, np.full(4, 0.0)
        frame, pixel, value = np.array([0, 1, 2, 3]), np.array([5, 6, 7, 8]), np.array([10.0, 10.0, 10.0, 10.0])
        mon = np.array([1.0, 2.0, 4.0, 0.0])  # the last frame has no beam
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "s.h5")
            with h5py.File(path, "w") as h:
                write_scan(h, "1.1", frame, pixel, value, omega, dty, det_shape)
                h["1.1/measurement/fpico6"] = mon
            edges = np.array([-0.5, 0.5])
            plain = next(iter(stream_sparse(path, edges, "rot_center", "dty", 100)))
            np.testing.assert_allclose(plain[4], 10.0)
            _, _, _, row, val = next(
                iter(stream_sparse(path, edges, "rot_center", "dty", 100, monitor="fpico6", monitor_ref=2.0))
            )
            np.testing.assert_allclose(val[:3], [20.0, 10.0, 5.0])  # x monitor_ref / monitor
            np.testing.assert_array_equal(row, [0, 0, 0, -1])  # no beam: dropped
            _, _, _, _, val = next(iter(stream_sparse(path, edges, "rot_center", "dty", 100, monitor="fpico6")))
            np.testing.assert_allclose(val[:3], 10.0 * mon.mean() / mon[:3])  # default reference: the mean
            # given values in place of the readings (e.g. each frame's scan mean): every frame kept, none read
            given = {"1.1": np.array([0.5, 0.5, 2.0, 2.0])}
            _, _, _, row, val = next(iter(stream_sparse(path, edges, "rot_center", "dty", 100, monitor="fpico6",
                                                        monitor_ref=1.0, monitor_values=given)))  # fmt: skip
            np.testing.assert_allclose(val, 10.0 / given["1.1"])
            np.testing.assert_array_equal(row, [0, 0, 0, 0])

    def test_positions_from_the_dataset(self):
        """A fly scan in one sparse group, which the DataSet slices into rotations ("1.1::[0:3]"): omega and dty come
        from the DataSet (here dty constant per rotation, as ImageD11 can make it), not from the group's drifting
        readings; frames the DataSet does not cover are dropped."""
        from anri.io.imaged11 import stream_sparse

        omega, dty = np.arange(7) + 0.5, np.array([-0.2, 0.1, 0.3, 0.6, 0.7, 0.9, 0.95])  # drifting readings
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "s.h5")
            with h5py.File(path, "w") as h:
                write_scan(h, "1.1", np.arange(7), np.arange(7), np.full(7, 5), omega, dty, (20, 30))
            edges = np.array([-1.0, 0.0, 1.0])
            row = next(iter(stream_sparse(path, edges, "rot_center", "dty", 100)))[3]
            np.testing.assert_array_equal(row, [0, 1, 1, 1, 1, 1, 1])  # the readings
            scans = ["1.1::[0:3]", "1.1::[3:6]"]  # frame 6 is not in the DataSet
            ds_dty, ds_omega = np.array([[-0.5] * 3, [0.5] * 3]), omega[:6].reshape(2, 3) + 100.0
            _, _, om, row, _ = next(iter(stream_sparse(path, edges, "rot_center", "dty", 100, dataset_dty=ds_dty,
                                                       scans=scans, dataset_omega=ds_omega)))  # fmt: skip
            np.testing.assert_array_equal(row, [0, 0, 0, 1, 1, 1, -1])
            np.testing.assert_allclose(om[:6], ds_omega.ravel())

    def test_monitor_from_the_master_file(self):
        """A counter the sparse file lacks is read from the master file's scan of the same name, cut to the frames."""
        from anri.io.imaged11 import read_monitor, stream_sparse

        det_shape = (20, 30)
        omega, dty = np.arange(3) + 0.5, np.full(3, 0.0)
        with tempfile.TemporaryDirectory() as tmp:
            path, master = os.path.join(tmp, "s.h5"), os.path.join(tmp, "master.h5")
            with h5py.File(path, "w") as h:
                write_scan(h, "1.1", np.arange(3), np.array([1, 2, 3]), np.full(3, 8), omega, dty, det_shape)
            with h5py.File(master, "w") as h:
                h["1.1/measurement/fpico6"] = np.array([1.0, 2.0, 4.0, 99.0])  # one frame more than the sparse scan
            mon = read_monitor(path, ["1.1"], "fpico6", master)
            np.testing.assert_allclose(mon["1.1"], [1.0, 2.0, 4.0])
            val = next(stream_sparse(path, np.array([-0.5, 0.5]), "rot_center", "dty", 100, monitor="fpico6",
                                     monitor_ref=4.0, masterfile=master))[4]  # fmt: skip
            np.testing.assert_allclose(val, [32.0, 16.0, 8.0])
            with self.assertRaises(KeyError):
                read_monitor(path, ["1.1"], "fpico6")  # no master file to fall back on


class TestReadPeaks(unittest.TestCase):
    def test_merges_label_per_row(self):
        """2D peaks of one 4D label merge per dty row, intensity-weighted; distortion moves each 2D peak first."""
        from anri.io.imaged11 import read_peaks

        omega = np.array([[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]])  # [rows, frames]
        dty = np.array([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]])
        # (pixels, intensity, intensity x row, intensity x column, frame): label 0 in frames 0, 1 of row 0 and
        # frame 4 (row 1, frame 1); label 1 alone in frame 2
        props = np.array([[2, 1.0, 10.0, 20.0, 0], [3, 3.0, 36.0, 66.0, 1], [1, 2.0, 8.0, 8.0, 4],
                          [4, 5.0, 5.0, 5.0, 2]]).T  # fmt: skip
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "pks.h5")
            with h5py.File(path, "w") as h:
                h["pks2d/glabel"] = np.array([0, 0, 0, 1])
                h["pks2d/pk_props"] = props.astype(np.int64)
            spatial = (np.full((30, 30), 0.5, np.float32), np.full((30, 30), -0.25, np.float32))  # (dx, dy)
            pk = read_peaks(path, omega, dty, spatial)
        self.assertEqual(len(pk["sc"]), 3)
        i = np.lexsort((pk["row"], pk["intensity"]))  # label 1 row 0 (I 5), label 0 row 0 (I 4), label 0 row 1 (I 2)
        np.testing.assert_allclose(pk["intensity"][i], [2.0, 4.0, 5.0])
        np.testing.assert_array_equal(pk["row"][i], [1, 0, 0])
        np.testing.assert_allclose(pk["sc"][i], [4.0 - 0.25, (10.0 + 36.0) / 4 - 0.25, 1.0 - 0.25])
        np.testing.assert_allclose(pk["fc"][i], [4.0 + 0.5, (20.0 + 66.0) / 4 + 0.5, 1.0 + 0.5])
        np.testing.assert_allclose(pk["omega"][i], [1.0, (0.0 + 3.0) / 4, 2.0])
        np.testing.assert_allclose(pk["dty"][i], [1.0, -1.0, -1.0])
        np.testing.assert_array_equal(pk["n2d"][i], [1, 2, 1])


class TestRawWindows(unittest.TestCase):
    def test_values_and_flags(self):
        """read_raw_windows: each window's frames as stored, as floats (an integrating detector's dark-subtracted
        ADU keep their sign and fraction); NaN outside the detector or the scan, at an integer type's largest value,
        and where a float is not finite; a scan's frame offset (``1.1::[2:]``) counted from."""
        from anri.io.imaged11 import read_raw_windows

        rng = np.random.default_rng(0)
        ints = rng.integers(0, 1000, (6, 8, 9)).astype(np.uint16)
        ints[3, 4, 5] = np.iinfo(np.uint16).max
        floats = rng.normal(0.0, 5.0, (6, 8, 9))
        floats[2, 1, 1] = np.nan
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "master.h5")
            with h5py.File(path, "w") as h:
                h["1.1/measurement/eiger"] = ints
                h["1.1/measurement/frelon"] = floats
            first, rows, cols = np.array([1, 4]), np.array([3, -1]), np.array([4, 7])
            got = read_raw_windows(path, "1.1::[1:]", first, rows, cols, (3, 3, 3), "eiger")
            self.assertEqual(got.dtype, np.float64)
            np.testing.assert_array_equal(got[0, 0], ints[2, 3:6, 4:7])  # frame 1 of the scan is the file's 2
            self.assertTrue(np.isnan(got[0, 1, 1, 1]))  # the largest uint16: a dead pixel
            self.assertTrue(np.all(np.isnan(got[1, 1:])))  # frames 5, 6 of the scan: beyond the file
            self.assertTrue(np.all(np.isnan(got[1, 0, 0])) and np.all(np.isnan(got[1, 0, :, 2])))  # off the detector
            np.testing.assert_array_equal(got[1, 0, 1:, :2], ints[5, 0:2, 7:9])
            fl = read_raw_windows(path, "1.1", np.array([1]), np.array([0]), np.array([0]), (2, 2, 2), "frelon")
            np.testing.assert_array_equal(fl[0, 0], floats[1, :2, :2])  # negative and fractional values kept
            self.assertTrue(np.isnan(fl[0, 1, 1, 1]))

    def test_order(self):
        """Windows numbered in omega order read the scan's frames through ``order`` (an interlaced scan)."""
        from anri.io.imaged11 import read_raw_windows

        stack = np.arange(6)[:, None, None] * np.ones((1, 4, 4))  # each frame holds its index
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "master.h5")
            with h5py.File(path, "w") as h:
                h["1.1/measurement/frelon"] = stack
            order = np.array([0, 5, 1, 4, 2, 3])  # forward frames 0, 1, 2 and the pass back, 3, 4, 5
            got = read_raw_windows(path, "1.1", np.array([1, 4]), np.array([0, 0]), np.array([0, 0]), (3, 2, 2),
                                   "frelon", order=order)  # fmt: skip
            np.testing.assert_array_equal(got[0, :, 0, 0], [5, 1, 4])
            np.testing.assert_array_equal(got[1, :2, 0, 0], [2, 3])
            self.assertTrue(np.all(np.isnan(got[1, 2])))  # past the scan


class TestOmegaRanges(unittest.TestCase):
    def _ds(self, tmp, channels=True, shift=0.0):
        path = os.path.join(tmp, "master.h5")
        start = np.array([0.0, 0.4, 0.8, 1.0125, 0.6125, 0.2125])  # forward, then back over the gaps
        delta = np.array([0.2, 0.2, 0.2, -0.2, -0.2, -0.2])
        with h5py.File(path, "w") as h:
            if channels:
                h["1.1/measurement/diffrz_trig"] = start
                h["1.1/measurement/diffrz_delta"] = delta
            h["1.1/measurement/diffrz"] = start + delta / 2
        omega = (start + delta / 2 + shift)[None]
        return {"masterfile": path, "scans": ["1.1::[1:]"], "omegamotor": "diffrz", "omega": omega[:, 1:]}, start, delta

    def test_ranges(self):
        """Each frame's start and stop from the master file's trig and delta, a scan's slice counted from; None
        without the channels; refused where the ranges' middles are not the DataSet's frames."""
        from anri.io.imaged11 import read_omega_ranges

        with tempfile.TemporaryDirectory() as tmp:
            ds, start, delta = self._ds(tmp)
            got = read_omega_ranges(ds)
            np.testing.assert_array_equal(got[0, :, 0], start[1:])
            np.testing.assert_array_equal(got[0, :, 1], start[1:] + delta[1:])
            self.assertIsNone(read_omega_ranges(self._ds(tmp, channels=False)[0]))
            with self.assertRaises(ValueError):
                read_omega_ranges(self._ds(tmp, shift=0.01)[0])  # 5% of a frame off

    def test_delay_needs_exposure(self):
        """A shutter's delay needs the detector's exposure time (the frame's speed): refused without it; the record's
        middles, not the moved ones, are checked against the DataSet."""
        from anri.io.imaged11 import read_omega_ranges

        with tempfile.TemporaryDirectory() as tmp:
            ds, start, delta = self._ds(tmp)
            with self.assertRaises(ValueError):
                read_omega_ranges({**ds, "detector": "frelon3"}, delay=0.01)
            with h5py.File(ds["masterfile"], "a") as h:
                h["1.1/instrument/frelon3/acq_parameters/acq_expo_time"] = 0.08
            got = read_omega_ranges({**ds, "detector": "frelon3"}, delay=0.04)  # half a frame: beyond tol if checked
            self.assertTrue(np.all(np.sign(got[0, :, 0] - start[1:]) == np.sign(delta[1:])))
