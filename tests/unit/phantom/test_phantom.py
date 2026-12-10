import unittest

import numpy as np

import anri.calib.fit
import anri.crystal
import anri.io
import anri.maths.rotation
import anri.phantom


def cubic_ops():
    return anri.crystal.orientation.laue_rotations(
        anri.crystal.structure.symmetry_matrices(225), anri.crystal.structure.B_matrix([3.6] * 3 + [90.0] * 3)
    )


class TestPolycrystal(unittest.TestCase):
    def setUp(self):
        self.ph = anri.phantom.polycrystal(41, 0.5, 10.0, 6, cell_size=1.5, cell_spread_deg=0.3, twin_grains=1, seed=3)

    def test_maps(self):
        ph = self.ph
        inside = ph["inside"]
        self.assertEqual(inside.shape, (41, 41))
        self.assertEqual(ph["pos"].shape, (41 * 41, 3))
        np.testing.assert_array_equal(inside.ravel(), np.linalg.norm(ph["pos"][:, :2], axis=1) <= 10.0)
        self.assertTrue(np.all(ph["grain"][~inside] == -1) and np.all(ph["grain"][inside] >= 0))
        self.assertTrue(np.isnan(ph["U"][~inside]).all())
        np.testing.assert_allclose(np.linalg.det(ph["U"][inside]), 1.0, atol=16 * np.finfo(float).eps)
        self.assertGreater(ph["twin"].sum(), 0)

    def test_deterministic(self):
        again = anri.phantom.polycrystal(41, 0.5, 10.0, 6, cell_size=1.5, cell_spread_deg=0.3, twin_grains=1, seed=3)
        np.testing.assert_array_equal(again["grain"], self.ph["grain"])
        np.testing.assert_array_equal(again["U"], self.ph["U"])

    def test_cells_and_twins(self):
        ph, ops = self.ph, cubic_ops()
        U, grain, twin, cell = (ph[k].reshape(-1, *ph[k].shape[2:]) for k in ("U", "grain", "twin", "cell"))
        g = grain[twin][0]
        # a twin voxel is its cell's orientation turned 60 deg about the grain's <111> (phantom.polycrystal), so beside
        # a parent voxel of the same cell its disorientation is the Sigma3's 60 deg exactly: to the rounding of an
        # arccos at cos = 1/2 (eps / sin 60 deg, radians) of a trace of products of entries <= 1
        pairs = []
        for c in np.unique(cell[twin & (grain == g)]):
            t, p = (np.flatnonzero((cell == c) & (grain == g) & w) for w in (twin, ~twin))
            if len(t) and len(p):
                pairs.append((p[0], t[0]))
        p_idx, t_idx = np.array(pairs).T
        self.assertGreater(len(pairs), 1)
        mis = anri.crystal.orientation.disorientation(U[p_idx], U[t_idx], ops)
        np.testing.assert_allclose(mis, 60.0, rtol=0, atol=np.degrees(16 * np.finfo(float).eps / np.sin(np.pi / 3)))
        # two voxels of one cell share an orientation; different cells of one grain are a little apart
        same = [np.flatnonzero((cell == c) & (grain == g) & ~twin)[:2] for c in np.unique(cell[(grain == g) & ~twin])]
        pairs = np.array([p for p in same if len(p) == 2])
        np.testing.assert_array_equal(U[pairs[:, 0]], U[pairs[:, 1]])  # one cell, one orientation: the same numbers
        cells = np.array([p[0] for p in same])
        spread = anri.crystal.orientation.disorientation(U[cells[:-1]], U[cells[1:]], ops)
        self.assertTrue(0.05 < np.median(spread) < 2.0)


class TestDeformation(unittest.TestCase):
    """Cells accumulating like a random walk, intrinsic spread and bent grains."""

    def test_brownian_field(self):
        """The mean square increment is rms_deg^2 at the scale, and at 4x the distance it is what the field's spectrum
        (power k^-3 in 2D, on its own grid) gives: about 4.3x, a random walk's 4x on a discrete grid. Means over
        seeds, each within 5 of its standard errors (from the seeds' own spread)."""
        xy = np.stack(np.meshgrid(np.arange(64.0), [0.0, 16.0, 32.0, 48.0]), -1).reshape(-1, 2)
        msd = []
        for seed in range(32):
            f = anri.phantom.brownian_field(xy, 1.0, 2.0, 0.1, np.random.default_rng(seed)).reshape(4, 64, 3)
            msd.append([np.mean((f[:, k:] - f[:, :-k]) ** 2) for k in (2, 8)])
        msd = np.array(msd)
        m = int(2 * np.ceil(np.ptp(xy, 0).max() + 2))  # the field's grid (step 1)
        fx, fy = np.meshgrid(np.fft.fftfreq(m), np.fft.fftfreq(m), indexing="ij")
        k = np.hypot(fx, fy)
        power = np.where(k > 0, k, np.inf) ** -3.0
        structure = [np.sum(power * (1 - np.cos(2 * np.pi * fx * lag))) for lag in (2, 8)]
        want = 0.1**2 * np.array([1.0, structure[1] / structure[0]])
        se = msd.std(0, ddof=1) / np.sqrt(len(msd))
        np.testing.assert_array_less(np.abs(msd.mean(0) - want), 5 * se)

    def test_defaults_unchanged(self):
        a = anri.phantom.polycrystal(41, 0.5, 10.0, 6, seed=3)
        b = anri.phantom.polycrystal(41, 0.5, 10.0, 6, cell_walk_deg=0.0, cell_sig_deg=0.0, bend_grains=0, seed=3)
        np.testing.assert_array_equal(a["U"], b["U"])
        self.assertNotIn("sig_rot", a)

    def test_walk_keeps_cells(self):
        ph = anri.phantom.polycrystal(41, 0.5, 10.0, 2, cell_spread_deg=0.0, twin_grains=0, cell_walk_deg=0.2,
                                      cell_sig_deg=0.05, seed=1)  # fmt: skip
        U, cell, ins, grain = ph["U"].reshape(-1, 3, 3), ph["cell"].ravel(), ph["inside"].ravel(), ph["grain"].ravel()
        for c in np.unique(cell[ins])[:20]:  # constant inside each cell (cells cross grain boundaries: one grain)
            m = (cell == c) & ins & (grain == grain[(cell == c) & ins][0])
            np.testing.assert_array_equal(U[m], np.broadcast_to(U[m][0], U[m].shape))
        np.testing.assert_allclose(ph["sig_rot"][ph["inside"]], np.radians(0.05))

    def test_bend(self):
        ph = anri.phantom.polycrystal(81, 0.25, 10.0, 1, cell_spread_deg=0.0, twin_grains=0, bend_grains=1,
                                      bend_deg=2.0, seed=4)  # fmt: skip
        U = ph["U"][ph["inside"]]
        angle = np.degrees(
            np.arccos(np.clip((np.trace(U @ np.swapaxes(U[:1], 1, 2), axis1=1, axis2=2) - 1) / 2, -1, 1))
        )
        self.assertGreater(angle.max(), 1.0)  # turns by up to ~2 deg per radius over the disk
        self.assertLess(angle.max(), 5.0)

    def test_tensormap(self):
        ph = anri.phantom.polycrystal(41, 0.5, 10.0, 6, cell_spread_deg=0.1, twin_grains=0, cell_walk_deg=0.1,
                                      cell_sig_deg=0.05, seed=3)  # fmt: skip
        tm = anri.phantom.tensormap(ph, [3.6] * 3 + [90.0] * 3, 225, "fcc", 0.5)
        self.assertEqual(tm.shape, (1, 41, 41))
        mis = tm.misorientation[0][tm.phase_ids[0] == 0]
        self.assertTrue(np.all(np.isfinite(mis)) and 0.0 < np.median(mis) < 2.0)
        e = anri.io.imaged11.entries_from_tensormap(tm)
        np.testing.assert_allclose(e["sig_rot"], np.radians(0.05))


class TestTessellation(unittest.TestCase):
    """Laguerre cells and seeds."""

    def test_laguerre_is_the_smallest_power(self):
        rng = np.random.default_rng(0)
        for d in (2, 3):
            pos, s, w = rng.uniform(-1, 1, (500, d)), rng.uniform(-1, 1, (30, d)), rng.uniform(0, 0.2, 30)
            label, power = anri.phantom.laguerre(pos, s, w, chunk=128)
            brute = np.sum((pos[:, None] - s[None]) ** 2, 2) - w[None]
            np.testing.assert_array_equal(label, np.argmin(brute, 1))
            np.testing.assert_allclose(power, brute.min(1), atol=8 * np.finfo(float).eps * 4)  # terms up to ~4
            label0, _ = anri.phantom.laguerre(pos, s)  # no weights: the nearest seed
            np.testing.assert_array_equal(label0, np.argmin(np.linalg.norm(pos[:, None] - s[None], axis=2), 1))

    def test_seeds_uniform(self):
        half = np.array([2.0, 3.0])
        a = anri.phantom.seeds(50, half, np.random.default_rng(1))
        np.testing.assert_array_equal(a, np.random.default_rng(1).uniform(-half, half, (50, 2)))

    def test_seeds_hard_core(self):
        half = np.array([10.0, 10.0, 4.0])
        n, hc = 300, 0.5
        r0 = (np.prod(2 * half) / (n * 4 * np.pi / 3)) ** (1 / 3)  # equal radii: the box's volume over n
        s = anri.phantom.seeds(n, half, np.random.default_rng(2), hard_core=hc)
        self.assertEqual(s.shape, (n, 3))
        self.assertTrue(np.all(np.abs(s) <= half))
        dist = np.linalg.norm(s[:, None] - s[None], axis=2) + np.diag(np.full(n, np.inf))
        self.assertGreaterEqual(dist.min(), 2 * hc * r0)
        radii = np.sort(np.exp(0.3 * np.random.default_rng(3).normal(size=n)))[::-1]
        s = anri.phantom.seeds(n, half, np.random.default_rng(2), radii=radii, hard_core=hc)
        r = radii * (np.prod(2 * half) / (4 * np.pi / 3 * np.sum(radii**3))) ** (1 / 3)
        dist = np.linalg.norm(s[:, None] - s[None], axis=2) + np.diag(np.full(n, np.inf))
        self.assertTrue(np.all(dist >= hc * (r[:, None] + r[None])))
        with self.assertRaises(ValueError):
            anri.phantom.seeds(n, half, np.random.default_rng(2), hard_core=0.95)


def deformed_3d():
    return anri.phantom.polycrystal(21, 1.0, 10.0, 20, nz=6, cell_size=3.0, cell_spread_deg=0.2, twin_grains=1,
                                    twin_period=4.0, cell_walk_deg=0.1, bend_grains=1, seed=5)  # fmt: skip


class TestPolycrystal3D(unittest.TestCase):
    def setUp(self):
        self.ph = deformed_3d()

    def test_maps(self):
        ph = self.ph
        self.assertEqual(ph["U"].shape, (6, 21, 21, 3, 3))
        self.assertEqual(ph["pos"].shape, (6 * 21 * 21, 3))
        z = ph["pos"][:, 2].reshape(6, 21, 21)
        np.testing.assert_array_equal(z[:, 0, 0], (np.arange(6) - 2.5) * 1.0)
        np.testing.assert_array_equal(ph["inside"].ravel(), np.linalg.norm(ph["pos"][:, :2], axis=1) <= 10.0)
        self.assertTrue(np.isnan(ph["U"][~ph["inside"]]).all())
        np.testing.assert_allclose(np.linalg.det(ph["U"][ph["inside"]]), 1.0, atol=16 * np.finfo(float).eps)
        self.assertGreater(ph["twin"].sum(), 0)
        self.assertGreater(len(np.unique(ph["grain"][ph["inside"]])), 10)
        again = deformed_3d()
        np.testing.assert_array_equal(again["U"], ph["U"])

    def test_porosity_and_sizes(self):
        ph = anri.phantom.polycrystal(41, 0.5, 10.0, 60, nz=8, cell_spread_deg=0.0, twin_grains=0, size_sigma=0.2,
                                      hard_core=0.5, porosity=0.15, seed=2)  # fmt: skip
        sample = np.linalg.norm(ph["pos"][:, :2], axis=1).reshape(8, 41, 41) <= 10.0
        pores = sample & ~ph["inside"]
        self.assertLessEqual(abs(pores.sum() - 0.15 * sample.sum()), 1)  # the quantile cut: to a voxel
        self.assertTrue(np.all(ph["grain"][pores] == -1))
        np.testing.assert_array_equal(ph["cell"], ph["grain"])  # no cells: each grain is one
        U = ph["U"][ph["inside"]]
        g = ph["grain"][ph["inside"]]
        first = U[np.unique(g, return_index=True)[1]][np.searchsorted(np.unique(g), g)]
        np.testing.assert_array_equal(U, first)  # one orientation per grain

    def test_tensormap_3d_and_strain(self):
        lp = np.array([4.9134, 4.9134, 5.4052, 90.0, 90.0, 120.0])
        ph = anri.phantom.polycrystal(21, 1.0, 10.0, 15, nz=4, cell_spread_deg=0.0, twin_grains=0, porosity=0.1,
                                      strain_rms=1e-3, seed=4)  # fmt: skip
        self.assertEqual(ph["strain"].shape, (15, 3, 3))
        np.testing.assert_array_equal(ph["strain"], np.swapaxes(ph["strain"], 1, 2))
        tm = anri.phantom.tensormap(ph, lp, 154, "quartz", 1.0)
        self.assertEqual(tm.shape, (4, 21, 21))
        solid = tm.phase_ids == 0
        np.testing.assert_array_equal(tm.density, solid.astype(float))
        for k in ("ipf_x", "ipf_y", "ipf_z"):  # colours inside, in [0, 1]; one colour per grain (no spread)
            rgb = tm.maps[k]
            self.assertEqual(rgb.shape, (4, 21, 21, 3))
            self.assertTrue(np.all((rgb[solid] >= 0) & (rgb[solid] <= 1)))
            labels = tm.labels[solid]
            first = rgb[solid][np.unique(labels, return_index=True)[1]][np.searchsorted(np.unique(labels), labels)]
            np.testing.assert_array_equal(rgb[solid], first)
        per_grain = {k: tm.maps[k].copy() for k in ("ipf_x", "ipf_y", "ipf_z")}
        tm.get_ipf_maps()  # ImageD11 colouring every voxel: the per-grain shortcut gives the same colours
        for k, v in per_grain.items():
            # colours in [0, 1] by two codes (ImageD11 per voxel, anri per grain): their roundings, a few ulps
            np.testing.assert_allclose(v, tm.maps[k], rtol=0, atol=16 * np.finfo(float).eps)
        B = anri.crystal.structure.B_matrix(lp)
        for k in range(4):
            e = anri.io.imaged11.entries_from_tensormap(tm, z_layer=k)
            np.testing.assert_array_equal(e["pos"][:, 2], (k - 1.5) * 1.0)
            # the layer's voxels, matched by position, hold U and the grain's strain
            layer = slice(k * 441, (k + 1) * 441)
            inside = ph["inside"][k].ravel()
            pos = ph["pos"][layer][inside]
            order = np.lexsort((pos[:, 1], pos[:, 0]))
            got = np.lexsort((e["pos"][:, 1], e["pos"][:, 0]))
            np.testing.assert_array_equal(e["pos"][got], pos[order])
            strain, U = anri.calib.fit.lattice_strain(e["ubi"][got], np.asarray(B))
            grain = ph["grain"][k].ravel()[inside][order]
            # through the UBI and back: a deformation gradient and a rotation of entries near 1, so a few ulps of 1
            ulps = 16 * np.finfo(float).eps
            np.testing.assert_allclose(strain, ph["strain"][grain], rtol=0, atol=ulps)
            np.testing.assert_allclose(U, ph["U"][k].reshape(-1, 3, 3)[inside][order], rtol=0, atol=ulps)


if __name__ == "__main__":
    unittest.main()
