import os
import unittest

import numpy as np

QUARTZ_FLYXDM_H5 = os.path.join(
    os.path.dirname(__file__), "..", "data", "phantoms", "quartz_flyxdm", "quartz_flyxdm_tmap.h5"
)


class TestQuartzFlyxdm(unittest.TestCase):
    def setUp(self):
        from ImageD11.sinograms.tensor_map import TensorMap

        self.tmap = TensorMap.from_h5(QUARTZ_FLYXDM_H5)
        self.mask = self.tmap.labels >= 0

    def test_shape(self):
        self.assertEqual(self.tmap.shape, (1, 96, 106))
        self.assertEqual(self.mask.sum(), 6818)
        self.assertTrue(np.isfinite(self.tmap.UBI[self.mask]).all())
        self.assertTrue(np.isnan(self.tmap.UBI[~self.mask]).all())

    def test_no_2pi_in_B(self):
        # B[0, 0] is each voxel's own a* = sqrt(inv(UBI UBI^T)[0, 0]), without 2pi (not the reference lattice's
        # 2 / (sqrt(3) a): the voxels are strained, by up to 0.16 %). A 3 x 3 inverse of a well conditioned metric and a
        # square root: a few ulps (measured: 2)
        U = self.tmap.UBI[self.mask]
        a_star = np.sqrt(np.linalg.inv(U @ np.swapaxes(U, 1, 2))[:, 0, 0])
        np.testing.assert_allclose(self.tmap.B[self.mask][:, 0, 0], a_star, rtol=16 * np.finfo(float).eps)

    def test_consistent(self):
        UBI = self.tmap.UBI[self.mask]
        UB = self.tmap.UB[self.mask]
        ulps = 16 * np.finfo(float).eps * 5  # products of entries up to ~5 (UBI of a ~5 A cell)
        np.testing.assert_allclose(UB @ UBI, np.broadcast_to(np.eye(3), UB.shape), atol=ulps)
        np.testing.assert_allclose(self.tmap.U[self.mask] @ self.tmap.B[self.mask], UB, atol=ulps)


AM316L_H5 = os.path.join(os.path.dirname(__file__), "..", "data", "phantoms", "am316l", "am316l_tmap.h5")


class TestAM316L(unittest.TestCase):
    def setUp(self):
        from ImageD11.sinograms.tensor_map import TensorMap

        self.tmap = TensorMap.from_h5(AM316L_H5)
        self.mask = self.tmap.phase_ids >= 0

    def test_shape(self):
        self.assertEqual(self.tmap.shape, (1, 103, 103))
        self.assertEqual(self.mask.sum(), 7845)
        self.assertTrue(np.isfinite(self.tmap.UBI[self.mask]).all())
        self.assertEqual(self.tmap.twin.sum(), 253)

    def test_lattice(self):
        a = self.tmap.phases[0].lattice_parameters[0]
        np.testing.assert_allclose(a, 3.5966)
        U = self.tmap.UBI[self.mask]  # B[0, 0] is each voxel's own a*, no 2pi (see TestQuartzFlyXDM.test_no_2pi_in_B)
        a_star = np.sqrt(np.linalg.inv(U @ np.swapaxes(U, 1, 2))[:, 0, 0])
        np.testing.assert_allclose(self.tmap.B[self.mask][:, 0, 0], a_star, rtol=16 * np.finfo(float).eps)

    def test_entries(self):
        from anri.io.imaged11 import entries_from_tensormap

        e = entries_from_tensormap(self.tmap)
        self.assertEqual(len(e["pos"]), 7845)
        self.assertLessEqual(np.linalg.norm(e["pos"][:, :2], axis=1).max(), 25.0)
