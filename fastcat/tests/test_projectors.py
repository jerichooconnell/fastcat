"""
Tests for the backend-independent projectors (fastcat/projectors.py).

They run on the CPU backend so they work on machines without a GPU, and
check the projector against analytic results.
"""
import unittest

import numpy as np

from fastcat import projectors as P


def _small_geometry():
    nz, ny, nx = 24, 64, 64
    geo = P.geometry_default(nVoxel=(nz, ny, nx))
    geo.sVoxel = np.array((48.0, 128.0, 128.0))
    geo.dVoxel = geo.sVoxel / geo.nVoxel
    geo.DSO, geo.DSD = 1000.0, 1500.0
    geo.nDetector = np.array((32, 160))
    geo.dDetector = np.array((1.6, 1.6))
    geo.sDetector = geo.nDetector * geo.dDetector
    zs = (np.arange(nz) - (nz - 1) / 2) * geo.dVoxel[0]
    ys = (np.arange(ny) - (ny - 1) / 2) * geo.dVoxel[1]
    xs = (np.arange(nx) - (nx - 1) / 2) * geo.dVoxel[2]
    grids = np.meshgrid(zs, ys, xs, indexing="ij")
    return geo, grids


class ProjectorTest(unittest.TestCase):
    def test_line_integral_through_cylinder(self):
        geo, (Z, Y, X) = _small_geometry()
        radius, mu = 40.0, 0.02
        cylinder = ((X**2 + Y**2) <= radius**2).astype(np.float32) * mu
        proj = P.forward_project(cylinder, geo, np.array([0.0, 1.0]), backend="cpu")
        self.assertEqual(proj.shape, (2, 32, 160))
        centre = proj[:, 15:17, 79:81].mean()
        self.assertAlmostEqual(centre, 2 * radius * mu, delta=0.01)

    def test_tigre_orientation_convention(self):
        geo, (Z, Y, X) = _small_geometry()
        blob = np.exp(-((X - 20) ** 2 + (Y - 30) ** 2 + (Z - 8) ** 2) / 18.0)
        nv, nu = geo.nDetector
        du = geo.dDetector[1]
        for angle in (0.0, np.pi / 2, 2.0):
            proj = P.forward_project(blob, geo, np.array([angle]), backend="cpu")[0]
            vv, uu = np.mgrid[:nv, :nu]
            v_c = (proj * vv).sum() / proj.sum()
            u_c = (proj * uu).sum() / proj.sum()
            # Source at +x rotating counter-clockwise; u along +y, v=0 at +z
            xr = np.cos(angle) * 20 + np.sin(angle) * 30
            yr = -np.sin(angle) * 20 + np.cos(angle) * 30
            mag = geo.DSD / (geo.DSO - xr)
            self.assertAlmostEqual(u_c, mag * yr / du + nu / 2 - 0.5, delta=0.1)
            self.assertAlmostEqual(v_c, nv / 2 - 0.5 - mag * 8 / du, delta=0.1)

    def test_fdk_recovers_attenuation(self):
        geo, (Z, Y, X) = _small_geometry()
        phantom = ((X**2 + Y**2) <= 40.0**2).astype(np.float32) * 0.02
        insert = (np.abs(X - 15) <= 8) & (np.abs(Y + 10) <= 8) & (np.abs(Z) <= 10)
        phantom[insert] = 0.04
        angles = np.linspace(0, 2 * np.pi, 90, endpoint=False)
        proj = P.forward_project(phantom, geo, angles, backend="cpu")
        mid = phantom.shape[0] // 2
        core = (np.abs(X[mid] - 15) <= 4) & (np.abs(Y[mid] + 10) <= 4)
        background = ((X[mid] ** 2 + Y[mid] ** 2) < 30.0**2) & ~(
            (np.abs(X[mid] - 15) <= 12) & (np.abs(Y[mid] + 10) <= 12)
        )
        for filt in P.FDK_FILTERS:
            img = P.fdk(proj, geo, angles, filter=filt, backend="cpu")
            self.assertEqual(img.shape, phantom.shape)
            self.assertAlmostEqual(img[mid][background].mean(), 0.02, delta=0.001)
            self.assertAlmostEqual(img[mid][core].mean(), 0.04, delta=0.002)

    def test_backprojection_is_adjoint(self):
        geo, _ = _small_geometry()
        rng = np.random.default_rng(1)
        x = rng.random(tuple(geo.nVoxel)).astype(np.float32)
        y = rng.random((3,) + tuple(geo.nDetector)).astype(np.float32)
        angles = np.array([0.3, 1.9, 4.2])
        lhs = np.vdot(P.forward_project(x, geo, angles, backend="cpu").astype(float), y)
        rhs = np.vdot(x.astype(float), P.backproject(y, geo, angles, backend="cpu"))
        self.assertAlmostEqual(lhs / rhs, 1.0, delta=0.02)

    def test_backend_selection(self):
        with self.assertRaises(ValueError):
            P.set_backend("not-a-backend")
        previous = P._backend
        try:
            P.set_backend("cpu")
            self.assertEqual(P.get_backend(), "cpu")
        finally:
            P._backend = previous


if __name__ == "__main__":
    unittest.main()
