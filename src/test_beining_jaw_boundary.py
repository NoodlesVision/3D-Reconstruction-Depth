import unittest

import numpy as np

from beining_jaw_boundary import fair_outline, fit_boundary, relax_lower_curve
from mesh_topology import edge_counts
from reconstruction_kernels import make_mesh


class TestJawBoundary(unittest.TestCase):
    def setUp(self):
        width, height = 255, 141
        self.yaw, self.pitch = np.meshgrid(np.linspace(-135, 135, width), np.linspace(-68, 65, height))
        self.domain = (np.abs(self.yaw) < 108) & (self.pitch > -44) & (self.pitch < 48)
        self.domain[115:, 124:132] = False
        self.domain[75:80, 20:32] = True

    def test_lower_fit_removes_a_connected_tab_and_bridges_a_notch(self):
        raw, fit, weight = fit_boundary(self.domain, self.yaw, self.pitch)
        self.assertTrue(self.domain[77, 20])
        self.assertLess(fit[77, 20], 0)
        self.assertFalse(self.domain[117, 128])
        self.assertGreater(fit[117, 128], 0)
        upper = (self.pitch < -33) & (np.abs(self.yaw) < 68)
        np.testing.assert_array_equal(fit[upper], raw[upper])
        self.assertTrue(np.all(weight[upper] == 0))

    def test_angular_remesh_keeps_one_welded_open_surface_and_the_face_center(self):
        pivot = [0, 0, 2.]
        frame = np.eye(4)
        limits = np.array([[-135., -68.], [135., 65.]])
        radius = .48 + .013 * np.cos(np.deg2rad(3 * self.pitch))
        vertices, faces, uv = make_mesh(radius, self.domain, *np.deg2rad(limits), pivot, frame)
        geometry = {"angular_grid_wh": self.domain.shape[::-1], "angular_limits_degrees": limits,
                    "pivot_in_front_camera": pivot}
        model = dict(vertices=vertices, faces=faces, uv=uv)

        def support(points, normals, strong):
            return np.full(len(points), not strong)

        result, _, _ = fair_outline(model, geometry, {"world_to_camera": frame}, support)
        _, edges, _, count, winding = edge_counts(result["faces"])
        self.assertFalse(np.any(count > 2))
        self.assertFalse(np.any(winding[count == 2] != 0))
        self.assertEqual(len(result["vertices"]) - len(edges) + len(result["faces"]), 1)
        boundary_degree = np.bincount(edges[count == 1].ravel())
        self.assertFalse(np.any((boundary_degree != 0) & (boundary_degree != 2)))
        self.assertGreater(relax_lower_curve(result, geometry), 0)
        center = np.argmin(np.linalg.norm(uv - [.5, .5], axis=1))
        corresponding = np.argmin(np.linalg.norm(result["uv"] - uv[center], axis=1))
        np.testing.assert_allclose(result["vertices"][corresponding], vertices[center], atol=3e-7)


if __name__ == "__main__":
    unittest.main()
