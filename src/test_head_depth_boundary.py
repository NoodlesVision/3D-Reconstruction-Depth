import unittest

import cv2
import numpy as np

from fuse_head_case9 import constrain_samples, limit_chin_extension, observe_chin
from head_depth_boundary import crown_depth_fringe, crown_edge_gaps, jaw_depth_fringe, upper_head_envelope


class HeadDepthBoundaryTest(unittest.TestCase):
    def test_chin_correction_is_limited_by_a_visible_contour(self):
        values = np.ones((6, 6))
        domain = np.ones_like(values, dtype=bool)
        rays = np.broadcast_to([2., 0., -1.], (*values.shape, 3))
        pivot = np.array([0., 0., 4.])
        intrinsics = np.diag([10., 10., 1.])
        outside = np.tile(np.maximum(np.arange(25) - 10, 0), (8, 1)).astype(np.float32)
        valid = np.ones_like(outside, dtype=np.uint8)

        kept = limit_chin_extension(values, values, domain, rays, pivot, np.eye(4),
                                    [(valid, outside, np.eye(4), intrinsics)], 1.)
        missing = limit_chin_extension(values, values, domain, rays, pivot, np.eye(4),
                                       [(np.zeros_like(valid), outside, np.eye(4), intrinsics)], 1.)

        self.assertTrue((kept < .25).all())
        np.testing.assert_allclose(missing, values)

    def test_chin_depth_checks_only_observed_face_rays(self):
        depth = np.ones((5, 5))
        face = np.zeros_like(depth, dtype=bool)
        face[2, 2] = True
        points = np.array([[2., 2., 1.], [1.8, 1.8, .9], [2.2, 2.2, 1.1], [3., 2., 1.], [-3., 2., 1.]])

        observed, residual = observe_chin(points, (depth, face, np.eye(4), np.eye(3)))

        np.testing.assert_array_equal(observed, [True, True, True, False, False])
        self.assertEqual(residual[0], 0.)
        self.assertLess(residual[1], -.024)
        self.assertGreater(residual[2], .024)

    def test_measured_jaw_survives_fixture_clip_and_occlusion_with_source_evidence(self):
        mask = np.zeros((110, 110), np.uint8)
        mask[7:100, 10:80] = 1
        other_mask = np.zeros_like(mask)
        other_mask[7:100, 10:100] = 1
        capture = np.ones_like(mask)
        capture[:, 80:] = 0
        face = np.zeros_like(mask, dtype=bool)
        face[69:95, 78:84] = True
        frames = {
            view: {"mask": outline, "valid": np.ones_like(mask, dtype=bool),
                   "depth": np.full(mask.shape, 1. if view == "L" else .8),
                   "confidence": np.ones(mask.shape), "world_to_camera": np.eye(4),
                   "intrinsics": np.eye(3), "capture_limit": None}
            for view, outline in (("F", other_mask), ("L", mask), ("R", other_mask))
        }
        left = frames["L"]
        left.update(capture_limit=capture, valid=capture > 0, raw_valid=np.ones_like(face), jaw_face_mask=face)
        left["raw_valid"][76, 81] = False
        left["depth"][80, 81] = 1.1
        frames["F"]["depth"][84, 81] = 1.2
        measured = {}
        fringe = jaw_depth_fringe(frames, measured)["L"]

        self.assertTrue(fringe[72, 81])
        self.assertTrue(measured["L"][72, 81])
        self.assertFalse(fringe[72, 84])  # outside the source face mask
        self.assertFalse(fringe[76, 81])  # missing source depth
        self.assertFalse(fringe[80, 81])  # source depth discontinuity
        self.assertFalse(fringe[84, 81])  # another camera sees farther through the point

        # When the other cameras lack coverage, prioritise a continuous,
        # confident face measurement from the source camera.
        other_mask[:, 80:] = 0
        left["confidence"][73, 81] = .5
        face[98:103, 39:43] = True
        capture[100:, :] = 0
        left["valid"] = capture > 0
        fringe = jaw_depth_fringe(frames)["L"]
        self.assertTrue(fringe[72, 81])
        self.assertTrue(fringe[101, 41])  # measured chin clipped by the fixture
        self.assertFalse(fringe[73, 81])  # low confidence without a second observation
        self.assertFalse(fringe[76, 81])
        self.assertFalse(fringe[80, 81])
        self.assertFalse(fringe[102, 41])  # beyond the local chin band
        left.pop("jaw_face_mask")
        self.assertFalse(jaw_depth_fringe(frames)["L"].any())

    def test_jaw_relaxation_requires_depth_agreement_in_a_second_view(self):
        masks = {view: np.ones((80, 80), np.uint8) for view in ("F", "L", "R")}
        masks["L"][:, :35] = 0
        cameras = {view: {"world_to_camera": np.eye(4), "intrinsics": np.eye(3)} for view in masks}
        # The lower point is fifteen pixels outside L's mask, but projects
        # onto the head with the same depth in R.
        positions = {"F": np.array([[20., 10., 1.], [20., 32., 1.], [20., 64., 1.]]),
                     "L": np.empty((0, 3)), "R": np.empty((0, 3))}
        weights = {view: np.ones(len(points)) for view, points in positions.items()}
        frames = {view: {"depth": np.ones((80, 80), np.float32), "valid": mask > 0}
                  for view, mask in masks.items()}

        def filtered(relax):
            return constrain_samples(np.eye(4), cameras, masks, positions.copy(), weights.copy(), 10,
                                     relaxed_jaw=relax, frames=frames)

        self.assertEqual(len(filtered(False)[0]["F"]), 2)
        retained, confidence = filtered(True)
        self.assertEqual(len(retained["F"]), 3)
        self.assertLess(confidence["F"][-1], 1.)
        frames["R"]["depth"][64, 20] = 1.2
        self.assertEqual(len(filtered(True)[0]["F"]), 2)

    def test_convex_envelope_bridges_crown_but_preserves_jaw_indentation(self):
        polygon = np.array([(12, 30), (20, 12), (32, 12), (38, 24), (44, 12), (56, 12),
                            (64, 28), (60, 53), (44, 53), (42, 65), (24, 65), (15, 52)], np.int32)
        outline = upper_head_envelope(polygon, (72, 72))
        before = cv2.fillPoly(np.zeros((72, 72), np.uint8), [polygon], 1)
        after = cv2.fillPoly(np.zeros_like(before), [outline], 1)

        self.assertEqual(before[13, 38], 0)
        self.assertEqual(after[13, 38], 1)
        self.assertEqual(before[59, 54], 0)
        self.assertEqual(after[59, 54], 0)
        # Re-vectorizing the raster boundary can shift an edge by one pixel.
        for source, target in ((before, after), (after, before)):
            tolerance = cv2.dilate(source, np.ones((3, 3), np.uint8))
            self.assertFalse(np.any(target[37:] > tolerance[37:]))

    def test_fringe_requires_head_depth_agreement_and_respects_capture_limit(self):
        mask = np.zeros((64, 64), np.uint8)
        mask[13:55, 10:54] = 1
        side_mask = mask.copy()
        side_mask[10:13, 10:54] = 1
        one = np.ones(mask.shape)
        frames = {
            view: {"mask": outline, "valid": np.ones_like(mask, dtype=bool), "depth": one.copy(),
                   "world_to_camera": np.eye(4), "intrinsics": np.eye(3), "capture_limit": None}
            for view, outline in (("F", mask), ("L", side_mask), ("R", mask))
        }
        frames["F"]["depth"][12, 21] = 1.2
        frames["L"]["depth"][12, 32] = 1.2
        frames["F"]["capture_limit"] = np.ones_like(mask)
        frames["F"]["capture_limit"][12, 39] = 0

        fringe = crown_depth_fringe(frames)["F"]

        self.assertTrue(fringe[12, 20])
        self.assertFalse(fringe[12, 21])
        self.assertFalse(fringe[12, 32])
        self.assertFalse(fringe[12, 39])
        self.assertFalse(fringe[10, 26])
        self.assertFalse(np.any(fringe & (mask > 0)))

        # The convex envelope can span a larger dent than the legacy fringe.
        frames["L"]["mask"][5:10, 10:54] = 1
        frames["F"]["depth_envelope"] = mask.copy()
        frames["F"]["depth_envelope"][8:13, 23:41] = 1
        fringe = crown_depth_fringe(frames)["F"]
        self.assertTrue(fringe[8, 24])
        self.assertFalse(fringe[12, 20])
        self.assertFalse(fringe[12, 32])
        self.assertFalse(fringe[12, 39])

    def test_edge_interpolation_only_bridges_local_crown_notches(self):
        domain = np.zeros((120, 240), bool)
        domain[12:110, 4:-4] = True
        domain[12:23, 115:125] = False
        domain[12:23, 8:18] = False
        domain[45:50, 115:125] = False

        repair = crown_edge_gaps(domain, np.deg2rad([-130, -75]), np.deg2rad([130, 75]))

        self.assertTrue(repair[19, 120])
        self.assertFalse(repair[:, :18].any())
        self.assertFalse(repair[45:50].any())
        self.assertFalse(np.any(repair & domain))

    def test_upper_flank_notch_is_bridged_without_reaching_lower_face(self):
        domain = np.zeros((120, 240), bool)
        domain[5:105, 8:235] = True
        domain[14:22, 206:235] = False
        domain[58:66, 206:235] = False

        repair = crown_edge_gaps(domain, np.deg2rad([-130, -75]), np.deg2rad([130, 75]))

        self.assertTrue(repair[17, 220])
        self.assertFalse(repair[58:66].any())
        self.assertFalse(repair[:, 235:].any())
