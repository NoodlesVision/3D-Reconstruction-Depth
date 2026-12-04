import unittest

import cv2
import numpy as np

from head_depth_boundary import crown_depth_fringe, crown_edge_gaps, upper_head_envelope


class HeadDepthBoundaryTest(unittest.TestCase):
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
