import unittest

import cv2
import numpy as np

from beining_display import display_geometry
from beining_display_crown import check_open_rim, display_crown
from beining_overlap import matches


class TestMeasuredSurface(unittest.TestCase):
    def test_original_crown_keeps_the_ragged_photographic_mesh(self):
        mesh = {
            "vertices": np.array([[0, -1, 0], [1, -.6, 0], [2, -.8, 0], [1, 0, 0]]),
            "faces": np.array([[0, 1, 3], [1, 2, 3]]),
            "uv": np.array([[0, 1], [.5, .6], [1, .8], [.5, 0]]),
            "crown_face_mask": np.zeros(2, bool),
            "depth_supported": np.array([True, True, True, False]),
        }
        snapshot = {k: v.copy() for k, v in mesh.items()}
        actual, audit = display_geometry(mesh, None, {}, {}, {}, None, None, trim_top=False)
        self.assertEqual(audit, {"status": "original_edge", "added_triangles": 0})
        self.assertEqual(actual.keys(), snapshot.keys())
        for key in snapshot:
            np.testing.assert_array_equal(actual[key], snapshot[key])
        mesh["crown_face_mask"][0] = True
        with self.assertRaisesRegex(ValueError, "requires a photographic base"):
            display_geometry(mesh, None, {}, {}, {}, None, None, trim_top=False)

    def test_lowest_missing_strip_sets_one_planar_open_rim(self):
        angles = np.deg2rad(np.arange(-114, 115, 3))
        top = -1+.38*np.exp(-((angles-.12)/.22)**2)
        t = np.linspace(0, 1, 21)[:, None]
        y = top[None]*(1-t)+.7*t
        x, z = np.broadcast_arrays(np.sin(angles), y)[0], np.broadcast_arrays(-np.cos(angles), y)[0]
        v = np.stack((x,y,z),axis=-1).reshape(-1,3)
        u, h = np.meshgrid(np.linspace(.05,.95,len(angles)),np.linspace(.95,.05,len(t)))
        uv = np.column_stack((u.ravel(),h.ravel()))
        a = np.arange(len(v)).reshape(y.shape)[:-1,:-1].ravel()
        f = np.vstack((np.c_[a,a+len(angles),a+1],np.c_[a+1,a+len(angles),a+len(angles)+1])).astype(np.int32)
        lm = np.zeros((68,3))
        lm[42:48,0] = .5
        mesh, audit = display_crown(dict(vertices=v,faces=f,uv=uv),{"world_to_camera":np.eye(4)},
                                    [0,0,0],lm,np.ones(len(v),bool),open_top=True)
        self.assertFalse(mesh["crown_face_mask"].any())
        self.assertEqual(audit["triangles_in_cut_plane"],0)
        self.assertGreater(audit["cut_height"],-.67)
        self.assertLess(audit["cut_height"],-.54)
        self.assertGreater(audit["upper_boundary_edges"],60)
        self.assertTrue(np.all(mesh["vertices"][:,1] >= audit["cut_height"]-1e-8))
        self.assertEqual(np.count_nonzero(mesh["vertices"][:,1]>.5),np.count_nonzero(v[:,1]>.5))
        rim = mesh["top_rim_indices"]
        closed = np.vstack((mesh["faces"],rim[[0,len(rim)//2,-1]]))
        with self.assertRaisesRegex(ValueError,"lid|open planar rim"):
            check_open_rim(mesh["vertices"],closed,rim,audit["plane_normal_world"],audit["plane_offset_world"])

    def test_reciprocal_texture_matches_recover_a_shift_and_reject_flat_overlap(self):
        rng = np.random.default_rng(1284)
        detail = cv2.GaussianBlur(rng.normal(125,40,(200,240)).astype(np.float32),(0,0),.9)
        photo = np.repeat(detail[...,None],3,axis=2)
        tx,ty = 3.,-2.
        other = cv2.warpAffine(photo,np.float32([[1,0,tx],[0,1,ty]]),(240,200))
        valid = np.zeros((200,240),bool)
        valid[12:-12,12:-12] = True
        flow,trust,info = matches(photo,other,valid)
        self.assertTrue(info["applied"])
        self.assertLess(info["held_out_median_uv_pixels"][1],.25)
        np.testing.assert_allclose(np.median(flow[trust>.7],axis=0),[tx,ty],atol=.25)
        self.assertFalse(trust[~valid].any())
        _,trust,info = matches(photo,np.full_like(photo,120),valid)
        self.assertFalse(info["applied"])
        self.assertFalse(trust.any())


if __name__=="__main__":
    unittest.main()
