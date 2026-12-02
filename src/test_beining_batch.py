import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

import run_beining
from anchor_front_head_texture import feature_flags
from audit_head_fusion import filtered_render, mip_chain
from beining_camera_fit import fit_facemesh, fit_side, local_observations, projection
from beining_crown_texture import paint_crown, texture_band
from beining_display import feature_field
from beining_display_crown import display_crown, trim_unseen_flanks
from beining_inputs import FEATURES, eligible, triplet
from complete_head_crown import edge_counts
from file_hash import digest
from fuse_head_case9 import make_mesh


class TestBeiningBatch(unittest.TestCase):
    def test_posterior_trim_removes_empty_terminal_strip_but_preserves_supported_ear_beyond_a_gap(self):
        size = (257, 43)
        limits = np.array([[-128., -45.], [128., 36.]])
        mask = np.ones(size[::-1], bool)
        vv, ff, uv = make_mesh(np.ones(size[::-1]), mask, *np.deg2rad(limits), np.zeros(3), np.eye(4))
        angle = np.rad2deg(np.arctan2(vv[:, 0], -vv[:, 2]))
        supported = (angle <= 97) & ~((angle > -108) & (angle < -90))
        new, _, _, _, info = trim_unseen_flanks(vv, ff, uv, supported, (size, limits))
        after = np.rad2deg(np.arctan2(new[:, 0], -new[:, 2]))
        self.assertGreater(info["trimmed_without_photo_support"], 100)
        self.assertLess(after.max(), 100)
        self.assertGreater(after.max(), 90)
        self.assertAlmostEqual(after.min(), angle.min())
        np.testing.assert_array_equal(new[np.abs(after) < 70], vv[np.abs(angle) < 70])

    def test_patch_crown_uses_only_photographic_hair_and_preserves_measured_chart(self):
        x, y = np.meshgrid(np.arange(512), np.arange(512))
        head = (x > 35) & (x < 480) & (y > 22) & (y < 461)
        hair = head & (y < 128)
        skin = [177, 130, 102]
        photo = np.empty((512, 512, 3), np.uint8)
        photo[:] = skin
        fibers = (39+11*np.sin(.65*x+.19*y)+5*np.cos(.17*x-.23*y)).astype(np.uint8)
        photo[hair] = fibers[hair, None]+[0, 3, 5]
        geo = np.array([[0, 4, 1], [1, 4, 5], [1, 5, 2], [2, 5, 6], [2, 6, 3], [3, 6, 7],
                        [3, 7, 0], [0, 7, 4], [0, 1, 2], [2, 3, 0]], np.int32)
        uv = np.array([[.15,.22],[.38,.22],[.38,.46],[.15,.46],[.11,.16],[.43,.16],[.43,.55],[.11,.55],
                       [.51,.12],[.97,.12],[.97,.70],[.51,.70]])
        uv_faces = geo.copy()
        uv_faces[-2:] += 8
        mesh = {"faces": geo, "uv_faces": uv_faces, "uv": uv, "crown_face_mask": np.arange(len(geo)) >= 8}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p/"photos").mkdir()
            sources = {}
            for v in "FLR":
                image, mask = p/"photos"/f"{v}_img_cross.jpg", p/f"hair_{v}.png"
                Image.fromarray(photo).save(image, quality=97)
                Image.fromarray(255*hair.astype(np.uint8)).save(mask)
                Image.fromarray(255*head.astype(np.uint8)).save(p/f"mask_{v}.png")
                sources[v] = {"sha256": digest(image), "hair_mask_sha256": digest(mask), "native_wh": [512, 512],
                              "landmarks68_native": [[256, 200]]*68}
            atlas = np.full((512, 512, 3), skin, np.uint8)
            labels = np.ones(atlas.shape[:2], np.uint8)
            report, _ = paint_crown(atlas, labels, mesh, 3, p, sources)
            np.testing.assert_array_equal(atlas[110, 150], skin)
            self.assertTrue(np.all(labels[:, :230] == 1))
            center = atlas[210:355, 310:430]
            self.assertLess(float(center.mean()), 60)
            self.assertGreater(float(texture_band(center).mean()), 1)
            self.assertGreater(report["direct_exemplar_fraction"], .90)
            for r in report["candidate_patches"]:
                tx, ty, w, h = r["native_xywh"]
                self.assertTrue(hair[ty:ty+h, tx:tx+w].all())
            Image.fromarray(255*head.astype(np.uint8)).save(p/"hair_F.png")
            with self.assertRaisesRegex(ValueError, "unbound crown hair mask"):
                paint_crown(atlas, labels, mesh, 3, p, sources)

    def test_uv_island_join_does_not_blur_photographed_rim_into_empty_atlas(self):
        atlas = np.zeros((128, 512, 3), np.uint8)
        atlas[:, (30, 31, 400, 401)] = 190
        uv = np.zeros((5, 4, 2), np.float32)
        uv[..., 0] = [30, 31, 400, 401]
        uv[..., 1] = np.arange(5)[:, None]+21
        mask = np.ones((5, 4), bool)
        charts = np.broadcast_to([0, 0, 1, 1], mask.shape)
        rendered = filtered_render(mip_chain(atlas), uv, mask, charts)
        self.assertTrue(np.all(rendered == 190))

    def test_feature_core_covers_displaced_visible_lid_but_not_the_far_eye_prediction(self):
        points = np.full((68, 2), 50., dtype=float)
        lid = np.array([[0, 0], [3, -1], [7, -1], [10, 0], [7, 1], [3, 1]])
        points[36:42], points[42:48] = lid+[12, 24], lid+[64, 24]
        side = points.copy()
        side[36:48, 1] += 5
        mask = feature_field(points, {"R": side}, (85, 100))
        self.assertEqual(mask[29, 17], 1)
        self.assertLess(mask[29, 69], .6)
        self.assertEqual(mask[65, 17], 0)

    def test_display_crown_shares_a_clean_rim_and_keeps_the_lower_back_open(self):
        yaw = np.deg2rad(np.linspace(-113, 118, 49))
        top = -1+.07*np.sin(7*yaw)
        ring = np.column_stack((np.sin(yaw), top, -np.cos(yaw)))
        xyz = np.vstack((ring, ring+[0, 1.8, 0]))
        n = len(ring)
        i = np.arange(n-1)
        faces = np.vstack((np.c_[i, i+n, i+1], np.c_[i+1, i+n, i+n+1])).astype(np.int32)
        u = np.linspace(.18, .80, n)
        uv = np.vstack((np.c_[u, .8+0*u], np.c_[u, .2+0*u]))
        landmarks = np.zeros((68, 3))
        landmarks[42:48, 0] = .5
        result, audit = display_crown({"vertices": xyz, "faces": faces, "uv": uv},
                                         {"world_to_camera": np.eye(4)}, [0, 0, 0], landmarks)
        _, edges, _, count, winding = edge_counts(result["faces"])
        self.assertFalse(np.any((count > 2) | ((count == 2) & (winding != 0))))
        self.assertGreater(audit["open_edges_above_cut_before"], 0)
        self.assertEqual(audit["open_edges_above_cut_after"], 0)
        self.assertGreater((count == 1).sum(), 0)
        self.assertTrue(np.all(result["vertices"][edges[count == 1], 1] >= audit["cut_height"]-1e-8))
        self.assertEqual(result["crown_face_mask"].sum(), audit["added_triangles"])

    def test_all_sets_include_one_unless_skipped_and_preserve_nonstandard_side_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("10", "7", "1", "notes"):
                (root / name).mkdir()
            for name in ("cross03.jpg", "cross2.jpg", "cross4.jpg"):
                (root / "7" / name).touch()
            for side in ("left", "center", "right"):
                (root / "10" / f"capture_{side}交叉偏振.jpg").touch()
                (root / "10" / f"capture_{side}平行偏振.jpg").touch()
            for v in "FLR":
                (root/"1"/f"{v}_img_cross.jpg").touch()
            self.assertEqual([p.name for p in eligible(root)], ["1", "7", "10"])
            self.assertEqual([p.name for p in eligible(root, skip_one=True)], ["7", "10"])
            self.assertEqual(triplet(root/"1")["R"].name, "R_img_cross.jpg")
            self.assertEqual([p.name for p in triplet(root / "7").values()], ["cross03.jpg", "cross2.jpg", "cross4.jpg"])
            standard = [f"{v}_img_cross.jpg" for v in "FLR"]
            for name in standard:
                (root/"7"/name).touch()
            self.assertEqual([p.name for p in triplet(root/"7").values()], standard)
            self.assertEqual(triplet(root / "10")["F"].name, "capture_center交叉偏振.jpg")
            with self.assertRaisesRegex(ValueError, "Not an eligible"):
                triplet(root / "notes")
            (root / "10" / "other_left交叉偏振.jpg").touch()
            with self.assertRaisesRegex(ValueError, "exactly one"):
                triplet(root / "10")

    def test_batch_can_publish_without_a_private_outline_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, checkpoint, parser = (root/name for name in ("inputs", "checkpoint", "parser.onnx"))
            source.mkdir()
            checkpoint.mkdir()
            parser.touch()
            review = root/"review.json"
            review.write_text("{}")
            for name, manifest in (("auto", None), ("reviewed", review)):
                with self.subTest(name=name):
                    output = root/name

                    def execute(cmd, *, cwd, **_):
                        if cmd[1].name == "beining_inputs.py":
                            self.assertEqual("--outline-review" in cmd, manifest is not None)
                            if manifest:
                                self.assertEqual(cmd[cmd.index("--outline-review")+1], manifest)
                            inputs = cwd/"inputs"
                            inputs.mkdir()
                            (inputs/"batch.json").write_text('{"sets": ["0"]}')
                        if cmd[1].name == "beining_delivery.py":
                            (cwd/"results").mkdir()

                    with patch.object(run_beining.subprocess, "run", side_effect=execute):
                        run_beining.run(SimpleNamespace(source=source, output=output, checkpoint=checkpoint,
                                                        parser=parser, outline_review=manifest, face_mesh=None,
                                                        skip_one=False, refine_display=True, trim_top=False))
                    self.assertTrue(output.is_dir())
                    self.assertEqual((output/"outline_review.json").is_file(), manifest is not None)

    def test_new_feature_anchors_move_with_the_capture_without_the_old_strand(self):
        camera = SimpleNamespace(photo=np.zeros((90, 60, 3), np.uint8), depth=np.ones((90, 60)),
                                 frame_to_native=np.eye(3))
        profile = {"image_size": [60, 90], "face_polygon": [[0, 0], [59, 0], [59, 89], [0, 89]],
                   "strand_band": []}
        masks = []
        for box in ([40, 100, 100, 160], [400, 700, 460, 760]):
            profile["feature_boxes"] = {region: [box] for region in FEATURES}
            masks.append(feature_flags(camera, profile)[1])
        self.assertGreater(masks[0][13, 7], .9)
        self.assertLess(masks[1][13, 7], .01)
        self.assertGreater(masks[1][73, 43], .9)
        self.assertLess(max(m[30, 40] for m in masks), .01)

    def test_bad_side_pose_is_recovered_without_using_the_validation_points(self):
        rng = np.random.default_rng(42)
        xyz = rng.uniform(-.3, .3, (68, 3)) + [0, 0, 2]
        xyz[[0, 16], 0] = [-.34, .34]
        k = np.array([[700, 0, 300], [0, 700, 448], [0, 0, 1.]])
        correct = np.eye(4)
        correct[:3, 3] = [.14, .02, -.03]
        local = xyz + correct[:3, 3]
        wrong = correct.copy()
        wrong[:2, 3] += [.22, -.15]
        fit = fit_side((xyz, projection(xyz, k), k, np.eye(4), 896),
                       (local, projection(local, k), k, wrong, 896), "L")
        self.assertTrue(fit["applied"])
        self.assertFalse(set(fit["fit_ids_0_based"]) & set(fit["held_out_ids_0_based"]))
        self.assertGreater(min(fit["held_out_median_px_before"]), 60)
        self.assertLess(max(fit["held_out_median_px_candidate"]), .1)
        np.testing.assert_allclose(fit["side_from_front"], correct, atol=.001)

    def test_unused_off_frame_jaw_does_not_invalidate_side_camera(self):
        source = {"landmarks68_native": [[2, 3], [8, 3]]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "L.npz"
            np.savez(path, world_to_camera=np.eye(4), intrinsics=np.eye(3),
                     native_to_frame=np.eye(3), depth=np.ones((5, 6), np.float32))
            points, *_ = local_observations(path, source, [0])
            self.assertTrue(np.isnan(points[1]).all())
            with self.assertRaisesRegex(ValueError, "required calibration landmark"):
                local_observations(path, source, [1])

    def test_dense_fit_requires_improvement_on_independent_fan_landmarks(self):
        rng = np.random.default_rng(42)
        k = np.array([[800., 0, 300.], [0, 800., 448.], [0, 0, 1.]])
        points = rng.uniform(-.22, .22, (468, 3)) + [0, 0, 2]
        points[[1, 10, 152, 234, 454, 33, 263]] = [
            [0, 0, 1.8], [0, -.45, 2.], [0, .45, 2.], [-.42, 0, 2.], [.42, 0, 2.],
            [-.24, -.1, 2.], [.24, -.1, 2.],
        ]
        wrong = np.eye(4)
        wrong[:3, 3] = [.15, .12, 0.]
        truth = np.array([-.05, 0., 0.])
        front = (points, projection(points, k), k, np.eye(4), 896)
        side = (points+truth, projection(points+truth, k), k, wrong, 896)
        f = tuple(x[:68] if i in (0, 1) else x for i, x in enumerate(front))
        aligned = fit_facemesh(front, side, {"F": f, "L": (side[0][:68], side[1][:68], *side[2:])}, "L")
        conflicting = fit_facemesh(front, side, {"F": f, "L": (f[0]+wrong[:3, 3],
                                        projection(f[0]+wrong[:3, 3], k), k, wrong, 896)}, "L")
        self.assertTrue(aligned["applied"])
        self.assertFalse(conflicting["applied"])
        self.assertLess(max(aligned["held_out_median_px_candidate"]), .1)
        np.testing.assert_allclose(conflicting["side_from_front"], wrong)
