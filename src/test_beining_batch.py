import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import run_beining
from anchor_front_head_texture import feature_flags
from audit_head_fusion import filtered_render, mip_chain
from beining_camera_fit import fit_facemesh, fit_side, local_observations, projection
from beining_display import feature_field
from beining_display_crown import trim_unseen_flanks
from beining_inputs import FEATURES, eligible, triplet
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

    def test_all_sets_include_one_and_preserve_nonstandard_side_order(self):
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
                        if cmd[1].name == "beining_rim.py":
                            self.assertEqual(cmd[cmd.index("--base")+1], cwd/"display")
                            self.assertEqual(cmd[cmd.index("--inputs")+1], cwd/"inputs")
                            (cwd/"results").mkdir()

                    with patch.object(run_beining.subprocess, "run", side_effect=execute):
                        run_beining.run(SimpleNamespace(source=source, output=output, checkpoint=checkpoint,
                                                        parser=parser, outline_review=manifest, face_mesh=None))
                    self.assertTrue(output.is_dir())
                    self.assertEqual((output/"outline_review.json").is_file(), manifest is not None)

    def test_explicit_triplet_keeps_the_view_order_and_source_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photos = [root/f"capture-{view}.bmp" for view in "FLR"]
            for view, file in zip("FLR", photos):
                file.write_bytes(view.encode())
            checkpoint, parser = root/"weights", root/"parser.onnx"
            checkpoint.mkdir()
            parser.touch()
            output = root/"delivered"

            def execute(cmd, *, cwd, **_):
                if cmd[1].name == "beining_inputs.py":
                    self.assertEqual(cmd[cmd.index("--case")+1], "15")
                    staged = cmd[cmd.index("--source")+1]/"15"
                    views = {}
                    for view, photo in zip("FLR", photos):
                        alias = staged/f"{view}_img_cross.jpg"
                        self.assertEqual(alias.read_bytes(), photo.read_bytes())
                        views[view] = {"sha256": digest(alias)}
                    inputs = cwd/"inputs"
                    (inputs/"15").mkdir(parents=True)
                    (inputs/"15"/"sources.json").write_text(json.dumps({"views": views}))
                    (inputs/"batch.json").write_text('{"sets":["15"]}')
                if cmd[1].name == "beining_rim.py":
                    (cwd/"results").mkdir()

            with patch.object(run_beining.subprocess, "run", side_effect=execute):
                run_beining.run(SimpleNamespace(source=root/"missing-default-source", output=output,
                                                checkpoint=checkpoint, parser=parser, outline_review=None,
                                                face_mesh=None, case=["15"], photos=photos))
            report = json.loads((output/"input_selection.json").read_text())
            self.assertEqual(report["case"], "15")
            for view, photo in zip("FLR", photos):
                self.assertEqual(report["views"][view], {"source_file": str(photo), "sha256": digest(photo)})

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
