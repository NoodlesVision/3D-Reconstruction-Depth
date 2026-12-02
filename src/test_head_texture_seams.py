import unittest

import numpy as np

from photo_metrics import Capture
from head_photo_appearance import bake_priority, build_lighting, camera_weights
from head_texture_seams import NEIGHBORS, select_overlap_sources, select_texel_sources
from harmonize_head_texture import continue_exposure, photo_bands


def apply_at_control_resolution(base, colors, owner, bands):
    result = base.copy()
    for i, band in enumerate(bands):
        result += band.tone * band.trust[..., None]
        use = owner == i
        result[use] += (colors[i] - base - band.fine)[use] * band.detail[use, None]
    return result


class TestOverlapSeams(unittest.TestCase):
    def test_graphcut_replaces_fragmented_boundary_in_overlap(self):
        y, x = np.indices((36, 72))
        checker = (x + y) % 2 == 0
        scores = np.stack(
            ((x < 50) * np.where(checker, 1, .8), (x >= 22) * np.where(checker, .8, 1)),
            axis=-1,
        ).astype(np.float32)
        photo = np.repeat((100 + x + y)[..., None], 3, axis=-1).astype(np.float32)
        planned, _ = select_overlap_sources([photo, photo + 2], scores)
        before = scores.argmax(axis=-1)
        after = np.where(planned >= 0, planned, before)

        def edge_count(labels):
            return sum(np.count_nonzero(labels[a] != labels[b]) for a, b in NEIGHBORS)

        self.assertLess(edge_count(after), edge_count(before) / 4)
        np.testing.assert_array_equal(after[:, :22], before[:, :22])
        np.testing.assert_array_equal(after[:, 50:], before[:, 50:])

    def test_native_sampling_rejects_occluded_or_low_quality_choice(self):
        scores = np.array([[1, .8], [1, .2], [1, 0], [0, 0], [.4, .9]])
        source, count = select_texel_sources(scores, np.array([1, 1, 1, 1, -1]))
        np.testing.assert_array_equal(source, [1, 0, 0, -1, 1])
        self.assertEqual(count, 1)

    def test_corrects_an_exposure_step_without_erasing_skin_detail(self):
        y, x = np.indices((96, 192))
        signal = 125 + 12 * np.cos(x * np.pi) + y / 12
        image = np.repeat(signal[..., None], 3, axis=2).astype(np.float32)
        colors = [image - 23, image + 23, image]
        base = np.where((x < 96)[..., None], colors[0], colors[1])
        scores = np.stack((np.where(x < 94, 1., .4), np.where(x < 94, .4, 1.),
                           np.zeros_like(x)), axis=-1).astype(np.float32)
        owner, bands, _ = photo_bands(base, colors, scores, np.zeros_like(image[..., 0]), scores[..., 0])
        result = apply_at_control_resolution(base, colors, owner, bands)
        residual = (result - image)[48, :, 0]
        self.assertLess(abs(residual[96] - residual[95]), 5)
        # The real 24-level alternating detail still crosses the former seam.
        self.assertGreater(result[48, 96, 0] - result[48, 95, 0], 20)
        self.assertGreater(result[48, 96, 0] - result[48, 97, 0], 20)

    def test_moving_the_owner_does_not_move_the_stripe(self):
        y, x = np.indices((120, 480))
        front = np.repeat((128 + 5 * np.sin(y * .4))[..., None], 3, axis=2).astype(np.float32)
        side = front + (28 + 16 * np.cos((x - 201) * .58))[..., None].astype(np.float32)
        colors = [front, side, front]
        base = np.where((x < 310)[..., None], front, side)
        scores = np.stack((np.where(x < 200, 1., .32), np.where(x < 200, .32, 1.),
                           np.zeros_like(x)), axis=-1).astype(np.float32)
        previous_front = np.where(x < 310, 3., .32).astype(np.float32)
        owner, bands, _ = photo_bands(base, colors, scores, x * 0., previous_front)
        scan = apply_at_control_resolution(base, colors, owner, bands)[60, :, 0]
        edge, = np.flatnonzero(np.diff(owner[60]))
        self.assertLess(float(np.abs(np.diff(scan)[edge - 2:edge + 3]).max()), 2)
        self.assertLess(abs(float(np.diff(scan - side[60, :, 0])[309])), 2)
        self.assertGreater(np.corrcoef(scan[244:290], side[60, 244:290, 0])[0, 1], .95)

    def test_a_camera_cannot_supply_detail_or_tone_through_an_occlusion(self):
        y, x = np.indices((64, 128))
        image = np.full((64, 128, 3), 110, np.float32)
        scores = np.stack((np.full_like(x, .35, dtype=np.float32), (x < 78).astype(np.float32),
                           np.zeros_like(x)), axis=-1)
        owner, bands, _ = photo_bands(image, [image, image + 30, image], scores, y * 0., scores[..., 0])
        self.assertTrue((owner[20:40, 35:65] == 1).all())
        self.assertFalse((owner[:, 78:] == 1).any())
        self.assertFalse(bands[1].trust[:, 78:].any())

    def test_exposure_uses_the_boundary_not_a_band_inside_the_patch(self):
        y, x = np.indices((120, 150))
        ramp = np.repeat((4 + x / 10 + y / 30)[..., None], 3, axis=2).astype(np.float32)
        patch = (x > 14) & (x < 135) & (y > 12) & (y < 106)
        stripe = np.exp(-((x - 72) / 9.) ** 2 - ((y - 58) / 19.) ** 4)
        contaminated = ramp + (22 * stripe[..., None]).astype(np.float32)
        corrected = continue_exposure(contaminated, patch)
        remaining = corrected - ramp
        self.assertLess(abs(float(remaining[58, 72, 0] - remaining[58, 86, 0])), 1.5)
        self.assertLess(float(np.abs((corrected[patch] - contaminated[patch]).mean(axis=0)).max()), .1)
        np.testing.assert_array_equal(corrected[:6], contaminated[:6])

    def test_withheld_photo_colors_do_not_leak_and_native_detail_and_crown_survive(self):
        verts = np.array([[-.4,-.4,1.], [-.4,.4,1.], [.4,-.4,1.], [.4,.4,1.]])
        faces = np.array([[0,1,2], [2,1,3]], np.int32)
        mesh = verts, faces, np.array([[0.,1.], [0,0], [1,1], [1,0]]), faces
        crown, wh = np.array([False, True]), np.array([96,96])
        y, x = np.indices((96,96))
        pattern = np.repeat((100+18*(x%2))[...,None], 3, axis=2).astype(np.uint8)
        held = (x//12 + y//12)%4 == 0
        record = {"intrinsics": np.array([[90.,0,47.5],[0,90.,47.5],[0,0,1]]), "world_to_camera": np.eye(4)}
        c = Capture(record, pattern+15, pattern, np.dstack((x,y)), np.ones((96,96)), np.full((96,96),30.),
                    np.ones((96,96),bool), held, {"face": np.ones((96,96),bool)}, (0,0,96,96))
        masks = np.where(x+y>94, 1, 0)
        lighting = build_lighting(mesh, crown, wh, {"F": c}, masks)[0]
        c.photo[held] = 0
        np.testing.assert_array_equal(lighting, build_lighting(mesh, crown, wh, {"F": c}, masks)[0])
        self.assertGreater(lighting[25,25,0], 3)
        self.assertFalse(lighting[x+y>96].any())
        baked = bake_priority(pattern, lighting, wh, masks)
        self.assertEqual(int(baked[25,26,0]) - int(baked[25,25,0]), -18)
        np.testing.assert_array_equal(baked[x+y>96], pattern[x+y>96])

    def test_lighting_is_cardinal_at_each_camera_continuous_between_and_zero_at_back(self):
        direction = lambda a: np.array([np.sin(np.radians(a)),0.,np.cos(np.radians(a))])
        centers = np.array([direction(a) for a in (0,38,-38)])
        np.testing.assert_allclose([camera_weights(c, centers) for c in centers], np.eye(3), atol=1e-12)
        mid, nearby = [camera_weights(direction(a), centers) for a in (19,19.01)]
        self.assertAlmostEqual(mid[0], mid[1], places=9)
        self.assertLess(np.linalg.norm(mid-nearby), .003)
        np.testing.assert_array_equal(camera_weights(direction(180), centers), 0)


if __name__ == "__main__":
    unittest.main()
