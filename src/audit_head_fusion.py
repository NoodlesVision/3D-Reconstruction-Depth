"""Compare two texture bakes on the same head, including a marked orbit-view surface."""

import argparse
import filecmp
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from anchor_front_head_texture import FRONT_REVIEW
from texture_head_case9 import VIEWS, project, rasterize, read_mask, read_mesh, sample_rgb


def mip_chain(image):
    levels = [image]
    while min(levels[-1].shape[:2]) > 64:
        h, w = levels[-1].shape[:2]
        levels.append(cv2.resize(levels[-1], ((w + 1) // 2, (h + 1) // 2), interpolation=cv2.INTER_AREA))
    return levels


def filtered_render(levels, pixels, visible, charts=None):
    """Use the local pixel footprint for both the UV render and the photographic reference."""
    dx, dy = np.gradient(pixels, axis=(1, 0))
    if charts is not None:
        # A screen neighbour on a different UV island is not a GPU derivative
        # on this triangle. Use the same-chart, one-sided footprint at the rim.
        for axis, gradient in ((1, dx), (0, dy)):
            coords, ids, target = (np.swapaxes(a, 0, axis) for a in (pixels, charts, gradient))
            right = np.zeros_like(ids, bool)
            right[:-1] = ids[:-1] == ids[1:]
            left = np.zeros_like(ids, bool)
            left[1:] = right[:-1]
            diff = coords[1:]-coords[:-1]
            one = (right & ~left)[:-1]
            target[:-1][one] = diff[one]
            one = (left & ~right)[1:]
            target[1:][one] = diff[one]
            target[~(left | right)] = 0
    footprint = np.maximum(np.linalg.norm(dx, axis=2), np.linalg.norm(dy, axis=2))
    lod = np.clip(np.log2(np.maximum(footprint[visible], 1)), 0, len(levels) - 1)
    sample = np.zeros((len(lod), 3), np.float32)
    xy = pixels[visible]
    for level, image in enumerate(levels):
        weight = np.maximum(1 - np.abs(lod - level), 0)
        use = weight > 0
        if use.any():
            ratio = np.array(image.shape[1::-1]) / levels[0].shape[1::-1]
            sample[use] += weight[use, None] * sample_rgb(image, (xy[use] + .5) * ratio - .5)
    canvas = np.full((*visible.shape, 3), 34, np.uint8)
    canvas[visible] = np.rint(sample).clip(0, 255).astype(np.uint8)
    return canvas


def screen_surface(vertices, faces, uv, uv_faces, wh, camera, size, *, front_only=False):
    p, z = project(vertices, np.asarray(camera["intrinsics"]), np.asarray(camera["world_to_camera"]))
    if front_only:
        corners = p[faces]
        facing = np.flatnonzero(np.cross(corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0]) < 0)
    ids, a, b, depth, _ = rasterize(p.astype(np.float32), faces[facing] if front_only else faces, *size, z.astype(np.float32))
    visible = ids >= 0
    if front_only:
        ids[visible] = facing[ids[visible]]
    bary = np.column_stack((a[visible], b[visible], 1 - a[visible] - b[visible]))
    tex = np.einsum("ni,nij->nj", bary, uv[uv_faces[ids[visible]]])
    xy = np.zeros((*ids.shape, 2), np.float32)
    xy[visible] = (tex * [1, -1] + [0, 1]) * wh - .5
    world = np.einsum("ni,nij->nj", bary, vertices[faces[ids[visible]]])
    return ids, xy, world, depth


def mean_abs(value, mask):
    return float(np.abs(value[mask]).mean())


def compare(photo, renders, mask):
    photo = photo.astype(np.float32)
    if not mask.any():
        raise ValueError("The fixed review region has no visible pixels")
    metrics = {"pixels": int(mask.sum()), "rgb_mae": [], "band_residual": [], "detail_correlation": []}
    blur = lambda im, sigma: cv2.GaussianBlur(im, (0, 0), sigma)
    detail = (blur(photo, .8) - blur(photo, 2.5))[mask]
    for image in renders:
        image = image.astype(np.float32)
        error = image - photo
        metrics["rgb_mae"].append(mean_abs(error, mask))
        metrics["band_residual"].append(mean_abs(blur(error, 2) - blur(error, 16), mask))
        measured = (blur(image, .8) - blur(image, 2.5))[mask]
        correlation = np.corrcoef(detail.ravel(), measured.ravel())[0, 1]
        if not np.isfinite(correlation):
            raise ValueError("Reference region has no measurable detail")
        metrics["detail_correlation"].append(float(correlation))
    return metrics


def transition_check(photo, renders, labels, region):
    values = [[], []]
    for axis in (0, 1):
        labels_y = np.swapaxes(labels, axis, 0)
        mask_y = np.swapaxes(region, axis, 0)
        a, b = labels_y[:-1], labels_y[1:]
        boundary = (a != b) & (a > 0) & (b > 0) & mask_y[:-1] & mask_y[1:]
        for out, image in zip(values, renders):
            residual = np.swapaxes(image.astype(np.float32) - photo, axis, 0)
            out.append(np.abs(residual[1:][boundary] - residual[:-1][boundary]).mean(axis=1))
    samples = [np.concatenate(v) for v in values]
    return {"pixel_pairs": len(samples[0]),
            "gradient_error_p90": [float(np.percentile(v, 90)) for v in samples] if len(samples[0]) else None}


def save_panels(panels, path, labels=("V4", "V5", "Photo reference")):
    pw = 320
    heights = [round(row[0].shape[0] * pw / row[0].shape[1]) for _, row in panels]
    contact = Image.new("RGB", (pw * len(labels), sum(h + 24 for h in heights)), (31, 39, 47))
    draw = ImageDraw.Draw(contact)
    yy = 0
    for (view, row), ph in zip(panels, heights):
        for i, (name, image) in enumerate(zip(labels, row)):
            draw.text((i * pw + 5, yy + 5), f"{view} / {name}", fill="white")
            contact.paste(Image.fromarray(image).resize((pw, ph), Image.Resampling.LANCZOS), (i * pw, yy + 24))
        yy += 24 + ph
    contact.save(path)


def audit(base, candidate, photos, masks, review, output, metadata=None, labels=("V4", "V5", "Photo reference"),
          appearance=None):
    if not all(filecmp.cmp(base / file, candidate / file, shallow=False) for file in ("mesh.npz", "camera.json")):
        raise ValueError("This comparison requires identical geometry, UVs and cameras")
    meta = json.loads((metadata or base / "texture_report.json").read_text())
    cams = json.loads((base / "camera.json").read_text())["views"]
    outline_wh, outlines = read_mask(masks)
    shot = json.loads(review.read_text())
    vertices, faces, uv, uv_faces = read_mesh(base / "mesh.npz")
    wh = np.array(meta["atlas_wh"])
    margin = meta["gutter_texels"] / wh
    uv = uv * (1 - 2 * margin) + margin
    atlases = []
    for directory in (base, candidate):
        with Image.open(directory / "head.png") as original:
            if tuple(wh) != original.size:
                raise ValueError("Comparison requires the same atlas size and UV layout")
            atlases.append(mip_chain(np.array(original.convert("RGB"))))
    with Image.open(candidate / "detail_source.png") as label:
        owners = np.asarray(label)
    with Image.open(candidate / "owner_control.png") as control:
        planned = np.asarray(control)
    report, panels, capture_panels = {}, [], []
    for view in ("marked", *VIEWS):
        if view == "marked":
            w, h = shot["width"], shot["height"]
            k, pose = shot["intrinsics"], shot["world_to_camera"]
            source = shot["reference_view"]
        else:
            w, h = cams[view]["frame_size_wh"]
            k, pose = cams[view]["intrinsics"], cams[view]["world_to_camera"]
            source = view
        ids, xy, world, _ = screen_surface(vertices, faces, uv, uv_faces, wh,
                                           {"intrinsics": k, "world_to_camera": pose}, (w, h))
        visible = ids >= 0
        images = [filtered_render(chain, xy, visible) for chain in atlases]
        if appearance is not None:
            images[1] = appearance(view, xy, visible, images[1])
        tx, ty = np.rint(xy[visible]).astype(int).T
        source_map = np.zeros((h, w), np.uint8)
        source_map[visible] = owners[ty, tx]
        px, py = ((xy[visible] + .5) * np.array(planned.shape[1::-1]) / wh).astype(int).T
        planned_map = np.zeros_like(source_map)
        planned_map[visible] = planned[py, px]
        record = cams[source]
        frame_xy, source_z = project(world, np.asarray(record["intrinsics"]), np.asarray(record["world_to_camera"]))
        native = np.linalg.inv(record["frame_from_native"])
        xy[visible] = frame_xy @ native[:2, :2].T + native[:2, 2]
        with Image.open(photos / f"{source}_img_cross.jpg") as original:
            photo = filtered_render(mip_chain(np.array(original.convert("RGB"))), xy, visible)
        if view == "marked":
            sp, sz = project(vertices, np.asarray(record["intrinsics"]), np.asarray(record["world_to_camera"]))
            _, _, _, source_depth, _ = rasterize(sp.astype(np.float32), faces, *record["frame_size_wh"], sz)
            fx, fy = np.rint(frame_xy).astype(int).T
            inside = (fx >= 0) & (fx < source_depth.shape[1]) & (fy >= 0) & (fy < source_depth.shape[0])
            supported = inside.copy()
            supported[inside] &= np.abs(source_depth[fy[inside], fx[inside]] - source_z[inside]) < .012
            valid = np.zeros_like(visible)
            valid[visible] = supported
            photo[~valid] = 34
            mask = cv2.fillPoly(np.zeros_like(ids, dtype=np.uint8), [np.array(shot["roi_xy"], np.int32)], 1) > 0
            if not valid[mask].all():
                raise ValueError("Marked patch is not fully visible in its photographic reference")
            beyond = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
            regions = {"user_marked_cheek": mask,
                       "surrounding_15px": (beyond > 0) & (beyond <= 15) & valid}
            target = mask
        else:
            c = cams["F"]
            fp, _ = project(world, np.array(c["intrinsics"]), np.array(c["world_to_camera"]))
            fn = np.linalg.inv(c["frame_from_native"])
            ref = ((fp @ fn[:2, :2].T + fn[:2, 2]) + .5) * [600 / c["native_size_wh"][0],
                                                              900 / c["native_size_wh"][1]] - .5
            box = FRONT_REVIEW["cheeks"][1 if view == "L" else 0]
            target = np.zeros_like(visible)
            target[visible] = np.all((ref >= box[:2]) & (ref <= box[2:]), axis=1)
            native_outline = (outlines[view] + .5) * np.asarray(record["native_size_wh"]) / outline_wh - .5
            transform = np.asarray(record["frame_from_native"])
            contour = native_outline @ transform[:2, :2].T + transform[:2, 2]
            head = cv2.fillPoly(np.zeros_like(ids, dtype=np.uint8),
                                [np.rint(contour * 16).astype(np.int32)], 1, shift=4) > 0
            target &= head
            regions = {"head": visible & head, "near_cheek": target}
            xx, yy, ww, hh = cv2.boundingRect(regions["head"].astype(np.uint8))
            crop = np.s_[max(0, yy - 8):yy + hh + 8, max(0, xx - 8):xx + ww + 8]
            capture_panels.append((view, [image[crop] for image in (*images, photo)]))
        report[view] = {name: compare(photo, images, mask) for name, mask in regions.items()}
        report[view]["planned_source_boundaries"] = transition_check(
            photo, images, planned_map, regions["head"] if view != "marked" else target
        )
        vals, counts = np.unique(source_map[target], return_counts=True)
        report[view]["native_detail_source_counts_in_crop"] = dict(zip(vals.tolist(), counts.tolist()))
        if view in ("marked", "L"):
            if view == "marked":
                cut = np.s_[:, :]
            else:
                xx, yy, ww, hh = cv2.boundingRect(target.astype(np.uint8))
                cut = np.s_[max(0, yy - 52):min(h, yy + hh + 54), max(0, xx - 58):min(w, xx + ww + 60)]
            samples = [image[cut] for image in (images[0], images[1], photo)]
            if view == "marked":
                marked = samples[0].copy()
                cv2.polylines(marked, [np.asarray(shot["roi_xy"], dtype=np.int32)], True,
                              (235, 100, 54), 1, lineType=cv2.LINE_AA)
                panels.append(("Screenshot angle", [marked, *samples[1:]]))
                xx, yy, ww, hh = cv2.boundingRect(target.astype(np.uint8))
                pad = (hh - ww) // 2 + 5
                zoom = np.s_[max(0, yy - 8):yy + hh + 8, max(0, xx - pad):xx + ww + pad]
                panels.append(("Marked cheek", [image[zoom] for image in samples]))
            else:
                panels.append(("Left cheek", samples))
    output.mkdir(exist_ok=True)
    (output / "seam_comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    save_panels(panels, output / "seam_comparison.png", labels)
    save_panels(capture_panels, output / "capture_comparison.png", labels)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "candidate", "photos", "masks", "review", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(3)
    audit(args.base, args.candidate, args.photos, args.masks, args.review, args.output)
