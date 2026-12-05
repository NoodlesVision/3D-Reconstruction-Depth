"""Build a continuous textured head from a fresh DA3 RGB triplet."""

import argparse
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from audit_beining_features import orbit_views
from audit_head_fusion import filtered_render, mip_chain, save_panels, screen_surface
from beining_camera_fit import calibrate
from beining_delivery import install_viewer, load
from beining_feature_stereo import apply_surface_fit
from beining_forehead import anchor_frontal_hairline, frontal_hairline_field
from beining_inputs import VIEWS, write_json
from beining_overlap import facial_mask
from beining_photo_binding import bind_photos
from beining_v3_overlay import apply_v3_overlay
from face_refinement_quality import verify_local_geometry
from file_hash import digest
from fuse_head_case9 import frame_mask, reconstruct
from mesh_topology import edge_counts
from texture_head_case9 import (bake, load_camera, project, rasterize, read_mask, read_mesh,
                                smoothstep, write_package)


def fit_ear_rim(mesh, cameras, inputs, ears):
    vertices, faces = mesh["vertices"], mesh["faces"]
    audit = {}
    for view in ("L", "R"):
        if view not in ears or not np.any(ears[view]):
            continue
        camera = cameras[view]
        width, height = camera["frame_size_wh"]
        intrinsics = np.asarray(camera["intrinsics"])
        pose = np.asarray(camera["world_to_camera"])
        ear = cv2.resize(ears[view], (width, height), interpolation=cv2.INTER_NEAREST) > 0
        head = cv2.resize(cv2.imread(str(inputs / f"mask_{view}.png"), 0), (width, height),
                          interpolation=cv2.INTER_NEAREST) > 0
        xy, depth = project(vertices, intrinsics, pose)

        def visibility(pixels, z):
            corners = pixels[faces]
            facing = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]) < 0
            ids, _, _, _, _ = rasterize(pixels.astype(np.float32), faces[facing], width, height, z.astype(np.float32))
            return ids >= 0

        before = visibility(xy, depth)
        ear_y, ear_x = np.nonzero(ear)
        direction = 1. if ear_x.mean() >= np.nonzero(head)[1].mean() else -1.
        axis = np.arange(width) * direction
        rim = np.max(np.where(before, axis, -np.inf), axis=1)
        target = np.max(np.where(ear, axis, -np.inf), axis=1)
        rows = np.isfinite(rim) & np.isfinite(target)
        span = max(6., np.ptp(ear_x))
        delta = np.zeros(height)
        delta[rows] = (target[rows] - rim[rows] + 1.).clip(0, .035 * width)
        delta = gaussian_filter1d(delta, max(3., .085 * np.ptp(ear_y)))
        rim_at_vertex = np.interp(xy[:, 1], np.flatnonzero(rows), rim[rows]) if rows.any() else np.zeros(len(xy))
        strength = 1 - smoothstep(rim_at_vertex - direction * xy[:, 0], 0., 1.45 * span)
        displacement = (direction * strength * np.interp(xy[:, 1], np.arange(height), delta)
                        * depth / intrinsics[0, 0])
        candidate = vertices + displacement[:, None] * pose[0, :3]
        after = visibility(*project(candidate, intrinsics, pose))
        old, new = float(before[ear].mean()), float(after[ear].mean())
        iou = lambda visible: float((visible & head).sum() / (visible | head).sum())
        accepted = new >= old + .015 and iou(after) >= iou(before) - .002
        record = {"projected_ear_coverage_before": old, "projected_ear_coverage_candidate": new,
                  "head_iou_before": iou(before), "head_iou_candidate": iou(after)}
        if accepted:
            check = verify_local_geometry(vertices, candidate, faces, displacement == 0)
            record["geometry_accepted"] = check["accepted"]
            accepted = check["accepted"]
        if accepted:
            vertices = candidate
        record["applied"] = accepted
        audit[view] = record
    mesh["vertices"] = vertices
    return audit


def apply_chin_rim(mesh, displacement, report):
    report["applied"] = False
    if displacement is None:
        return
    candidate = mesh["vertices"] + displacement
    protected = (displacement == 0).all(axis=1)
    checks = verify_local_geometry(mesh["vertices"], candidate, mesh["faces"], protected)
    report["geometry_checks"] = checks
    minimum_cosine = checks["changed_face_normal_cosine"]["min"]
    report["max_normal_rotation_degrees"] = float(np.rad2deg(np.arccos(np.clip(minimum_cosine, -1, 1))))
    report["applied"] = checks["accepted"] and report["max_normal_rotation_degrees"] <= 20
    if report["applied"]:
        mesh["vertices"] = candidate


def build_geometry(inputs, work, face_mesh):
    sources = load(inputs / "sources.json")["views"]
    masks = inputs / "head_rois.json"
    outlines = load(masks)
    photos, raw = inputs / "photos", inputs / "depth"
    inference = load(raw / "report.json")
    for view in VIEWS:
        expected = digest(photos / f"{view}_img_cross.jpg")
        if not (sources[view]["sha256"] == outlines["photo_sha256"][view]
                == inference["views"][view]["source_sha256"] == expected):
            raise ValueError(f"{view}: source, depth and outline refer to different photographs")

    depth, alignment = calibrate(inputs, raw, work / "registered", face_mesh, inspect_features=True)
    surface = work / "surface"
    ears = {view: cv2.imread(str(inputs / f"ears_{view}.png"), cv2.IMREAD_GRAYSCALE)
            for view in VIEWS if (inputs / f"ears_{view}.png").is_file()}
    jaw_masks = {view: facial_mask(inputs, view, sources[view]["sha256"]) for view in VIEWS}
    landmarks = {view: sources[view]["landmarks68_native"] for view in VIEWS}
    reconstruct(depth, masks, surface, 178000, .73, 10, record_support=True,
                refine_crown_edge=True, front_landmarks=landmarks["F"], ear_masks=ears,
                relaxed_jaw=True, jaw_face_masks=jaw_masks, chin_landmarks=landmarks)
    cameras = load(surface / "camera.json")["views"]
    geometry = load(surface / "geometry_report.json")
    with np.load(surface / "mesh.npz", allow_pickle=False) as saved:
        mesh = dict(saved)
    low, high = np.deg2rad(geometry["angular_limits_degrees"])[:, 1]
    elevation = low + (high - low) * (.975 - mesh["uv"][:, 1]) / .95
    faces = mesh["faces"]
    mesh["crown_face_mask"] = ((elevation[faces].mean(axis=1) < -.53)
                               & ~mesh["depth_supported"][faces].all(axis=1))
    geometry["interpolated_crown_faces"] = int(mesh["crown_face_mask"].sum())
    depth = apply_surface_fit(mesh, cameras, sources, photos, depth, work / "fitted", alignment)
    depth = bind_photos(mesh, cameras, sources, photos, depth, work / "projection", alignment)
    geometry["ear_rim_refinement"] = fit_ear_rim(mesh, cameras, inputs, ears)
    apply_chin_rim(mesh, mesh.pop("chin_displacement", None), geometry["chin_rim"])
    np.savez_compressed(surface / "mesh.npz", **mesh)
    write_json(surface / "camera.json", {"views": cameras})
    write_json(surface / "geometry_report.json", geometry)
    write_json(surface / "alignment_report.json", alignment)
    return surface, depth


def refine_frontal_texture(inputs, depth, out, photo_sources=None):
    hair_path = inputs / "hair_F.png"
    if not hair_path.is_file():
        return
    source = load(inputs / "sources.json")["views"]["F"]
    if digest(hair_path) != source["hair_mask_sha256"]:
        raise ValueError("Frontal hair mask belongs to a different source photograph")
    with np.load(out / "mesh.npz", allow_pickle=False) as saved:
        mesh = dict(saved)
    polygons = read_mask(inputs / "head_rois.json")
    front, record = load_camera("F", depth, inputs / "photos", polygons, mesh["vertices"].astype(np.float32), mesh["faces"])
    camera = load(out / "camera.json")["views"]["F"]
    if (record["photo_sha256"] != source["sha256"]
            or not np.allclose(front.world_to_camera, camera["world_to_camera"])
            or not np.allclose(front.intrinsics, camera["intrinsics"])):
        raise ValueError("Frontal hair projection differs from the atlas camera")
    transform = np.linalg.inv(front.frame_to_native)
    landmarks = np.asarray(source["landmarks68_native"]) @ transform[:2, :2].T + transform[:2, 2]
    hair = frame_mask(cv2.imread(str(hair_path), cv2.IMREAD_GRAYSCALE), np.asarray(source["native_wh"]),
                      front.depth.shape[::-1], transform)
    field = frontal_hairline_field(hair, landmarks)
    texture_path = out / "face_texture.png"
    with Image.open(texture_path) as image:
        atlas = np.asarray(image.convert("RGB"))
    updated, anchored, audit = anchor_frontal_hairline(atlas, mesh, front, field)
    report = load(out / "texture_report.json")
    report["frontal_hairline"] = dict(audit, source="F", photo_sha256=record["photo_sha256"])
    if audit["applied"]:
        if photo_sources is not None:
            photo_sources[anchored] = 0
        Image.fromarray(updated).save(texture_path, compress_level=3)
        preview_path = out / "texture_sources.jpg"
        with Image.open(preview_path) as image:
            preview = np.asarray(image.convert("RGB")).copy()
        direct = cv2.resize(anchored.astype(np.uint8), preview.shape[1::-1], interpolation=cv2.INTER_NEAREST_EXACT) > 0
        preview[direct] = report["source_preview_rgb"]["F"]
        Image.fromarray(preview).save(preview_path, quality=92)
        write_package(out, name="face", texture_name="face_texture.png")
    write_json(out / "texture_report.json", report)


def bake_surface(inputs, surface, depth, out, *, v3_helper=None):
    # Crop empty UV margins before computing source-derived sampling density.
    with np.load(surface / "mesh.npz", allow_pickle=False) as saved:
        mesh = dict(saved)
    uv = mesh["uv"]
    mesh["uv"] = (uv - uv.min(0)) / np.ptp(uv, axis=0)
    np.savez_compressed(out / "mesh.npz", **mesh)
    print("Baking the continuous head chart from the three original photos", flush=True)
    with np.load(surface / "measured_jaw.npz", allow_pickle=False) as masks:
        measured_jaw = dict(masks)
    sources = load(inputs / "sources.json")["views"]
    face_masks = [facial_mask(inputs, view, sources[view]["sha256"]) for view in VIEWS]
    args = argparse.Namespace(mesh=out / "mesh.npz", inference=depth, images=inputs / "photos",
                              masks=inputs / "head_rois.json", native_density=True, gutter=14,
                              graphcut_seams=True, seam_leveling=True, strict_depth=.04,
                              relaxed_depth=.105, complete_chart=True, mask_extensions=measured_jaw,
                              face_masks=face_masks)
    photo_sources = bake(args, out, keep_photo_sources=v3_helper is not None)
    texture = load(out / "texture_report.json")
    inset = texture["gutter_texels"] / np.asarray(texture["atlas_wh"])
    mesh["uv"] = mesh["uv"] * (1 - 2 * inset) + inset
    np.savez_compressed(out / "mesh.npz", **mesh)
    for name in ("camera.json", "geometry_report.json", "alignment_report.json"):
        shutil.copyfile(surface / name, out / name)
    shutil.copyfile(depth / "report.json", out / "depth_report.json")
    refine_frontal_texture(inputs, depth, out, photo_sources)
    if v3_helper is not None:
        apply_v3_overlay(args, out, photo_sources, v3_helper)


def geometry_metrics(vertices, faces):
    triangles = vertices[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    area = np.linalg.norm(cross, axis=1)
    _, edges, inverse, count, winding = edge_counts(faces)
    graph = coo_matrix((np.ones(len(edges), bool), tuple(edges.T)), shape=(len(vertices), len(vertices)))
    components = connected_components(graph, directed=False, return_labels=False)
    rim = edges[count == 1]
    rim_graph = coo_matrix((np.ones(len(rim), bool), tuple(rim.T)), shape=graph.shape)
    rim_labels = connected_components(rim_graph, directed=False)[1]
    ordered = np.argsort(inverse, kind="stable")
    starts = np.r_[0, np.cumsum(count[:-1])][count == 2]
    first, second = ordered[starts] // 3, ordered[starts + 1] // 3
    normals = cross / np.maximum(area[:, None], 1e-12)
    angles = np.degrees(np.arccos(np.einsum("ij,ij->i", normals[first], normals[second]).clip(-1, 1)))
    return {
        "vertices": len(vertices), "triangles": len(faces), "connected_components": int(components),
        "open_boundary_edges": len(rim), "open_boundary_components": len(np.unique(rim_labels[rim])),
        "nonmanifold_edges": int((count > 2).sum()),
        "inconsistent_winding_edges": int(((count == 2) & (winding != 0)).sum()),
        "degenerate_triangles": int((~np.isfinite(area) | (area <= 0)).sum()),
        "neighbor_normal_angle_p95_degrees": float(np.quantile(angles, .95)),
    }


def capture_metrics(inputs, mesh, records, sources, atlas=None):
    panels, results = [], {}
    wh = np.array(atlas.shape[1::-1] if atlas is not None else [1, 1])
    levels = mip_chain(atlas) if atlas is not None else None
    for view in VIEWS:
        record = records[view]
        size = record["frame_size_wh"]
        ids, xy, _, _ = screen_surface(*mesh, wh, record, size, front_only=True)
        visible = ids >= 0
        regions = {}
        for region, prefix in (("head", "mask"), ("face", "face_mask"), ("hair", "hair"), ("ear", "ears")):
            mask = cv2.imread(str(inputs / f"{prefix}_{view}.png"), cv2.IMREAD_GRAYSCALE)
            if mask is not None:
                regions[region] = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST) > 0
        frame = np.asarray(record["frame_from_native"])
        brow = np.asarray(sources[view]["landmarks68_native"])[17:27]
        brow_height = np.median(brow @ frame[1, :2] + frame[1, 2])
        regions["forehead"] = regions["face"] & (np.arange(size[1])[:, None] < brow_height)
        if "ear" in regions:
            regions["forehead"] &= ~regions["ear"]
        measures = {f"{region}_coverage": float(visible[mask].mean())
                    for region, mask in regions.items() if mask.any()}
        head = regions["head"]
        measures["head_iou"] = float((head & visible).sum() / (head | visible).sum())
        if levels is not None:
            with Image.open(inputs / "photos" / f"{view}_img_cross.jpg") as im:
                photo = cv2.resize(np.asarray(im.convert("RGB")), size, interpolation=cv2.INTER_AREA)
            rendered = filtered_render(levels, xy, visible, charts=visible)
            overlap = regions["face"] & visible
            measures["rgb_mae_on_visible_face"] = float(
                np.abs(photo[overlap].astype(np.int16) - rendered[overlap]).mean())
            overlay = photo.copy()
            overlay[visible] = cv2.addWeighted(photo, .5, rendered, .5, 0)[visible]
            x, y, w, h = cv2.boundingRect((visible | head).astype(np.uint8))
            crop = np.s_[max(0, y - 10):y + h + 10, max(0, x - 10):x + w + 10]
            panels.append((view, [photo[crop], rendered[crop], overlay[crop]]))
        results[view] = measures
    return results, panels, levels


def finish_delivery(inputs, out, reference=None):
    mesh = read_mesh(out / "mesh.npz")
    vertices, faces, uv, uv_faces = mesh
    texture = load(out / "texture_report.json")
    geometry = geometry_metrics(vertices, faces)
    if (not 150000 <= len(vertices) <= 200000 or geometry["connected_components"] != 1
            or geometry["open_boundary_components"] != 1
            or geometry["nonmanifold_edges"] or geometry["inconsistent_winding_edges"]
            or geometry["degenerate_triangles"] or not np.array_equal(faces, uv_faces)
            or texture["atlas_interior_overlap_samples"]):
        raise ValueError("The continuous chart failed the mesh or UV checks")
    sources = load(inputs / "sources.json")["views"]
    cameras = load(out / "camera.json")["views"]
    with Image.open(out / "face_texture.png") as image:
        atlas = np.asarray(image.convert("RGB"))
    if list(atlas.shape[1::-1]) != texture["atlas_wh"]:
        raise ValueError("Atlas dimensions differ from the bake report")
    views, panels, levels = capture_metrics(inputs, mesh, cameras, sources, atlas)
    save_panels(panels, out / "capture_comparison.png", ("Cross photo", "Continuous head", "50% overlay"))
    crown = orbit_views(out)["Crown"]
    ids, xy, _, _ = screen_surface(*mesh, atlas.shape[1::-1], crown, crown["frame_size_wh"], front_only=True)
    visible = ids >= 0
    x, y, w, h = cv2.boundingRect(visible.astype(np.uint8))
    top = filtered_render(levels, xy, visible, charts=visible)
    Image.fromarray(top[max(0, y - 18):y + h + 18, max(0, x - 18):x + w + 18]).save(
        out / "crown_view.jpg", quality=94)

    members = ("face.obj", "face.mtl", "face_texture.png")
    with ZipFile(out / "face_textured.zip") as archive:
        if archive.testzip() or tuple(archive.namelist()) != members:
            raise ValueError("The face ZIP is incomplete")
    quality = {
        "case": inputs.name, **geometry, "uv_charts": 1, "atlas_wh": texture["atlas_wh"],
        "atlas_interior_overlap_samples": texture["atlas_interior_overlap_samples"],
        "photographic_projection_fraction": texture["photographic_projection_fraction"],
        "extrapolated_chart_texels": texture["extrapolated_chart_texels"],
        "source_package_sha256": {name: digest(out / name) for name in members},
        "views": views,
    }
    if reference is not None:
        depths = load(reference / "depth_report.json")["views"]
        if any(depths[view]["source_sha256"] != sources[view]["sha256"] for view in VIEWS):
            raise ValueError("Comparison must use the same three original photographs")
        prior = read_mesh(reference / "mesh.npz")
        comparison, _, _ = capture_metrics(inputs, prior, load(reference / "camera.json")["views"], sources)
        quality["previous_poisson"] = {**geometry_metrics(*prior[:2]), "views": comparison}
    write_json(out / "quality.json", quality)
    install_viewer(inputs, out, sources)
    viewer = out / "viewer.html"
    page = viewer.read_text(encoding="utf-8")
    page = page.replace("头部重建 · 平滑轮廓版", "头部重建 · 连续 UV")
    for original, replacement in (("head_textured.zip", "face_textured.zip"), ("head.obj", "face.obj"),
                                  ("head.mtl", "face.mtl"), ("head.png", "face_texture.png")):
        page = page.replace(original, replacement)
    page = page.replace('<li><a href="./rim_comparison.jpg">顶部和下颌修整前后</a></li>',
                        '<li><a href="./face_texture.png" target="_blank" rel="noopener">连续 UV 展开图</a></li>'
                        '<li><a href="./texture_sources.jpg">纹理来源图</a>'
                        '（蓝色正照，橙色左照，绿色右照，灰色缺少直接采样，深灰为 UV 外）</li>')
    page = page.replace("查看本组覆盖率和原照误差", "查看头部覆盖率和网格统计")
    viewer.write_text(page, encoding="utf-8")
    print(f"Verified case {inputs.name}: {len(vertices):,} vertices, {len(faces):,} triangles, "
          f"{texture['atlas_wh']} single-chart atlas", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="Prepared case with three joint DA3 depth maps")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--face-mesh", type=Path)
    parser.add_argument("--reference", type=Path, help="Optional prior Poisson result of the same input triplet")
    installed_helper = Path(__file__).resolve().parents[1] / "build" / "sdk190-v3" / "sdk190_v3_overlay"
    parser.add_argument("--sdk190-v3-helper", type=Path, default=installed_helper,
                        help="Path to the compiled SDK190 V3 overlay helper")
    args = parser.parse_args()
    inputs = args.inputs.resolve(strict=True)
    output = args.output.absolute()
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(inputs):
        parser.error("Choose a new output directory outside the prepared captures")
    v3_helper = args.sdk190_v3_helper.resolve()
    if not v3_helper.is_file() or not os.access(v3_helper, os.X_OK):
        parser.error("Build the SDK190 V3 helper as described in docs/continuous-uv.md "
                     "or provide its executable with --sdk190-v3-helper")
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    with TemporaryDirectory(dir=output.parent, prefix=".beining-complete-") as temporary:
        work = Path(temporary)
        out = work / "result"
        out.mkdir()
        surface, depth = build_geometry(inputs, work, args.face_mesh)
        bake_surface(inputs, surface, depth, out, v3_helper=v3_helper)
        finish_delivery(inputs, out, args.reference)
        out.rename(output)
    print(output / "viewer.html", flush=True)


if __name__ == "__main__":
    main()
