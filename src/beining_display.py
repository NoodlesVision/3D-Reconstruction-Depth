"""Build a separate Beining display mesh with intact photographed eyelids and nose."""

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from anchor_front_head_texture import remap_field, screen_colors
from beining_camera_fit import local_observations
from beining_display_crown import display_crown
from beining_inputs import VIEWS, write_json
from beining_overlap import bake_overlap, feature_support, material_plan
from beining_exposure import fit_exposure
from file_hash import digest
from harmonize_head_texture import surface_samples
from texture_head_case9 import (UNOBSERVED, load_camera, primary_normals, project, rasterize, read_mask, read_mesh,
                                sample_rgb, smoothstep, write_obj, write_package)


def feature_field(points, projected, shape):
    eye = np.mean([np.linalg.norm(points[j]-points[j+3]) for j in (36, 42)])
    if not np.isfinite(eye) or eye < 5:
        raise ValueError("No reliable frontal eye span")
    field = np.zeros(shape, np.float32)
    for name, ids in (("R", list(range(36, 42))), ("L", list(range(42, 48))), ("nose", list(range(27, 36)))):
        traces = [points[ids]]
        for side, mapped in projected.items():
            if name in (side, "nose"):
                p = mapped[ids]
                good = np.isfinite(p).all(axis=1) & (np.linalg.norm(p-points[ids], axis=1) < .65*eye)
                traces.append(p[good])
        contour = cv2.convexHull(np.rint(np.vstack(traces)*16).astype(np.int32))
        outside = cv2.fillConvexPoly(np.ones(shape, np.uint8), contour, 0, shift=4)
        distance = cv2.distanceTransform(outside, cv2.DIST_L2, 5)
        field = np.maximum(field, 1-smoothstep(distance, .20*eye, .57*eye))
    return field


def reproject_features(vertices, faces, cameras, sources):
    positions = {}
    for v in VIEWS:
        c = cameras[v]
        a = np.asarray(c["frame_from_native"])
        positions[v] = np.asarray(sources[v]["landmarks68_native"]) @ a[:2, :2].T + a[:2, 2]
    front = cameras["F"]
    kf, ef = np.array(front["intrinsics"]), np.array(front["world_to_camera"])
    mapped = {}
    for v in ("L", "R"):
        c = cameras[v]
        k, e = np.array(c["intrinsics"]), np.array(c["world_to_camera"])
        p, z = project(vertices, k, e)
        ids, a, b, _, _ = rasterize(p.astype(np.float32), faces, *c["frame_size_wh"], z.astype(np.float32))
        x, y = np.rint(positions[v]).astype(int).T
        inside = (x >= 0) & (x < ids.shape[1]) & (y >= 0) & (y < ids.shape[0])
        x, y = x.clip(0, ids.shape[1]-1), y.clip(0, ids.shape[0]-1)
        valid = inside & (ids[y, x] >= 0)
        x, y = x[valid], y[valid]
        weights = np.column_stack((a[y, x], b[y, x], 1-a[y, x]-b[y, x]))
        xyz = np.einsum("ni,nij->nj", weights, vertices[faces[ids[y, x]]])
        mapped[v] = np.full((68, 2), np.nan)
        mapped[v][valid] = project(xyz, kf, ef)[0]
    return positions["F"], mapped


def protect_features(atlas, provenance, vertices, faces, uv, uv_faces, crown, camera, field, eye_span):
    normals = primary_normals(vertices, faces)
    height, width = field.shape
    base, valid = screen_colors(atlas, camera, uv, uv_faces)
    photo = cv2.resize(camera.photo, (width, height), interpolation=cv2.INTER_AREA).astype(np.float32)
    difference = np.clip(base.astype(np.float32)-photo, -32, 32)*valid[..., None]
    sigma = max(3., .29*eye_span)
    weights = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), sigma)
    tone = cv2.GaussianBlur(difference, (0, 0), sigma)/np.maximum(.001, weights[..., None])
    tone = .80*np.clip(tone, -8, 8)

    def support(xyz, directions):
        xy, z = project(xyz, camera.intrinsics, camera.world_to_camera)
        x, y = np.rint(xy).astype(int).T
        inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        x, y = x.clip(0, width-1), y.clip(0, height-1)
        visible = inside & (z > 0) & (camera.mask_distance[y, x] >= 3)
        visible &= np.isfinite(camera.mesh_depth[y, x]) & (z <= camera.mesh_depth[y, x] + .003*z)
        visible &= (camera.depth[y, x] > 0) & (np.abs(z-camera.depth[y, x]) <= .065*camera.depth[y, x])
        center = -camera.world_to_camera[:3, 3] @ camera.world_to_camera[:3, :3]
        ray = center-xyz
        cosine = np.einsum("ij,ij->i", ray, directions)/np.maximum(1e-8, np.linalg.norm(ray, axis=1))
        return xy, visible*remap_field(field, xy)*smoothstep(cosine, .025, .18)

    _, weight = support(vertices, normals)
    affected = ~crown & np.any(weight[faces] > 0, axis=1)
    if not affected.any():
        raise ValueError("No visible photographed surface at the detected eyelids/nose")
    wh = np.array(atlas.shape[1::-1])
    xy = ((uv*[1, -1]+[0, 1])*wh-.5).astype(np.float32)
    sub_uv = uv_faces[affected]
    bounds = xy[np.unique(sub_uv)]
    lo = np.maximum(0, np.floor(bounds.min(0)).astype(int))
    hi = np.minimum(wh, np.ceil(bounds.max(0)).astype(int)+1)
    ids, a, b, _, overlap = rasterize(xy-lo, sub_uv, *(hi-lo), np.empty(0, np.float32))
    if overlap:
        raise ValueError("Overlapping UV interiors in the feature patch")
    complete = changed = 0
    for top in range(0, len(ids), 80):
        sl = slice(top, top+80)
        active = ids[sl] >= 0
        if not active.any():
            continue
        points, directions = surface_samples(ids[sl], a[sl], b[sl], active, vertices, faces[affected], normals)
        frame, weight = support(points, directions)
        y, x = np.nonzero(active)
        use = weight > 0
        if not use.any():
            continue
        y, x = y[use]+lo[1]+top, x[use]+lo[0]
        native = frame[use] @ camera.frame_to_native[:2, :2].T + camera.frame_to_native[:2, 2]
        rgb = sample_rgb(camera.photo, native)+remap_field(tone, frame[use])
        alpha = weight[use, None]
        old = atlas[y, x]
        new = np.rint(old+alpha*(rgb-old)).clip(0, 255).astype(np.uint8)
        atlas[y, x] = new
        provenance[y, x] = np.where(alpha[:, 0] >= .999, 1, 4)
        complete += int((alpha >= .999).sum())
        changed += int(np.any(old != new, axis=1).sum())
    return {"full_front_texels": complete, "changed_texels": changed,
            "method": "one native F sample across each visible eye and nose; only broad V5 exposure retained; feather outside the feature",
            "exposure_blur_sigma_frame_px": float(sigma), "maximum_exposure_change_0_255": 6.4}


def display_geometry(mesh, depth, camera, geom, sources, atlas, native_uv, *, trim_top):
    if "depth_supported" not in mesh or mesh["crown_face_mask"].any():
        raise ValueError("Display refinement requires a photographic base built with --open-top")
    vertices, faces, uv = (mesh[k] for k in ("vertices", "faces", "uv"))
    if "uv_faces" in mesh and not np.array_equal(mesh["uv_faces"], faces):
        raise ValueError("Expected the original angular body chart")
    if not trim_top:
        return mesh, {"status": "original_edge", "added_triangles": 0}
    landmarks = local_observations(depth/"F.npz", sources["F"], list(range(17, 48)))[0]
    keep, body = np.unique(faces, return_inverse=True)
    measured = {"vertices": vertices[keep], "faces": body.reshape(-1, 3).astype(np.int32),
                "uv": uv[keep], "depth_supported": mesh["depth_supported"][keep]}
    samples = sample_rgb(atlas, (native_uv[keep]*[1, -1]+[0, 1])*atlas.shape[1::-1]-.5)
    supported = np.max(np.abs(samples-UNOBSERVED), axis=1) > 4
    return display_crown(measured, camera["F"], geom["pivot_in_front_camera"], landmarks, supported,
                         (geom["angular_grid_wh"], geom["angular_limits_degrees"]), open_top=True)


def refine(model, inputs, output, *, trim_top=False):
    if (output.exists() or output.is_symlink() or output.resolve().is_relative_to(model.resolve())
            or inputs.name != model.name or not inputs.name.isascii() or not inputs.name.isdecimal()):
        raise ValueError("Expected a matching eligible case and an unused display output outside the original model")
    load = lambda name: json.loads((model/name).read_text())
    geom, fusion, texture = (load(k+"_report.json") for k in ("geometry", "fusion", "texture"))
    if "display_refinement" in geom:
        raise ValueError("Expected the original photographic bake, not a finished display model")
    camera = load("camera.json")["views"]
    sources = load("sources.json")["views"]
    depth = model/"depth" if (model/"depth").is_dir() else inputs/"depth"
    for v in VIEWS:
        if digest(inputs/"photos"/f"{v}_img_cross.jpg") != sources[v]["sha256"] or sources[v]["sha256"] != fusion["source_sha256"][v]:
            raise ValueError(f"{v}: source photograph does not match the bake")
    vv, ff, uv, uf = read_mesh(model/"mesh.npz")
    with np.load(model/"mesh.npz", allow_pickle=False) as archive:
        mesh = dict(archive)
    front, _ = load_camera("F", depth, inputs/"photos", read_mask(inputs/"head_rois.json"), vv, ff)
    fp, projected = reproject_features(vv, ff, camera, sources)
    field = feature_field(fp, projected, front.depth.shape)
    with Image.open(model/"head.png") as original, Image.open(model/"detail_source.png") as tags:
        atlas, provenance = np.array(original.convert("RGB")), np.array(tags)
    inset = texture["gutter_texels"]/np.array(atlas.shape[1::-1])
    native_uv = uv*(1-2*inset)+inset
    span = np.mean([np.linalg.norm(fp[j]-fp[j+3]) for j in (36, 42)])
    feature = protect_features(atlas, provenance, vv, ff, native_uv, uf, mesh["crown_face_mask"], front, field, span)
    if not feature["full_front_texels"]:
        raise ValueError("Feature refinement has no fully observed native detail")
    fit = load("alignment_report.json").get("photometric_surface_fit", {})
    detail = {"features": feature, "joint_photo_geometry_applied": fit.get("applied", False)}
    if detail["joint_photo_geometry_applied"]:
        geom["nose_correction"] = True
    mesh, audit = display_geometry(mesh, depth, camera, geom, sources, atlas, native_uv, trim_top=trim_top)
    detail["previous_crown"] = geom["crown_repair"]
    geom["crown_repair"] = audit
    repaired_mesh = dict(mesh, uv=mesh["uv"]*(1-2*inset)+inset)
    geometry, surface = mesh["vertices"], mesh["faces"]
    q, z = project(geometry, front.intrinsics, front.world_to_camera)
    front.mesh_faces, front.mesh_a, front.mesh_b, front.mesh_depth, _ = rasterize(
        q.astype(np.float32), surface, *front.depth.shape[::-1], z.astype(np.float32))
    cameras = [front]
    for view in VIEWS[1:]:
        cam, binding = load_camera(view, depth, inputs/"photos", read_mask(inputs/"head_rois.json"), geometry, surface)
        if binding["photo_sha256"] != sources[view]["sha256"]:
            raise ValueError(f"{view}: overlap material is bound to the wrong photograph")
        cameras.append(cam)
    with Image.open(model/"owner_control.png") as control:
        planned = np.array(control)
    regions = feature_support(fp, projected, front.depth.shape)
    checks = load("alignment_report.json").get("photographic_projector_check",{})
    unresolved = [r["baseline_median_p90_px"][0] for r in checks.values()
                  if not r["applied"] and "baseline_median_p90_px" in r]
    static_only = bool(unresolved and max(unresolved)>.011*max(front.depth.shape))
    plan = material_plan(atlas, provenance, planned, repaired_mesh, cameras, inputs, sources, field, regions, static_only)
    atlas, provenance, overlap = bake_overlap(atlas, provenance, plan, repaired_mesh, cameras, texture["gutter_texels"])
    atlas, overlap["static_exposure"] = fit_exposure(atlas,repaired_mesh,cameras,inputs,sources,field,planned)
    fusion["overlap_repair"] = "overlap_report.json"
    geom.update(display_refinement=detail, vertex_count=len(mesh["vertices"]), triangle_count=len(mesh["faces"]))
    texture["display_geometry"] = "Source-density and visibility statistics describe the photographic bake before display finishing."
    fusion["display_features"] = feature
    fusion["owner_control_png"] = "V5 planned owners before display feature protection; detail_source.png records the final detail."
    fusion["detail_texels"] = {v: int(((provenance == i+1) | (provenance == i+4)).sum()) for i, v in enumerate(VIEWS)}
    output.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    skip = ("refined", "mesh.npz", "head.obj", "head.png", "detail_source.png", "head_textured.zip", "quality.json",
            "preview.jpg", "capture_comparison.png", "alignment_comparison.jpg", "alignment_validation.json")
    with TemporaryDirectory(dir=output.parent, prefix=".display-") as tmp:
        out = Path(tmp)/"scene"
        shutil.copytree(model, out, ignore=shutil.ignore_patterns(*skip))
        v, f, u = (mesh[k] for k in ("vertices", "faces", "uv"))
        if trim_top:
            np.savez_compressed(out/"mesh.npz", **mesh)
        else:
            shutil.copyfile(model/"mesh.npz", out/"mesh.npz")
        write_obj(out, v, f, u*(1-2*inset)+inset, mesh.get("uv_faces", f), primary_normals(v, f))
        Image.fromarray(atlas).save(out/"head.png", compress_level=3)
        Image.fromarray(provenance).save(out/"detail_source.png", compress_level=3)
        shutil.copyfile(inputs/"face_masks.json",out/"face_masks.json")
        for view in VIEWS:
            shutil.copyfile(inputs/f"face_mask_{view}.png",out/f"face_mask_{view}.png")
        write_json(out/"overlap_report.json", overlap)
        write_json(out/"geometry_report.json", geom)
        write_json(out/"texture_report.json", texture)
        write_json(out/"fusion_report.json", fusion)
        write_package(out)
        out.rename(output)
    print(output.name, detail, geom["crown_repair"]["status"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "inputs", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--trim-top", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    refine(args.model, args.inputs, args.output, trim_top=args.trim_top)
