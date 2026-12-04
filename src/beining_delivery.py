"""Verify and publish real capture-view renders alongside the static Beining models."""

import hashlib
import json
from pathlib import Path
import shutil
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from audit_beining_features import orbit_views
from audit_head_fusion import filtered_render, mip_chain, save_panels, screen_surface
from beining_inputs import VIEWS, write_json
from mesh_topology import edge_counts
from file_hash import digest
from texture_head_case9 import read_mask, read_mesh


ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_package(model):
    names = ("head.obj", "head.mtl", "head.png")
    hashes = {name: digest(model / name) for name in names}
    with ZipFile(model / "head_textured.zip") as archive:
        if sorted(archive.namelist()) != sorted(names):
            raise ValueError(f"{model.name}: unexpected OBJ package members")
        for name in names:
            sha = hashlib.sha256()
            with archive.open(name) as content:
                for block in iter(lambda: content.read(1024 * 1024), b""):
                    sha.update(block)
            if sha.hexdigest() != hashes[name]:
                raise ValueError(f"{model.name}: archive differs from {name}")
    return hashes


def install_viewer(inputs, model, sources):
    refs = load(inputs / "reference.json")
    for view, ref in refs["views"].items():
        x, y, w, h = ref["crop_xywh"]
        width, height = sources[view]["native_wh"]
        if not (0 <= x < x+w <= width and 0 <= y < y+h <= height):
            raise ValueError(f"{model.name}/{view}: reference crop outside photograph")
        with Image.open(inputs / "photos" / f"{view}_img_cross.jpg") as im:
            im.crop((x, y, x + w, y + h)).convert("RGB").save(model / ref["file"], quality=93)
    write_json(model / "reference.json", refs)
    page = (ROOT / "web/viewer.html").read_text(encoding="utf-8")
    page = page.replace("9 号头部重建 V5", f"Beining {inputs.name} 号头部重建 · 平滑轮廓版")
    page = page.replace("<html ", "<html data-open-top ", 1)
    compare = '<li><a href="./rim_comparison.jpg">顶部和下颌修整前后</a></li>'
    if (model / "jaw_comparison.jpg").is_file():
        compare += '<li><a href="./jaw_comparison.jpg">下颌与耳缘白模对照</a></li>'
    page = page.replace('<ul class="files">', '<ul class="files">' + compare
                        + '<li><a href="./crown_view.jpg">头顶俯视</a></li>')
    (model / "viewer.html").write_text(page + "\n", encoding="utf-8")
    shutil.copytree(ROOT / "web/vendor", model / "vendor", dirs_exist_ok=True)


def finalize(inputs, model, *, reference):
    if not model.name.isascii() or not model.name.isdecimal() or model.name != inputs.name:
        raise ValueError("Expected the same eligible set ID for inputs and model")
    vertices, faces, uv, uv_faces = read_mesh(model / "mesh.npz")
    geom, fusion, texture = [load(model / (name + "_report.json")) for name in ("geometry", "fusion", "texture")]
    sources = load(model / "sources.json")["views"]
    depth_report = load(model / "depth_report.json")
    registered = depth_report.get("registration", {}).get("applied", False)
    if any(digest(model / name) != digest(reference / name)
           for name in ("camera.json", "depth_report.json", "head_rois.json")):
        raise ValueError("The refined rim must retain its baseline cameras, depth provenance and masks")
    cameras = load(model / "camera.json")["views"]
    wh = np.array(texture["atlas_wh"])
    with Image.open(model / "head.png") as original:
        if list(original.size) != wh.tolist() or original.format != "PNG":
            raise ValueError("Delivered atlas dimensions or format differ from the texture report")
        levels = mip_chain(np.asarray(original.convert("RGB")))
    with np.load(model / "mesh.npz", allow_pickle=False) as mesh:
        if geom["crown_repair"]["status"] != "open_curve" or mesh["crown_face_mask"].any():
            raise ValueError("Expected a shaped open head boundary")
    if len(vertices) != geom["vertex_count"] or len(faces) != geom["triangle_count"]:
        raise ValueError("Geometry report does not match delivered mesh")
    triangles = vertices[faces]
    area2 = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    if np.min(area2) <= 0 or not np.isfinite(area2).all():
        raise ValueError("Degenerate triangle in the delivered model")
    _, edges, _, count, winding = edge_counts(faces)
    links = coo_matrix((np.ones(len(edges), dtype=bool), edges.T), shape=(len(vertices), len(vertices))).tocsr()
    components = int(connected_components(links, directed=False, return_labels=False))
    if components != 1:
        raise ValueError(f"{model.name}: expected one connected head, found {components}")
    if np.any(count > 2) or np.any((count == 2) & (winding != 0)):
        raise ValueError("Nonmanifold edge or inconsistent winding in the delivered model")
    wh_mask, outlines = read_mask(model / "head_rois.json")
    uv = uv * (1 - 2 * texture["gutter_texels"] / wh) + texture["gutter_texels"] / wh
    measures, panels = {}, []
    for view in VIEWS:
        cam = cameras[view]
        source = inputs / "photos" / f"{view}_img_cross.jpg"
        sha = digest(source)
        if not (sha == sources[view]["sha256"] == depth_report["views"][view]["source_sha256"]
                == texture["views"][view]["photo_sha256"] == fusion["source_sha256"][view]):
            raise ValueError(f"{model.name}/{view}: photograph, depth and material disagree")
        if digest(model / "depth" / f"{view}.npz") != digest(reference / "depth" / f"{view}.npz"):
            raise ValueError(f"{model.name}/{view}: refined model depth differs from its baseline")
        size = tuple(cam["frame_size_wh"])
        sx, sy = np.array(size) / cam["native_size_wh"]
        if not np.allclose(cam["frame_from_native"], [[sx, 0, (sx-1)/2], [0, sy, (sy-1)/2], [0, 0, 1]]):
            raise ValueError("The comparison requires the recorded whole-image resize")
        ids, xy, _, _ = screen_surface(vertices, faces, uv, uv_faces, wh, cam, size, front_only=True)
        visible = ids >= 0
        out = filtered_render(levels, xy, visible, charts=visible)
        with Image.open(source) as im:
            photo = cv2.resize(np.asarray(im.convert("RGB")), size, interpolation=cv2.INTER_AREA)
        poly = (outlines[view] + .5) * size / np.array(wh_mask) - .5
        head = cv2.fillPoly(np.zeros_like(ids, dtype=np.uint8), [np.rint(poly * 16).astype(np.int32)], 1, shift=4) > 0
        points = (np.array(sources[view]["landmarks68_native"]) + .5) * [sx, sy] - .5
        hull = cv2.convexHull(np.rint(points * 16).astype(np.int32))
        face = cv2.fillConvexPoly(np.zeros_like(ids, dtype=np.uint8), hull, 1, shift=4) > 0
        observed = visible & head
        interior = cv2.erode((observed & face).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if not (observed.any() and interior.any() and fusion["detail_texels"][view] > 0):
            raise ValueError(f"{model.name}/{view}: no face pixels or no source contribution")
        error = np.abs(photo.astype(np.int16) - out)
        measures[view] = {"head_mask_pixels": int(head.sum()), "visible_mesh_in_head_pixels": int(observed.sum()),
                          "head_mask_coverage": float(observed.sum() / head.sum()),
                          "silhouette_iou": float(observed.sum() / (visible | head).sum()),
                          "rgb_mae_on_head_0_255": float(error[observed].mean()),
                          "rgb_mae_on_inner_face_0_255": float(error[interior].mean()),
                          "native_detail_texels": fusion["detail_texels"][view]}
        overlay = photo.copy()
        overlay[visible] = cv2.addWeighted(photo, .5, out, .5, 0)[visible]
        x, y, w, h = cv2.boundingRect((visible | head).astype(np.uint8))
        crop = np.s_[max(0, y-8):y+h+8, max(0, x-8):x+w+8]
        panels.append((view, [im[crop] for im in (photo, out, overlay)]))
        if view == "F":
            preview = Image.fromarray(out[crop])
            preview.thumbnail((256, 288), Image.Resampling.LANCZOS)
            preview.save(model / "preview.jpg", quality=89)
    save_panels(panels, model / "capture_comparison.png", ("Cross photo", "V5 static render", "50% overlay"))
    rim = load(model / "rim_report.json")
    if not (rim["baseline_texture_sha256"] == digest(reference / "head.png")
            and rim["after_texture_sha256"] == digest(model / "head.png")
            and rim["after_mesh_sha256"] == digest(model / "mesh.npz")):
        raise ValueError(f"{model.name}: rim comparison does not match the exported mesh and texture")
    shot = orbit_views(model)["Crown"]
    ids, xy, _, _ = screen_surface(vertices, faces, uv, uv_faces, wh, shot, shot["frame_size_wh"], front_only=True)
    visible = ids >= 0
    render = filtered_render(levels, xy, visible, charts=visible)
    x, y, w, h = cv2.boundingRect(visible.astype(np.uint8))
    Image.fromarray(render[max(0, y-18):y+h+18, max(0, x-18):x+w+18]).save(model / "crown_view.jpg", quality=95)
    install_viewer(inputs, model, sources)
    quality = {"case": model.name, "vertices": len(vertices), "triangles": len(faces), "atlas_wh": wh.tolist(),
               "uncapped_atlas_wh": texture["source_density"]["uncapped_wh"],
               "connected_components": components, "open_boundary_edges": int((count == 1).sum()),
               "nonmanifold_edges": 0, "degenerate_triangles": 0, "crown": geom["crown_repair"]["status"],
               "subject_specific_registration": registered, "views": measures,
               "package_members_sha256": check_package(model), "rim_refinement": rim["views"]}
    if "recovered_crown_depth_pixels" in geom:
        quality["crown_edge_refinement"] = {
            "recovered_depth_pixels": geom["recovered_crown_depth_pixels"],
            "interpolated_edge_cells": geom["smoothed_crown_edge_cells"],
        }
        if "depth_outline" in geom:
            quality["crown_edge_refinement"]["depth_outline"] = geom["depth_outline"]
    write_json(model / "quality.json", quality)
    print(f"Verified {model.name}: {len(faces)} triangles, {wh.tolist()} atlas, "
          f"F/L/R mask coverage {[round(v['head_mask_coverage'], 3) for v in measures.values()]}", flush=True)


def index(models, manifest):
    ids = manifest["sets"]
    if not ids or any(not k.isascii() or not k.isdecimal() for k in ids) or len(set(ids)) != len(ids) or set(ids) & set(manifest["excluded"]):
        raise ValueError("Expected distinct nonexcluded numeric test IDs")
    if set(p.name for p in models.iterdir() if p.is_dir()) != set(ids):
        raise ValueError("Result directories do not exactly match the eligible source sets")
    rows, records = [], {}
    for case in ids:
        model = models / case
        quality = load(model / "quality.json")
        if quality["case"] != case or any(not (model / name).is_file() for name in (
                "viewer.html", "head_textured.zip", "capture_comparison.png", "outlines.jpg",
                "preview.jpg", "rim_comparison.jpg", "crown_view.jpg")):
            raise ValueError(f"{case}: incomplete deliverable")
        coverage = " / ".join(f"{100*quality['views'][view]['head_mask_coverage']:.1f}%" for view in VIEWS)
        wh = " × ".join(map(str, quality["atlas_wh"]))
        links = "".join(
            f'<a href="{case}/{name}">{label}</a> '
            for name, label in (("capture_comparison.png", "原照对照"), ("outlines.jpg", "输入轮廓"),
                                ("rim_comparison.jpg", "轮廓修整对照"), ("crown_view.jpg", "头顶俯视"),
                                ("head_textured.zip", "下载 OBJ"), ("quality.json", "覆盖率与误差"))
        )
        if (model / "jaw_comparison.jpg").is_file():
            links += f'<a href="{case}/jaw_comparison.jpg">下颌与耳缘白模对照</a>'
        rows.append(f'<article><a href="{case}/viewer.html"><img src="{case}/preview.jpg" loading="lazy" '
                    f'alt="{case} 号正面模型"><h2>{case} 号 · 打开模型</h2></a>'
                    f'<p>{quality["vertices"]:,} 个顶点 · {wh}<br>F / L / R 轮廓覆盖 {coverage}</p>'
                    f'<nav>{links}</nav></article>')
        records[case] = quality
    write_json(models / "batch.json", {**manifest, "results": records})
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Beining · V5 三视图重建</title><style>
body{background:#152028;color:#edf4f6;font:16px/1.6 system-ui,sans-serif;max-width:1200px;margin:2rem auto;padding:0 1rem}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:1rem}article{background:#21303a;padding:1rem;border-radius:.6rem}
img{width:100%;height:180px;object-fit:contain;background:#222}a{color:#ade8d8}h2{font-size:1.15rem;margin:.5rem 0}article p{font-size:.85rem}nav{font-size:.9rem}</style>
<h1>Beining · V5 三视图重建</h1><p>仅使用每组的正、左、右三张交叉偏振照片。缩略图为模型渲染，不是原照。
对照图从左到右为原照、静态模型、50% 叠加。覆盖率是网格覆盖该机位头部轮廓的比例，不是三维精度。
背面未拍摄；遮挡的头顶不当作实测表面。</p><main>"""
    (models / "index.html").write_text(page + "\n".join(rows) + "</main></html>\n", encoding="utf-8")
