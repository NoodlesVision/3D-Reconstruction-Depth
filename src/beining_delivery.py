"""Verify and publish real capture-view renders alongside the static Beining models."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from audit_head_fusion import filtered_render, mip_chain, save_panels, screen_surface
from beining_inputs import VIEWS, write_json
from complete_head_crown import edge_counts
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
    template = (ROOT / "web/viewer.html").read_text(encoding="utf-8")
    page = "\n".join(line for line in template.splitlines() if "data-marked-review" not in line)
    page = page.replace("9 号头部重建 V5", f"Beining {inputs.name} 号头部重建 · V5")
    page = page.replace("seam_comparison.json", "quality.json").replace("查看同机位接缝测量", "查看本组覆盖率和原照误差")
    geometry = load(model / "geometry_report.json")
    if "display_refinement" in geometry:
        status = geometry["crown_repair"]["status"]
        opened, original = status == "open_trim", status == "original_edge"
        textured = (model/"crown_texture_report.json").is_file()
        title = "开放平整上缘 · 纹理复核版" if opened else ("眼鼻与边缘发纹版" if textured else "眼鼻修正版")
        if original:
            title = "原始头顶 · 纹理复核版"
        page = page.replace(f"{inputs.name} 号头部重建 · V5", f"{inputs.name} 号头部重建 · {title}")
        notice = ("头顶为展示补面，不是实测头皮。" if geometry["crown_repair"]["status"] == "inferred"
                  else "未拍到的头部保留开放边界。")
        if textured:
            notice = "头顶使用本组原照上缘的发纹拼接；补面和发纹分布不是头顶实测。"
        if opened or original:
            page = page.replace("<html ", "<html data-open-top ", 1)
            notice = ("头顶保留重建原样：不削平、不补面，缺失处留空。" if original
                      else "缺失处仅齐边裁切：顶部开放，没有盖面或补画的发纹。")
        links = "".join(f'<li><a href="./{filename}">{label}</a></li>' for filename, label in
                        (("eye_nose_comparison.jpg", "眼鼻：修正前 / 后 / 原照"), ("orbit_comparison.jpg", "斜视与俯视：修正前后"),
                         ("fusion_comparison.jpg", "纹理接缝：修正前 / 后 / 原照"), ("fusion_validation.json", "三机位纹理复核数据"),
                         ("crown_view.jpg", "头顶俯视实渲染"), ("crown_donors.jpg", "头顶用到的原照发纹"))
                        if (model / filename).is_file())
        page = page.replace('<ul class="files">', f'<p class="stats">{notice}</p><ul class="files">{links}')
    (model / "viewer.html").write_text(page + "\n", encoding="utf-8")
    shutil.copytree(ROOT / "web/vendor", model / "vendor", dirs_exist_ok=True)


def check_crown(model, inputs, sources, vertices, faces, uv, uv_faces, wh, levels, cap, boundary, depth_dir):
    from audit_beining_features import orbit_views
    from beining_camera_fit import local_observations
    from beining_crown_texture import texture_band

    report = load(model/"crown_texture_report.json")
    for v in VIEWS:
        mask_path = model/f"hair_{v}.png"
        if (digest(mask_path) != report["hair_mask_sha256"][v] or digest(inputs/mask_path.name) != digest(mask_path)
                or report["source_sha256"][v] != sources[v]["sha256"]):
            raise ValueError(f"{model.name}/{v}: crown donor binding mismatch")
        with Image.open(mask_path) as im:
            mask = np.array(im) > 0
        size = np.array(sources[v]["native_wh"])
        for row in report["candidate_patches"]:
            if row["view"] != v:
                continue
            x, y, w, h = row["native_xywh"]
            x0, y0 = np.floor(np.array([x, y])*mask.shape[::-1]/size).astype(int)
            x1, y1 = np.ceil(np.array([x+w, y+h])*mask.shape[::-1]/size).astype(int)
            if not (0 <= x0 < x1 <= mask.shape[1] and 0 <= y0 < y1 <= mask.shape[0] and mask[y0:y1, x0:x1].all()):
                raise ValueError(f"{model.name}/{v}: crown sample is outside the photographed hair region")
    shot = orbit_views(model)["Crown"]
    ids, xy, _, _ = screen_surface(vertices, faces, uv, uv_faces, wh, shot, shot["frame_size_wh"])
    visible = ids >= 0
    groups = np.where(visible, cap[np.maximum(ids, 0)], -1)
    render = filtered_render(levels, xy, visible, charts=groups)
    center = cv2.erode((groups == 1).astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
    neutral = (groups == 0) & (np.abs(render.astype(np.int16)-105).max(axis=2) < 3)
    neutral_fraction = float(neutral.sum()/visible.sum())
    front = local_observations(depth_dir/"F.npz", sources["F"], list(range(36, 48)))
    axis = front[0][42:48, :2].mean(0)-front[0][36:42, :2].mean(0)
    axis /= np.linalg.norm(axis)
    local = vertices[boundary.ravel()] @ front[3][:3, :3].T + front[3][:3, 3]
    cut = load(model/"geometry_report.json")["crown_repair"]["cut_height"]
    above = int(np.any((local @ np.array([-axis[1], axis[0], 0.])).reshape(-1, 2) < cut-1e-6, axis=1).sum())
    if above or neutral_fraction > .004:
        raise ValueError(f"{model.name}: open upper edges {above}, visible neutral body fraction {neutral_fraction:.4f}")
    if center.sum() < 500 or report["direct_exemplar_fraction"] < .90 or report["unique_used_patches"] < 3:
        raise ValueError(f"{model.name}: inadequate visible or textured crown")
    band = float(texture_band(render)[center].mean())
    if band < .20:
        raise ValueError(f"{model.name}: crown is flat in the actual top render (detail band {band:.3f})")
    x, y, w, h = cv2.boundingRect(visible.astype(np.uint8))
    im = Image.fromarray(render[max(0, y-6):y+h+6, max(0, x-6):x+w+6])
    im.save(model/"crown_view.jpg", quality=96)
    return {"source": "observed upper-edge hair only; inferred placement", "used_patches": report["unique_used_patches"],
            "direct_detail_fraction": report["direct_exemplar_fraction"], "rendered_core_pixels": int(center.sum()),
            "rendered_detail_band_0_255": band, "verified_open_edges_above_cut": above,
            "top_view_neutral_body_fraction": neutral_fraction}


def finalize(inputs, model):
    if not model.name.isascii() or not model.name.isdecimal() or model.name != inputs.name:
        raise ValueError("Expected the same eligible set ID for inputs and model")
    vertices, faces, uv, uv_faces = read_mesh(model / "mesh.npz")
    geom, fusion, texture = [load(model / (name + "_report.json")) for name in ("geometry", "fusion", "texture")]
    sources = load(model / "sources.json")["views"]
    depth_report = load(model / "depth_report.json")
    registered = depth_report.get("registration", {}).get("applied", False)
    used_depth = model / "depth" if registered else inputs / "depth"
    cameras = load(model / "camera.json")["views"]
    status = geom["crown_repair"]["status"]
    opened, original_top = status == "open_trim", status == "original_edge"
    uncapped = opened or original_top
    open_check = None
    wh = np.array(texture["atlas_wh"])
    with Image.open(model / "head.png") as original:
        if list(original.size) != wh.tolist() or original.format != "PNG":
            raise ValueError("Delivered atlas dimensions or format differ from the texture report")
        levels = mip_chain(np.asarray(original.convert("RGB")))
    with np.load(model / "mesh.npz", allow_pickle=False) as mesh:
        cap = mesh["crown_face_mask"]
        if int(cap.sum()) != geom["crown_repair"]["added_triangles"]:
            raise ValueError("Inferred surface provenance does not match the mesh")
        if uncapped and (cap.any() or any((model/name).exists() for name in ("crown_texture_report.json", "crown_donors.jpg"))):
            raise ValueError("An uncapped display must not contain a cap or a crown material")
        if original_top and ("top_rim_indices" in mesh or "depth_supported" not in mesh):
            raise ValueError("Expected the untrimmed reconstruction with original depth support")
        if opened:
            from beining_display_crown import check_open_rim
            repair = geom["crown_repair"]
            open_check = check_open_rim(vertices, faces, mesh["top_rim_indices"], repair["plane_normal_world"],
                                        repair["plane_offset_world"])
    if len(vertices) != geom["vertex_count"] or len(faces) != geom["triangle_count"]:
        raise ValueError("Geometry report does not match delivered mesh")
    triangles = vertices[faces]
    area2 = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    if np.min(area2) <= 0 or not np.isfinite(area2).all():
        raise ValueError("Degenerate triangle in the delivered model")
    _, edges, _, count, winding = edge_counts(faces)
    links = coo_matrix((np.ones(len(edges), dtype=bool), edges.T), shape=(len(vertices), len(vertices))).tocsr()
    components = int(connected_components(links, directed=False, return_labels=False))
    if (opened or geom["crown_repair"].get("texture_report")) and components != 1:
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
        with np.load(used_depth / f"{view}.npz", allow_pickle=False) as depth, \
                np.load(inputs / "depth" / f"{view}.npz", allow_pickle=False) as raw:
            fit = depth_report.get("registration", {}).get("sides", {}).get(view, {})
            expected = (np.asarray(fit["side_from_front"]) @ cameras["F"]["world_to_camera"]
                        if fit.get("applied") else raw["predicted_world_to_camera"])
            if not (np.array_equal(depth["world_to_camera"], cam["world_to_camera"])
                    and np.array_equal(depth["predicted_world_to_camera"], raw["predicted_world_to_camera"])
                    and np.allclose(expected, cam["world_to_camera"], rtol=0, atol=1e-12)
                    and np.array_equal(depth["intrinsics"], cam["intrinsics"])
                    and np.array_equal(depth["depth"], raw["depth"] * np.float32(fit.get("depth_scale", 1.)))):
                raise ValueError(f"{model.name}/{view}: exported camera/depth do not match the recorded calibration")
        size = tuple(cam["frame_size_wh"])
        sx, sy = np.array(size) / cam["native_size_wh"]
        if not np.allclose(cam["frame_from_native"], [[sx, 0, (sx-1)/2], [0, sy, (sy-1)/2], [0, 0, 1]]):
            raise ValueError("The comparison requires the recorded whole-image resize")
        ids, xy, _, _ = screen_surface(vertices, faces, uv, uv_faces, wh, cam, size, front_only=uncapped)
        visible = ids >= 0
        groups = np.where(visible, cap[np.maximum(ids, 0)], -1) if uncapped or geom["crown_repair"].get("texture_report") else None
        out = filtered_render(levels, xy, visible, charts=groups)
        with Image.open(source) as im:
            photo = cv2.resize(np.asarray(im.convert("RGB")), size, interpolation=cv2.INTER_AREA)
        poly = (outlines[view] + .5) * size / np.array(wh_mask) - .5
        head = cv2.fillPoly(np.zeros_like(ids, dtype=np.uint8), [np.rint(poly * 16).astype(np.int32)], 1, shift=4) > 0
        points = (np.array(sources[view]["landmarks68_native"]) + .5) * [sx, sy] - .5
        hull = cv2.convexHull(np.rint(points * 16).astype(np.int32))
        face = cv2.fillConvexPoly(np.zeros_like(ids, dtype=np.uint8), hull, 1, shift=4) > 0
        observed = visible & head
        measured = observed & ~cap[np.maximum(ids, 0)] if "display_refinement" in geom else observed
        interior = cv2.erode((measured & face).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if not (observed.any() and interior.any() and fusion["detail_texels"][view] > 0):
            raise ValueError(f"{model.name}/{view}: no face pixels or no source contribution")
        error = np.abs(photo.astype(np.int16) - out)
        measures[view] = {"head_mask_pixels": int(head.sum()), "visible_mesh_in_head_pixels": int(observed.sum()),
                          "head_mask_coverage": float(observed.sum() / head.sum()),
                          "silhouette_iou": float(observed.sum() / (visible | head).sum()),
                          "rgb_mae_on_head_0_255": float(error[measured].mean()),
                          "rgb_mae_on_inner_face_0_255": float(error[interior].mean()),
                          "native_detail_texels": fusion["detail_texels"][view]}
        if "display_refinement" in geom:
            measures[view]["display_crown_pixels_excluded_from_rgb"] = int((observed & ~measured).sum())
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
    crown_quality = (check_crown(model, inputs, sources, vertices, faces, uv, uv_faces, wh, levels, cap, edges[count == 1], used_depth)
                     if geom["crown_repair"].get("texture_report") else None)
    if uncapped:
        from audit_beining_features import orbit_views
        material = load(model/"fusion_validation.json")
        if material["after_texture_sha256"] != digest(model/"head.png"):
            raise ValueError(f"{model.name}: fusion comparison does not match the exported texture")
        if original_top and material["before_sha256"]["mesh.npz"] != digest(model/"mesh.npz"):
            raise ValueError(f"{model.name}: original-edge mesh differs from the photographic base")
        shot = orbit_views(model)["Crown"]
        ids, xy, _, _ = screen_surface(vertices, faces, uv, uv_faces, wh, shot, shot["frame_size_wh"], front_only=True)
        show = ids >= 0
        render = filtered_render(levels, xy, show, charts=show)
        x,y,w,h = cv2.boundingRect(show.astype(np.uint8))
        Image.fromarray(render[max(0,y-18):y+h+18,max(0,x-18):x+w+18]).save(model/"crown_view.jpg",quality=95)
    install_viewer(inputs, model, sources)
    if not registered:
        shutil.copytree(used_depth, model / "depth", dirs_exist_ok=True)
    quality = {"case": model.name, "vertices": len(vertices), "triangles": len(faces), "atlas_wh": wh.tolist(),
               "uncapped_atlas_wh": texture["source_density"]["uncapped_wh"],
               "connected_components": components, "open_boundary_edges": int((count == 1).sum()),
               "nonmanifold_edges": 0, "degenerate_triangles": 0, "crown": geom["crown_repair"]["status"],
               "subject_specific_registration": registered, "views": measures, "package_members_sha256": check_package(model)}
    if "display_refinement" in geom:
        quality["display_refinement"] = True
    if crown_quality:
        quality["crown_texture"] = crown_quality
    if open_check:
        quality["open_top"] = open_check
    if uncapped:
        quality["handoff_validation"] = {v:material["views"][v]["handoff"] for v in VIEWS}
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
    for k in ids:
        variant = (models / k / "refined").is_dir()
        prefix = f"{k}/refined" if variant else k
        model = models / prefix
        q = load(model / "quality.json")
        if q["case"] != k or any(not (model / name).is_file() for name in (
                "viewer.html", "head_textured.zip", "capture_comparison.png", "outlines.jpg", "preview.jpg")):
            raise ValueError(f"{k}: incomplete deliverable")
        crown = "含推断补顶" if q["crown"] == "inferred" else "仅观测区域"
        calibration = "本组侧机位校正" if q["subject_specific_registration"] else "DA3 原始机位"
        paired = (f' · <a href="{prefix}/alignment_comparison.jpg">配准前后</a>'
                  if (model / "alignment_comparison.jpg").is_file() else "")
        if variant:
            paired += f' · <a href="{k}/viewer.html">原版 V5</a>'
        if (model / "eye_nose_comparison.jpg").is_file():
            paired += f' · <a href="{prefix}/eye_nose_comparison.jpg">眼鼻对照</a>'
        if (model / "orbit_comparison.jpg").is_file():
            paired += f' · <a href="{prefix}/orbit_comparison.jpg">俯视与斜视</a>'
        title = "打开眼鼻修正版" if q.get("display_refinement") else "打开模型"
        if "crown_texture" in q:
            if not all((model/name).is_file() for name in ("crown_view.jpg", "crown_donors.jpg", "crown_texture_report.json")):
                raise ValueError(f"{k}: missing crown verification")
            title = "打开边缘发纹版"
            paired += f' · <a href="{prefix}/crown_view.jpg">头顶俯视</a> · <a href="{prefix}/crown_donors.jpg">发纹来源</a>'
        if "handoff_validation" in q:
            if not all((model/name).is_file() for name in ("crown_view.jpg","fusion_comparison.jpg","fusion_validation.json")):
                raise ValueError(f"{k}: missing crown or material comparison")
            title, crown = (("打开原始头顶版", "保留原始头顶 · 不裁不补") if q["crown"] == "original_edge"
                            else ("打开平整开放版", "从缺口齐边 · 无补顶"))
            paired += f' · <a href="{prefix}/crown_view.jpg">头顶俯视</a> · <a href="{prefix}/fusion_comparison.jpg">纹理接缝对照</a>'
        coverage = " / ".join(f"{100*q['views'][v]['head_mask_coverage']:.1f}%" for v in VIEWS)
        wh = " × ".join(map(str, q["atlas_wh"]))
        rows.append(f'<article><a href="{prefix}/viewer.html"><img src="{prefix}/preview.jpg" loading="lazy" alt="{k} 号正面模型"><h2>{k} 号 · {title}</h2></a>'
                    f'<p>{q["triangles"]:,} 个三角面 · {wh}<br>{crown} · {calibration}<br>F / L / R 轮廓覆盖：{coverage}</p>'
                    f'<nav><a href="{prefix}/capture_comparison.png">原照对照</a> · <a href="{prefix}/outlines.jpg">输入轮廓</a> · '
                    f'<a href="{prefix}/head_textured.zip" download>下载 OBJ</a> · <a href="{prefix}/quality.json">实测</a>{paired}</nav></article>')
        records[k] = dict(q, relative_directory=prefix, original_relative_directory=k) if variant else q
    write_json(models / "batch.json", {**manifest, "results": records})
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Beining · V5 三视图重建</title><style>
body{background:#152028;color:#edf4f6;font:16px/1.6 system-ui,sans-serif;max-width:1200px;margin:2rem auto;padding:0 1rem}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:1rem}article{background:#21303a;padding:1rem;border-radius:.6rem}
img{width:100%;height:180px;object-fit:contain;background:#222}a{color:#ade8d8}h2{font-size:1.15rem;margin:.5rem 0}article p{font-size:.85rem}nav{font-size:.9rem}</style>
<h1>Beining · V5 三视图重建</h1><p>仅使用每组的正、左、右三张交叉偏振照片。缩略图为模型渲染，不是原照。
对照图从左到右为原照、静态模型、50% 叠加。覆盖率是网格覆盖该机位头部轮廓的比例，不是三维精度。
背面未拍摄；遮挡的头顶不当作实测表面。</p><main>"""
    audited_batch = all("handoff_validation" in records[k] for k in ids)
    if audited_batch or all("crown_texture" in records[k] for k in ids):
        sheet = Image.new("RGB", (4*205, ((len(ids)+3)//4)*219), "#17232a")
        draw = ImageDraw.Draw(sheet)
        for j, k in enumerate(ids):
            left, top = j % 4*205, j//4*219
            with Image.open(models/records[k].get("relative_directory", k)/"crown_view.jpg") as im:
                im.thumbnail((200, 190), Image.Resampling.LANCZOS)
                sheet.paste(im, (left+(205-im.width)//2, top+24))
            draw.text((left+5, top+4), f"Beining {k}", fill="white")
        sheet.save(models/"crown_overview.jpg", quality=94)
        if all(records[k]["crown"] == "original_edge" for k in ids):
            explanation = "保留头顶原始形状和边缘，不裁平、不补顶。"
        else:
            explanation = "缺失处仅修齐上缘，不封口、不补发纹。" if audited_batch else "头顶沿用各自原照上缘发纹。"
        page = page.replace("</p><main>", f' 本批共 {len(ids)} 组，{explanation}'
                            '<a href="crown_overview.jpg">全部头顶俯视对照</a></p><main>')
    if audited_batch:
        rows_by_view = [(k,v,records[k]["handoff_validation"][v]) for k in ids for v in VIEWS]
        weights = np.array([m["pixels"] for _,_,m in rows_by_view])
        measures = {}
        for key in ("band_residual","rgb_mae","detail_correlation"):
            pairs = np.array([m[key] for _,_,m in rows_by_view])
            improvement = pairs[:,1]>pairs[:,0] if key=="detail_correlation" else pairs[:,1]<pairs[:,0]
            measures[key] = {"pixel_weighted_before_after": np.average(pairs,axis=0,weights=weights).tolist(),
                             "improved_views": int(improvement.sum()),
                             "not_improved": [f"{k}/{v}" for (k,v,_),passed in zip(rows_by_view,improvement) if not passed]}
        write_json(models/"fusion_audit.json", {"sets": ids, "capture_views": len(rows_by_view),
                                               "shared_handoff_pixels": int(weights.sum()), "measures": measures})
        page = page.replace("</p><main>", ' · <a href="fusion_audit.json">三机位纹理复核汇总</a></p><main>')
    (models / "index.html").write_text(page + "\n".join(rows) + "</main></html>\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", required=True, type=Path)
    p.add_argument("--models", required=True, type=Path)
    a = p.parse_args()
    cv2.setNumThreads(2)
    batch = load(a.inputs / "batch.json")
    for case in batch["sets"]:
        finalize(a.inputs / case, a.models / case)
    index(a.models, batch)
