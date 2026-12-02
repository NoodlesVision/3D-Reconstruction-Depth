"""Reproject final texture bakes against fixed handoff strips, brows and lips in the original photos."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from audit_head_fusion import filtered_render, mip_chain, save_panels, screen_surface, transition_check
from beining_inputs import VIEWS, write_json
from beining_overlap import facial_mask
from file_hash import digest
from harmonize_head_texture import source_boundary
from texture_head_case9 import read_mask, read_mesh


def captures(model, with_labels):
    load = lambda name: json.loads((model/name).read_text())
    v, f, u, uf = read_mesh(model/"mesh.npz")
    meta = load("texture_report.json")
    wh = np.array(meta["atlas_wh"])
    inset = meta["gutter_texels"]/wh
    with np.load(model/"mesh.npz", allow_pickle=False) as mesh:
        cap = mesh["crown_face_mask"]
    with Image.open(model/"head.png") as im:
        levels = mip_chain(np.asarray(im.convert("RGB")))
    if with_labels:
        with Image.open(model/"owner_control.png") as im, Image.open(model/"detail_source.png") as native:
            plan, detail = np.array(im), np.array(native)
    frames = {}
    for view, cam in load("camera.json")["views"].items():
        ids, xy, _, depth = screen_surface(v, f, u*(1-2*inset)+inset, uf, wh, cam, cam["frame_size_wh"], front_only=True)
        seen = ids >= 0
        valid = seen & ~cap[np.maximum(ids, 0)]
        image = filtered_render(levels, xy, seen, np.where(seen, cap[np.maximum(ids, 0)], -1))
        discont = np.zeros_like(valid)
        z = np.where(seen, depth, 0)
        for axis in (0, 1):
            zz, block = np.swapaxes(z, 0, axis), np.swapaxes(discont, 0, axis)
            steep = np.abs(zz[1:]-zz[:-1]) > .025*np.maximum(zz[1:], zz[:-1])
            block[1:] |= steep
            block[:-1] |= steep
        valid &= ~discont
        labels = None
        if with_labels:
            x, y = np.rint(xy).astype(int).transpose(2, 0, 1)
            tx, ty = ((xy+.5)*plan.shape[1::-1]/wh).astype(int).transpose(2, 0, 1)
            labels = plan[ty.clip(0,plan.shape[0]-1),tx.clip(0,plan.shape[1]-1)].astype(np.int8)
            tag = detail[y.clip(0,wh[1]-1),x.clip(0,wh[0]-1)]
            labels[tag>0] = (tag[tag>0]-1) % 3+1
            labels[~valid] = 0
        frames[view] = (image, valid, labels)
    return frames


def masked_comparison(photo, candidates, support, roi):
    """Keep the background and missing mesh out of both sides of each filter."""
    weight = support.astype(np.float32)
    def blurred(a,sigma):
        mass = cv2.GaussianBlur(weight,(0,0),sigma)
        return cv2.GaussianBlur(a*weight[...,None],(0,0),sigma)/np.maximum(mass[...,None],1e-6)
    if not roi.any():
        raise ValueError("No common observed pixels to compare")
    ref = photo.astype(np.float32)
    detail = (blurred(ref,.8)-blurred(ref,2.5))[roi].ravel()
    result = {"pixels": int(roi.sum()), "rgb_mae": [], "band_residual": [], "detail_correlation": []}
    for rgb in candidates:
        value = rgb.astype(np.float32)
        difference = value-ref
        result["rgb_mae"].append(float(np.abs(difference[roi]).mean()))
        result["band_residual"].append(float(np.abs((blurred(difference,2.)-blurred(difference,16.))[roi]).mean()))
        corr = np.corrcoef(detail,(blurred(value,.8)-blurred(value,2.5))[roi].ravel())[0,1]
        if not np.isfinite(corr):
            raise ValueError("No measurable photographic detail in the fixed comparison")
        result["detail_correlation"].append(float(corr))
    return result


def audit(before, after, inputs):
    old, new = captures(before, True), captures(after, False)
    src = json.loads((inputs/"sources.json").read_text())["views"]
    size, polygons = read_mask(inputs/"head_rois.json")
    rows, records = [], {}
    for view in VIEWS:
        previous, valid, labels = old[view]
        candidate, seen, _ = new[view]
        wh = np.array(seen.shape[1::-1])
        path = inputs/"photos"/f"{view}_img_cross.jpg"
        if digest(path) != src[view]["sha256"]:
            raise ValueError(f"{view}: unexpected comparison photograph")
        with Image.open(path) as im:
            photo = cv2.resize(np.asarray(im.convert("RGB")), tuple(wh), interpolation=cv2.INTER_AREA)
        with Image.open(inputs/f"hair_{view}.png") as im:
            hair = cv2.resize(np.array(im), tuple(wh), interpolation=cv2.INTER_NEAREST) != 0
        contour = (polygons[view]+.5)*wh/np.array(size)-.5
        head = cv2.fillPoly(np.zeros(seen.shape, np.uint8), [np.rint(contour*16).astype(np.int32)], 1, shift=4) > 0
        points = (np.array(src[view]["landmarks68_native"])+.5)*wh/np.array(src[view]["native_wh"])-.5
        def polygon(ids):
            hull = cv2.convexHull(np.rint(points[ids]*16).astype(np.int32))
            return cv2.fillConvexPoly(np.zeros(seen.shape,np.uint8), hull, 1, shift=4)
        tissue = cv2.resize(facial_mask(inputs,view,src[view]["sha256"]), tuple(wh), interpolation=cv2.INTER_NEAREST)>0
        support = head & ~hair & tissue & (polygon(slice(None))>0) & seen & valid
        interior = cv2.erode(support.astype(np.uint8),np.ones((13,13),np.uint8)) > 0
        boundary = source_boundary(labels-1) & interior
        distance = cv2.distanceTransform((~boundary).astype(np.uint8), cv2.DIST_L2, 5)
        strip = interior & (distance < .012*max(wh))
        if strip.sum() < 100:
            raise ValueError(f"{view}: insufficient fixed source-handoff samples")
        pad = .075*np.ptp(points[17:27,0])
        brow = cv2.distanceTransform(1-(polygon(slice(17,22))|polygon(slice(22,27))), cv2.DIST_L2, 5) <= pad*.60
        lips = cv2.distanceTransform(1-polygon(slice(48,68)), cv2.DIST_L2, 5) <= pad*.60
        records[view] = {name: masked_comparison(photo, [previous,candidate], support, mask)
                         for name, mask in (("face",interior), ("handoff",strip), ("brows",interior&brow), ("lips",interior&lips))}
        records[view]["fixed_jump"] = transition_check(photo,[previous,candidate],labels,interior)
        discrepancy = previous.astype(np.float32)-photo
        def filt(sigma):
            m = support.astype(np.float32)
            return cv2.GaussianBlur(discrepancy*m[...,None],(0,0),sigma)/np.maximum(cv2.GaussianBlur(m,(0,0),sigma)[...,None],1e-6)
        residual = np.abs(filt(2)-filt(16)).mean(2)
        support = cv2.GaussianBlur(strip.astype(np.float32),(0,0),9.)
        score = cv2.GaussianBlur(residual*strip,(0,0),9.)/np.maximum(support,.18)
        score[~strip] = -1
        y,x = np.unravel_index(score.argmax(),score.shape)
        radius = max(40,round(.09*max(wh)))
        x,y = np.clip(x,radius,wh[0]-radius),np.clip(y,radius,wh[1]-radius)
        rect = np.s_[y-radius:y+radius,x-radius:x+radius]
        records[view]["before_selected_crop_xywh"] = [int(x-radius),int(y-radius),2*radius,2*radius]
        rows.append((view, [a[rect] for a in (previous,candidate,photo)]))
    save_panels(rows,after/"fusion_comparison.jpg",("Before","Open / fusion","Source photo"))
    record = {"method": "same front-facing semantic face pixels and fixed pre-change source boundaries; normalized 2/16-pixel filtering excludes missing/background pixels; capture long edge 896",
              "before_sha256": {k:digest(before/k) for k in ("head.png","mesh.npz","camera.json")},
              "after_texture_sha256": digest(after/"head.png"), "views": records}
    write_json(after/"fusion_validation.json",record)
    print(after.name,{v:{k:np.round(records[v]["handoff"][k],3).tolist() for k in ("rgb_mae","band_residual","detail_correlation")}
                      for v in VIEWS},flush=True)
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("before","after","inputs"):
        p.add_argument("--"+key, type=Path, required=True)
    a = p.parse_args()
    cv2.setNumThreads(2)
    audit(a.before,a.after,a.inputs)
