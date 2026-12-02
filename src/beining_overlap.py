"""Reconcile photographed overlap strips on a fixed surface, not on a filled head."""

import json

import cv2
import numpy as np
from PIL import Image

from anchor_front_head_texture import remap_field
from file_hash import digest
from beining_inputs import PARSER_SHA
from harmonize_head_texture import atlas_raster, normalized_blur, source_boundary, surface_samples
from texture_head_case9 import primary_normals, rasterize, sample_camera, sample_rgb, smoothstep


def feature_support(points, mapped, size):
    eye = np.mean([np.linalg.norm(points[j]-points[j+3]) for j in (36, 42)])
    fields = []
    for name, ids in (("R", np.arange(17, 22)), ("L", np.arange(22, 27)), ("lips", np.arange(48, 68))):
        bounds = [points[ids]]
        for side, coords in mapped.items():
            if name in (side, "lips"):
                dis = np.linalg.norm(coords[ids]-points[ids], axis=1)
                bounds.append(coords[ids][np.isfinite(dis) & (dis < .75*eye)])
        hull = cv2.convexHull(np.rint(np.vstack(bounds)*16).astype(np.int32))
        outside = cv2.fillConvexPoly(np.ones(size, np.uint8), hull, 0, shift=4)
        distance = cv2.distanceTransform(outside, cv2.DIST_L2, 5)
        fields.append(1-smoothstep(distance, .18*eye, .60*eye))
    return np.max(fields, axis=0)


def match_pairs(first, second, overlap):
    h, w = overlap.shape
    scale = max(w, h)/1024
    empty = np.empty((0,2),np.float32)
    safe = cv2.distanceTransform(overlap.astype(np.uint8), cv2.DIST_L2, 5) > 8*scale
    if safe.sum() < 1500:
        return empty, empty

    def signal(rgb):
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        local = g-cv2.GaussianBlur(g, (0, 0), 5*scale)
        sd = np.sqrt(cv2.GaussianBlur(local**2, (0, 0), 7*scale)+9)
        return np.where(overlap, np.clip(128+39*local/sd, 0, 255), 128).astype(np.uint8)

    a, b = signal(first), signal(second)
    seeds = cv2.goodFeaturesToTrack(a, 4200, .009, max(4., 7*scale), mask=safe.astype(np.uint8), blockSize=5)
    if seeds is None or len(seeds) < 32:
        return empty, empty
    args = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 28, .015))
    nxt, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, seeds, None, **args)
    back, rev, _ = cv2.calcOpticalFlowPyrLK(b, a, nxt, None, **args)
    p, q = seeds[:, 0], nxt[:, 0]
    roundtrip = np.linalg.norm(back[:, 0]-p, axis=1)
    d = q-p
    valid = (ok[:, 0] > 0) & (rev[:, 0] > 0) & (roundtrip < 1.15*scale)
    valid &= (np.linalg.norm(d, axis=1) < 32*scale) & (remap_field(safe.astype(np.float32), q) > .99)
    p, q, d = p[valid], q[valid], d[valid]
    take = []
    for i, (xy, end) in enumerate(zip(p, q)):
        left = cv2.getRectSubPix(a, (13, 13), tuple(xy)).astype(np.float32)
        right = cv2.getRectSubPix(b, (13, 13), tuple(end)).astype(np.float32)
        left -= left.mean()
        right -= right.mean()
        if np.sum(left*right) > .72*np.sqrt(np.sum(left*left)*np.sum(right*right)):
            take.append(i)
    return p[take], q[take]


def matches(first, second, overlap):
    """Interpolate sparse, reciprocal texture matches and check a disjoint set before using them."""
    h, w = overlap.shape
    scale = max(w, h)/1024
    zero = np.zeros((h, w, 2), np.float32)
    stats = {"applied": False}
    p, q = match_pairs(first, second, overlap)
    d = q-p
    reserved = (np.floor(p[:, 0]/(20*scale))+2*np.floor(p[:, 1]/(20*scale))) % 5 == 0
    stats.update(training_matches=int((~reserved).sum()), reserved_matches=int(reserved.sum()))
    if min((~reserved).sum(), 2*reserved.sum()) < 20:
        return zero, zero[..., 0], dict(stats, reason="insufficient spatially reserved matches")
    xy = np.rint(p[~reserved]).astype(int)
    sigma = max(6.,16*scale)

    def interpolate(weight):
        mass = np.zeros((h, w), np.float32)
        field = np.zeros_like(zero)
        np.add.at(mass, (xy[:, 1], xy[:, 0]), weight)
        np.add.at(field, (xy[:, 1], xy[:, 0]), weight[:, None]*d[~reserved])
        mass = cv2.GaussianBlur(mass, (0, 0), sigma)
        field = cv2.GaussianBlur(field, (0, 0), sigma)/np.maximum(mass[..., None], 1e-8)
        return field, mass

    field, _ = interpolate(np.ones(len(xy), np.float32))
    residual = np.linalg.norm(remap_field(field, p[~reserved])-d[~reserved], axis=1)
    field, mass = interpolate(1-smoothstep(residual, 1.5*scale, 5*scale))
    support = cv2.distanceTransform(overlap.astype(np.uint8), cv2.DIST_L2, 5)
    trust = smoothstep(mass*(2*np.pi*sigma*sigma), 1.5, 5.)*smoothstep(support, 3*scale, 15*scale)
    held = reserved & (remap_field(trust, p) > .45)
    if held.sum() < 10:
        return zero, zero[..., 0], dict(stats, reason="sparse independent support near the handoff")
    before = np.linalg.norm(d[held], axis=1)
    after = np.linalg.norm(d[held]-remap_field(field, p[held]), axis=1)
    stats.update(checked_matches=int(held.sum()), held_out_median_uv_pixels=[float(np.median(before)), float(np.median(after))],
                 held_out_p90_uv_pixels=[float(np.quantile(before, .9)), float(np.quantile(after, .9))])
    if np.median(after) >= .78*np.median(before) or np.quantile(after, .9) >= np.quantile(before, .9):
        return zero, zero[..., 0], dict(stats, reason="reserved matches did not confirm the offset")
    gy, gx = np.gradient(field, axis=(0, 1))
    strain = np.maximum(np.linalg.norm(gx, axis=2), np.linalg.norm(gy, axis=2))
    trust *= 1-smoothstep(strain, .24, .45)
    return field, trust, dict(stats, applied=True)


def map_image(image, uv):
    return cv2.remap(image, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def facial_mask(inputs, view, photo_hash):
    spec = json.loads((inputs/"face_masks.json").read_text())
    path = inputs/f"face_mask_{view}.png"
    if (spec["parser_sha256"] != PARSER_SHA or spec["views"][view]["photo_sha256"] != photo_hash
            or spec["views"][view]["mask_sha256"] != digest(path)):
        raise ValueError(f"{view}: invalid semantic face/photograph binding")
    with Image.open(path) as im:
        return (np.asarray(im)>0).astype(np.uint8)


def local_gain(old, trial, observations, masks, weights, train, *, detail):
    """Do not improve the front by throwing away an accurate side observation."""
    gains = []
    for i, photo in enumerate(observations):
        losses = []
        valid = masks[...,i].astype(np.float32)
        for rgb in (old,trial):
            err = rgb-photo
            fine = normalized_blur(err,valid,1.)
            mid = normalized_blur(err,valid,11.)
            loss = .19*np.abs(err).mean(2)+np.abs(fine-mid).mean(2)
            if detail:
                loss += .68*np.abs(err-normalized_blur(err,valid,2.5)).mean(2)
            losses.append(loss)
        gains.append(normalized_blur(losses[0]-losses[1],valid*train,7.))
    g = np.stack(gains,axis=2)
    credible = masks & (weights>.065)
    avg = (g*credible).sum(2)/np.maximum(1,credible.sum(2))
    worst = np.min(np.where(credible,g,np.inf),axis=2)
    if detail:
        accept = (avg>.10) & (worst>-.30) & (credible.sum(2)>=2)
        radius = cv2.distanceTransform(accept.astype(np.uint8),cv2.DIST_L2,5)
        return smoothstep(radius,.5,4.)
    return smoothstep(avg,-.03,.22)*(1-smoothstep(-worst,.28,1.0))


def material_plan(atlas, provenance, planned, mesh, cameras, inputs, sources, locked, feature, static_only=False):
    v, f, u = (mesh[k] for k in ("vertices", "faces", "uv"))
    wh = np.array(atlas.shape[1::-1])
    grid = np.rint(wh*min(1., 1024/max(wh))).astype(int)
    ids, a, b = atlas_raster(u, f, *grid)
    inside = ids >= 0
    normals = primary_normals(v, f)
    xyz, n = surface_samples(ids, a, b, inside, v, f, normals)
    base = cv2.resize(atlas, tuple(grid), interpolation=cv2.INTER_AREA).astype(np.float32)
    owner = cv2.resize(planned, tuple(grid), interpolation=cv2.INTER_NEAREST_EXACT).astype(np.int8)-1
    tags = cv2.resize(provenance, tuple(grid), interpolation=cv2.INTER_NEAREST_EXACT)
    owner[tags > 0] = (tags[tags > 0]-1) % 3
    owner[~inside] = -1
    colors, frames, score, semantic = [], [], [], []
    organ, protect = np.zeros(ids.shape, np.float32), np.zeros(ids.shape, np.float32)
    for i, (view, camera) in enumerate(zip(("F","L","R"), cameras)):
        xy, strict, relaxed = sample_camera(camera, xyz, n, False, .040, .105)
        mat = np.linalg.inv(camera.frame_to_native)
        frame = xy @ mat[:2, :2].T+mat[:2, 2]
        x, y = np.rint(frame).astype(int).T
        h, w = camera.depth.shape
        x, y = x.clip(0, w-1), y.clip(0, h-1)
        mask_path = inputs/f"hair_{view}.png"
        if digest(mask_path) != sources[view]["hair_mask_sha256"]:
            raise ValueError(f"{view}: hair exclusion belongs to a different source")
        with Image.open(mask_path) as im:
            hair = cv2.resize(np.array(im), (w, h), interpolation=cv2.INTER_NEAREST)
        # A foreground ribbon in one photograph is not evidence for colouring
        # the other side of a grazing silhouette.
        face_mask = cv2.resize(facial_mask(inputs,view,sources[view]["sha256"]), (w,h), interpolation=cv2.INTER_NEAREST)
        clear = cv2.distanceTransform(face_mask, cv2.DIST_L2, 5)
        classified = (clear[y,x] > 3) & (hair[y,x]==0)
        tissue = np.zeros(ids.shape,bool)
        tissue[inside] = classified
        semantic.append(tissue)
        eligible = np.isfinite(camera.mesh_depth[y, x]) & (camera.mask_distance[y, x] >= 5) & classified
        lm = np.asarray(sources[view]["landmarks68_native"]) @ mat[:2, :2].T + mat[:2, 2]
        hull = cv2.convexHull(np.rint(lm*16).astype(np.int32))
        region = cv2.fillConvexPoly(np.zeros((h,w),np.uint8), hull, 1, shift=4)
        face = (cv2.distanceTransform(1-region, cv2.DIST_L2, 5) < .20*np.ptp(lm[:, 1]))
        s = np.where(strict > 0, strict, .35*relaxed)*eligible*face[y, x]
        xy_map = np.zeros((*ids.shape, 2), np.float32)
        xy_map[inside] = frame
        frames.append(xy_map)
        quality = np.zeros(ids.shape, np.float32)
        quality[inside] = s
        score.append(quality)
        small = cv2.resize(camera.photo, None, fx=grid[0]/wh[0], fy=grid[1]/wh[1], interpolation=cv2.INTER_AREA)
        output = np.zeros_like(base)
        output[inside] = sample_rgb(small, (xy+.5)*small.shape[1::-1]/np.array(camera.photo.shape[1::-1])-.5)
        colors.append(output)
        if i == 0:
            organ[inside] = remap_field(feature, frame)*smoothstep(s, .01, .09)
            protect[inside] = remap_field(locked, frame)*smoothstep(s, .006, .04)
    scores = np.stack(score, axis=2)
    masks = (scores > np.maximum(.006, .045*scores.max(axis=2, keepdims=True)))
    scores *= masks
    overlap = masks.sum(axis=2) >= 2
    edge = source_boundary(owner) & overlap
    distance = cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2, 5)
    collar = 1-smoothstep(distance, 9., 48.)
    clearance = cv2.distanceTransform(overlap.astype(np.uint8), cv2.DIST_L2, 5)
    shared = smoothstep(clearance, 1., 7.)
    yy, xx = np.indices(ids.shape, dtype=np.float32)
    at = np.dstack((xx, yy))
    train = ((xx.astype(int)//13+2*(yy.astype(int)//13)) % 5 != 0).astype(np.float32)
    weights = np.stack([cv2.GaussianBlur(np.sqrt(s), (0,0), 6)*m for s,m in zip(score, masks.transpose(2,0,1))],axis=2)
    weights[...,0] *= 1.25
    weights /= np.maximum(weights.sum(axis=2, keepdims=True), 1e-8)
    shift = [np.zeros_like(at) for _ in range(3)]
    confidence = np.zeros(ids.shape, np.float32)
    flow_report = {}
    for i, name in ((1,"L"),(2,"R")):
        pair = masks[...,0] & masks[...,i]
        if static_only:
            flow, verified = np.zeros_like(at), np.zeros_like(shared)
            rec = {"applied":False,"reason":"static exposure only: incompatible independent photo and landmark evidence"}
        else:
            flow, verified, rec = matches(colors[0], colors[i], pair)
        flow_report[name] = rec
        side = weights[...,i]/np.maximum(weights[...,0]+weights[...,i], 1e-6)
        side = smoothstep(side,.18,.84)*(1-organ)
        use = pair & (weights[...,i] >= weights[...,3-i]) & (verified > 0)
        confidence[use] = verified[use]
        shift[0][use] = -flow[use]*side[use,None]*verified[use,None]
        shift[i][use] = flow[use]*(1-side[use,None])*verified[use,None]
    corrected, image_shift = [], []
    for i in range(3):
        loc = at+shift[i]
        good = map_image(masks[...,i].astype(np.float32),loc) > .999
        offset = map_image(frames[i],loc)-frames[i]
        good &= np.linalg.norm(offset, axis=2) < .045*max(cameras[i].depth.shape)
        corrected.append(np.where(good[...,None], map_image(colors[i],loc), colors[i]))
        image_shift.append(np.where(good[...,None],offset,0).astype(np.float32))
    levels, middle = [], []
    for i in range(3):
        delta = np.clip(corrected[i]-base,-60,60)
        mask = masks[...,i].astype(np.float32)*train
        broad = normalized_blur(delta,mask,16.)
        medium = normalized_blur(np.clip(delta-broad,-32,32),mask,2.)
        levels.append(broad)
        middle.append(medium)
    broad = sum(weights[...,i,None]*levels[i] for i in range(3))
    mid = sum(weights[...,i,None]*middle[i] for i in range(3))
    spread = sum(weights[...,i]*np.abs(middle[i]-mid).mean(axis=2) for i in range(3))
    change = np.clip(.65*broad+.90*mid*(1-smoothstep(spread,6.,16.))[...,None], -26, 26)
    flat = shared*collar*(1-protect)
    change *= flat[...,None]
    if static_only:
        change[:] = 0
    tone_gate = local_gain(base,base+change,colors,masks,weights,train,detail=False)
    change *= tone_gate[...,None]
    chosen = owner.copy()
    available = np.take_along_axis(masks, chosen.clip(0,2)[...,None],axis=2)[...,0]
    chosen[~available] = scores.argmax(axis=2)[~available]
    chosen[organ > .10] = 0
    alpha = np.maximum(organ, shared*collar*confidence)*(1-protect)
    if static_only:
        alpha[:] = 0
    alpha[~inside] = 0
    alpha *= smoothstep(np.take_along_axis(scores, chosen.clip(0,2)[...,None], axis=2)[...,0], .005, .045)
    chosen[alpha <= 0] = -1
    biases = [np.clip(normalized_blur(base+change-c, masks[...,i].astype(np.float32)*train, 17.),-22,22)
              for i,c in enumerate(corrected)]
    proposal = (base+change).copy()
    for i in range(3):
        if i == 0:
            # One intact frontal observation over brows/lips, not a deformed one.
            image_shift[i] *= (1-smoothstep(organ,.02,.45))[...,None]
            biases[i] *= 1-.64*organ[...,None]
        use = chosen==i
        target = corrected[i]
        if i==0:
            target = map_image(colors[0],at+shift[0]*(1-smoothstep(organ,.02,.45))[...,None])
        proposal[use] += alpha[use,None]*(target[use]+biases[i][use]-proposal[use])
    detail_gate = local_gain(base+change,proposal,colors,masks,weights,train,detail=True)
    alpha *= detail_gate
    flags = np.stack(semantic,axis=2)
    was_skin = np.take_along_axis(flags,owner.clip(0,2)[...,None],axis=2)[...,0]
    best = scores.argmax(axis=2)
    discrepancy = np.min(np.stack([np.where(masks[...,i], np.abs(colors[i]-base).mean(axis=2), np.inf)
                                   for i in range(3)]),axis=0)
    neutral = np.abs(base-105).max(axis=2)<3
    wrong_tissue = (~was_skin | neutral) & overlap & (discrepancy>17) & (scores.max(axis=2)>.045)
    rescue = smoothstep(cv2.distanceTransform(wrong_tissue.astype(np.uint8),cv2.DIST_L2,5),.4,3.0)*(1-protect)
    choose = rescue>alpha
    chosen[choose] = best[choose]
    alpha = np.maximum(alpha,rescue)
    for i in range(3):
        biases[i] *= 1-rescue[...,None]
        image_shift[i] *= 1-rescue[...,None]
    chosen[alpha<=0] = -1
    stats = {"control_wh": grid.tolist(), "overlap_cells": int(overlap.sum()), "source_boundary_cells": int(edge.sum()),
             "reciprocal_matches": flow_report, "validated_native_detail_cells": int((alpha>.5).sum()),
             "wrong_tissue_rescue_cells": int((rescue>.5).sum()), "unverified_detail_locked": static_only,
             "validated_tone_cells": int((np.abs(change).max(axis=2)>.5).sum())}
    return dict(owner=chosen, alpha=alpha, delta=change, shifts=image_shift, biases=biases, stats=stats)


def bake_overlap(atlas, provenance, plan, mesh, cameras, gutter):
    vertices, faces, uv = (mesh[k] for k in ("vertices", "faces", "uv"))
    normals = primary_normals(vertices, faces)
    h, w = atlas.shape[:2]
    ch, cw = plan["owner"].shape
    xy_uv = ((uv*[1,-1]+[0,1])*[w,h]-.5).astype(np.float32)
    y = xy_uv[faces,1]
    low, high = y.min(axis=1), y.max(axis=1)
    occupied = np.zeros((h,w), np.uint8)
    result = np.empty_like(atlas)
    labels = provenance.copy()
    counts = np.zeros(3, np.int64)
    changed = rejected = 0
    for top in range(0,h,80):
        stop = min(top+80,h)
        rows = np.s_[top:stop]
        subset = faces[(high>=top) & (low<stop)]
        if not len(subset):
            continue
        ids,a,b,_,_ = rasterize(xy_uv-[0,top],subset,w,stop-top,np.empty(0,np.float32))
        inside = ids>=0
        occupied[rows] = inside
        if not inside.any():
            continue
        gy,gx = np.indices(ids.shape, dtype=np.float32)
        maps = np.dstack(((gx+.5)*cw/w-.5,(gy+top+.5)*ch/h-.5))
        chosen = cv2.remap(plan["owner"],maps,None,cv2.INTER_NEAREST)
        alpha = map_image(plan["alpha"],maps)
        previous = atlas[rows].astype(np.float32)
        color = previous+map_image(plan["delta"],maps)
        for i,camera in enumerate(cameras):
            use = inside & (chosen==i) & (alpha > .002)
            if not use.any():
                continue
            xyz,n = surface_samples(ids,a,b,use,vertices,subset,normals)
            proj, strict, relaxed = sample_camera(camera,xyz,n,False,.040,.105)
            strength = np.where(strict>0,strict,.35*relaxed)
            shift = map_image(plan["shifts"][i],maps)[use]
            inv = np.linalg.inv(camera.frame_to_native)
            frame = proj @ inv[:2,:2].T+inv[:2,2]
            dest = frame+shift
            dh,dw = camera.depth.shape
            x0,y0 = np.rint(frame).astype(int).T
            x1,y1 = np.rint(dest).astype(int).T
            safe = (x1>=0)&(x1<dw)&(y1>=0)&(y1<dh)
            x0,x1,y0,y1 = x0.clip(0,dw-1),x1.clip(0,dw-1),y0.clip(0,dh-1),y1.clip(0,dh-1)
            z0,z1 = camera.mesh_depth[y0,x0],camera.mesh_depth[y1,x1]
            safe &= (strength>.004) & (camera.mask_distance[y1,x1]>=3) & np.isfinite(z0)&np.isfinite(z1)
            safe &= np.abs(np.where(np.isfinite(z0),z0,0)-np.where(np.isfinite(z1),z1,0)) < .023*camera.depth[y0,x0]
            rejected += int((~safe).sum())
            py,px = np.nonzero(use)
            py,px = py[safe],px[safe]
            if not len(px):
                continue
            native = proj[safe]+shift[safe]@camera.frame_to_native[:2,:2].T
            target = sample_rgb(camera.photo,native)+map_image(plan["biases"][i],maps)[py,px]
            weight = alpha[py,px]
            color[py,px] += weight[:,None]*(target-color[py,px])
            labels[top+py,px] = np.where(weight>=.999,i+1,i+4)
            counts[i] += len(px)
        byte = np.rint(color[inside]).clip(0,255).astype(np.uint8)
        changed += int(np.any(atlas[rows][inside]!=byte,axis=1).sum())
        result[rows][inside] = byte
    # Only the retained measured UV island and a sampling gutter survive.
    # Do not let discarded scalp/fixture texels bleed into the open edge at mip levels.
    labels[occupied==0] = 0
    result[occupied==0] = 105
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*gutter+1, 2*gutter+1))
    band = cv2.dilate(occupied,kernel)-occupied
    for top in range(0,h,192):
        stop = min(h,top+192)
        active = band[top:stop]>0
        if not active.any():
            continue
        start,end = max(0,top-gutter-2),min(h,stop+gutter+2)
        mask = occupied[start:end]
        _, numbers = cv2.distanceTransformWithLabels(1-mask,cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
        lut = np.zeros((int(numbers.max())+1,3), np.uint8)
        lut[numbers[mask>0]] = result[start:end][mask>0]
        result[top:stop][active] = lut[numbers[top-start:stop-start][active]]
    return result, labels, dict(plan["stats"], changed_measured_texels=changed, native_detail_texels=counts.tolist(),
                                rejected_native_samples=rejected, retained_uv_texels=int(occupied.sum()),
                                gutter_texels=int(band.sum()), material_over_missing_crown=False)
