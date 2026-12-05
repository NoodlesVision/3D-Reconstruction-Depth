"""Repair lateral forehead texture seams on the measured surface."""

import cv2
import numpy as np

from anchor_front_head_texture import remap_field
from audit_beining_material import masked_comparison
from audit_head_fusion import filtered_render, mip_chain, screen_surface, transition_check
from beining_inputs import VIEWS
from beining_overlap import facial_mask
from harmonize_head_texture import normalized_blur, source_boundary, surface_samples
from texture_head_case9 import UNOBSERVED, primary_normals, project, rasterize, sample_camera, sample_rgb, smoothstep


def forehead_weight(points, landmarks, direction):
    a, b = [landmarks[i:i+6].mean(0) for i in (36, 42)]
    axis = b-a
    span = np.linalg.norm(axis)
    if not np.isfinite(span) or span < 10:
        raise ValueError("No reliable interocular span for forehead refinement")
    across = axis/span
    down = np.array([-across[1], across[0]])
    local = (points-(a+b)/2)/span
    lateral, height = local @ across, -(local @ down)
    return smoothstep(direction*lateral, .34, .60)*smoothstep(height, .27, .49)


def approve_forehead(stats, donor, seam, handoff):
    if donor not in stats or "F" not in stats or handoff["pixel_pairs"] < 30:
        return False
    before, after = handoff["gradient_error_p90"]
    return (
        after <= before
        and seam["band_residual"][1] <= .92*seam["band_residual"][0]
        and seam["rgb_mae"][1] <= .95*seam["rgb_mae"][0]
        and seam["detail_correlation"][1] >= seam["detail_correlation"][0]-.02
        and all(m["rgb_mae"][1] <= m["rgb_mae"][0]+max(1.25, .12*m["rgb_mae"][0])
                and m["band_residual"][1] <= m["band_residual"][0]+max(.75, .12*m["band_residual"][0])
                and m["detail_correlation"][1] >= m["detail_correlation"][0]-.02
                for m in stats.values())
    )


def held_out(uv, wh):
    """Reserve the same surface blocks in every capture view."""
    x, y = np.floor((uv + .5) * 128 / wh).astype(np.int32).transpose(2, 0, 1)
    return (x + 2*y) % 5 == 0


def measure_forehead(photo, supported, original, candidate, fixed):
    if fixed.sum() < 140:
        return None
    return masked_comparison(photo, (original, candidate), supported, fixed)


def facing_camera(camera, points, normals):
    center = -camera.world_to_camera[:3, 3] @ camera.world_to_camera[:3, :3]
    ray = center-points
    return np.einsum("ij,ij->i", ray, normals) / np.maximum(np.linalg.norm(ray, axis=1), 1e-8)


def frontal_hairline_field(hair, landmarks):
    """Feather around the photographed hairline and the upper forehead."""
    left, right = [landmarks[i:i + 6].mean(axis=0) for i in (36, 42)]
    span = np.linalg.norm(right - left)
    if not np.isfinite(span) or span < 10 or not hair.any():
        return np.zeros(hair.shape, np.float32)
    tangent = (right - left) / span
    up = np.array([tangent[1], -tangent[0]])
    y, x = np.indices(hair.shape, dtype=np.float32)
    local = (np.stack((x, y), axis=-1) - (left + right) * .5) / span
    across, above = local @ tangent, local @ up
    outside = cv2.distanceTransform((~hair).astype(np.uint8), cv2.DIST_L2, 5) / span
    inside = cv2.distanceTransform(hair.astype(np.uint8), cv2.DIST_L2, 5) / span
    weight = (smoothstep(above, .44, .72) * (1 - smoothstep(above, 1.64, 1.97))
              * (1 - smoothstep(np.abs(across), .67, 1.03))
              * (1 - smoothstep(outside, .32, .64)) * (1 - smoothstep(inside, .17, .43)))
    return weight.astype(np.float32)


def anchor_frontal_hairline(atlas, mesh, front, field):
    """Keep native strands from one projected photo across the hair-to-skin transition."""
    vertices, faces, uv = (mesh[key] for key in ("vertices", "faces", "uv"))
    frame, _ = project(vertices, front.intrinsics, front.world_to_camera)
    region = remap_field(field, frame) > .002
    affected = faces[region[faces].any(axis=1) & ~mesh["crown_face_mask"]]
    if not len(affected):
        return atlas, None, {"applied": False, "reason": "No visible frontal hairline region"}
    wh = np.array(atlas.shape[1::-1])
    pos = ((uv * [1, -1] + [0, 1]) * wh - .5).astype(np.float32)
    bounds = pos[affected.ravel()]
    lo = np.maximum(0, np.floor(bounds.min(axis=0)).astype(int))
    hi = np.minimum(wh, np.ceil(bounds.max(axis=0)).astype(int) + 1)
    ids, a, b, _, overlap = rasterize(pos - lo, affected, *(hi - lo), np.empty(0, np.float32))
    if overlap:
        raise ValueError("Overlapping UV interiors in the frontal hairline")
    normals = primary_normals(vertices, faces)
    result = atlas.copy()
    anchored = np.zeros(atlas.shape[:2], dtype=bool)
    changed = 0
    for top in range(0, len(ids), 64):
        block = np.s_[top:top + 64]
        valid = ids[block] >= 0
        if not valid.any():
            continue
        points, directions = surface_samples(ids[block], a[block], b[block], valid, vertices, affected, normals)
        frame, _ = project(points, front.intrinsics, front.world_to_camera)
        xy, quality, _ = sample_camera(front, points, directions, False, .04, .105)
        strength = remap_field(field, frame) * smoothstep(quality, .018, .12)
        keep = strength > .003
        rows, cols = np.nonzero(valid)
        y, x = rows[keep] + lo[1] + top, cols[keep] + lo[0]
        if not len(y):
            continue
        previous = atlas[y, x].astype(np.float32)
        donor = sample_rgb(front.photo, xy[keep])
        replacement = np.rint(previous + strength[keep, None] * (donor - previous)).clip(0, 255).astype(np.uint8)
        result[y, x] = replacement
        anchored[y, x] = strength[keep] >= .95
        changed += int(np.count_nonzero(np.any(replacement != previous, axis=1)))
    return result, anchored, {"applied": bool(changed), "changed_texels": changed,
                              "frontal_core_texels": int(anchored.sum())}


def validate_patch(patch, views, side, direction, landmarks, ready, distance, owner, *, reprojection=False):
    levels = mip_chain(patch)
    screen_uv, seen, supported, _, photo, old, held, _ = views[side]
    repaired_side = filtered_render(levels, screen_uv, seen, charts=seen)
    strip = measure_forehead(photo, supported, old, repaired_side, ready & (distance < 18.) & held)
    measurements, full_angle = {}, {}
    for name, (tex, on, valid, points, picture, original, reserved, cosine) in views.items():
        field = np.zeros(on.shape, np.float32)
        field[on] = forehead_weight(points, landmarks, direction)
        repaired = repaired_side if name == side else filtered_render(levels, tex, on, charts=on)
        fixed = valid & (field > .28) & reserved
        if reprojection and name != side:
            all_visible = measure_forehead(picture, valid, original, repaired, fixed)
            if all_visible is not None:
                full_angle[name] = all_visible
            # Glancing rays can stretch skin detail and differ in exposure.
            # Use the clear shared surface for the cross-view detail check.
            fixed &= cosine > .45
        measure = measure_forehead(picture, valid, original, repaired, fixed)
        if measure is not None:
            measurements[name] = measure
    handoff = transition_check(photo, [old, repaired_side], owner+1, ready)
    passed = strip is not None and approve_forehead(measurements, side, strip, handoff)
    report = {"applied": passed, "reserved_views": measurements, "source_handoff": handoff,
              "reserved_seam_strip": strip}
    if reprojection:
        report["cross_view_minimum_view_cosine"] = .45
        report["all_angle_cross_views"] = full_angle
        passed &= all(measure["rgb_mae"][1] <= measure["rgb_mae"][0] + max(1.5, .16*measure["rgb_mae"][0])
                      and measure["band_residual"][1] <= measure["band_residual"][0]+1.25
                      and measure["detail_correlation"][1] >= measure["detail_correlation"][0]-.02
                      for measure in full_angle.values())
        report["applied"] = passed
    return passed, report


def refine_forehead(atlas, provenance, planned, mesh, cameras, inputs, sources, locked):
    vertices, faces, uv = (mesh[k] for k in ("vertices", "faces", "uv"))
    wh = np.array(atlas.shape[1::-1])
    front = cameras[0]
    transform = np.linalg.inv(front.frame_to_native)
    front_landmarks = np.asarray(sources["F"]["landmarks68_native"]) @ transform[:2, :2].T + transform[:2, 2]
    kf, ef = front.intrinsics, front.world_to_camera
    norms = primary_normals(vertices, faces)
    pos = ((uv*[1, -1]+[0, 1])*wh-.5).astype(np.float32)
    before_levels = mip_chain(atlas)
    views = {}
    for name, cam in zip(VIEWS, cameras):
        size = cam.depth.shape[::-1]
        shot = {"intrinsics": cam.intrinsics, "world_to_camera": cam.world_to_camera}
        ids, xy, xyz, _ = screen_surface(vertices, faces, uv, faces, wh, shot, size, front_only=True)
        seen = ids >= 0
        projected = project(xyz, kf, ef)[0]
        photos = cv2.resize(cam.photo, size, interpolation=cv2.INTER_AREA)
        face = cv2.resize(facial_mask(inputs,name,sources[name]["sha256"]), size, interpolation=cv2.INTER_NEAREST)>0
        rendered = filtered_render(before_levels, xy, seen, charts=seen)
        used = np.max(np.abs(rendered.astype(np.int16)-UNOBSERVED),axis=2)>5
        supported = seen & face & (cam.mask_distance>4) & used
        cosine = np.zeros(seen.shape, np.float32)
        cosine[seen] = facing_camera(cam, xyz, norms[faces[ids[seen]]].mean(axis=1))
        views[name] = (xy, seen, supported, projected, photos, rendered, held_out(xy, wh), cosine)
    del before_levels
    report = {}
    result = atlas
    vertex_frame = project(vertices,kf,ef)[0]
    _, _, front_support, _, front_photo, front_old, front_held, _ = views["F"]
    front_coverage = front_support.astype(np.float32)
    front_train = (front_support & ~front_held).astype(np.float32)
    front_residual = normalized_blur(np.clip(front_photo.astype(np.float32)-front_old,-42,42),front_train,3.)
    front_clearance = cv2.distanceTransform(front_support.astype(np.uint8), cv2.DIST_L2, 5)
    front_light = normalized_blur(front_photo.astype(np.float32), front_train, 20.)
    for side, direction, cam in zip(VIEWS[1:], (1, -1), cameras[1:]):
        screen_uv, seen, supported, uv_front, photo, old, held, _ = views[side]
        weight_image = np.zeros(seen.shape, np.float32)
        weight_image[seen] = forehead_weight(uv_front, front_landmarks, direction)
        clearance = cv2.distanceTransform(supported.astype(np.uint8), cv2.DIST_L2, 5)
        ready = (weight_image>.03) & (clearance>7)
        if ready.sum()<400:
            report[side] = {"applied":False, "reason":"insufficient observed lateral skin"}
            continue
        x,y = np.rint(screen_uv).astype(int).transpose(2,0,1)
        px,py = np.floor((screen_uv+.5)*planned.shape[::-1]/wh).astype(int).transpose(2,0,1)
        owner = planned[py.clip(0,planned.shape[0]-1),px.clip(0,planned.shape[1]-1)].astype(np.int8)-1
        tags = provenance[y.clip(0,wh[1]-1),x.clip(0,wh[0]-1)]
        owner[tags>0] = (tags[tags>0]-1)%3
        owner[~supported | ((owner != 0) & (owner != VIEWS.index(side)))] = -1
        seam = source_boundary(owner)&ready
        if seam.sum()<30:
            report[side] = {"applied":False, "reason":"insufficient existing source-boundary evidence"}
            continue
        distance = cv2.distanceTransform((~seam).astype(np.uint8), cv2.DIST_L2, 5)
        train = (supported & ~held).astype(np.float32)
        side_light = normalized_blur(photo.astype(np.float32), train, 20.)
        residual = photo.astype(np.float32)-old
        slow = normalized_blur(np.clip(residual,-42,42),train,15.)
        band = normalized_blur(np.clip(residual-slow,-32,32),train,1.5)
        correction = .75*slow + 1.45*band
        np.clip(correction,-40,40,out=correction)
        correction *= (1-smoothstep(distance,12.,38.))[...,None]

        potential = forehead_weight(vertex_frame,front_landmarks,direction)>.001
        affected = faces[potential[faces].any(axis=1)]
        if not len(affected):
            report[side] = {"applied":False, "reason":"no UV faces in the lateral patch"}
            continue
        bounds = pos[affected.ravel()]
        lo = np.maximum(0,np.floor(bounds.min(0)).astype(int))
        hi = np.minimum(wh,np.ceil(bounds.max(0)).astype(int)+1)
        ids,a,b,_,overlap = rasterize(pos-lo,affected,*(hi-lo),np.empty(0,np.float32))
        if overlap:
            raise ValueError("Overlapping UV interiors in the lateral forehead")
        patch = result.copy()
        reprojected = result.copy()
        reassigned = provenance.copy()
        changed = rebaked = 0
        photo_to_frame = np.linalg.inv(cam.frame_to_native)
        for top in range(0,len(ids),80):
            sl = slice(top,top+80)
            active = ids[sl]>=0
            if not active.any():
                continue
            xyz,n = surface_samples(ids[sl],a[sl],b[sl],active,vertices,affected,norms)
            frame = project(xyz,kf,ef)[0]
            region = forehead_weight(frame,front_landmarks,direction)*(1-remap_field(locked,frame))
            native,strict,relaxed = sample_camera(cam,xyz,n,False,.055,.12)
            score = np.where(strict>0,strict,.45*relaxed)
            local = native @ photo_to_frame[:2,:2].T + photo_to_frame[:2,2]
            side_clear = remap_field(clearance,local)
            weight = region*smoothstep(score,.003,.035)*smoothstep(side_clear,3.,10.)
            if not (weight>.002).any():
                continue
            py,px = np.nonzero(active)
            y,x = py+lo[1]+top,px+lo[0]
            original = result[y,x]
            use = (weight>.002) & (np.max(np.abs(original.astype(np.int16)-UNOBSERVED),axis=1)>5)
            if not use.any():
                continue
            delta = remap_field(correction,local[use])
            _, fs, fr = sample_camera(front,xyz[use],n[use],True,.055,.12)
            front_quality = np.where(fs>0,fs,.45*fr)
            front_weight = (remap_field(front_coverage,frame[use])
                            *smoothstep(front_quality,.008,.075))
            fit_front = remap_field(front_residual,frame[use])
            # Strong frontal evidence limits a change to the shared direction of improvement.
            compatible = np.clip(delta,np.minimum(0,fit_front),np.maximum(0,fit_front))
            delta = weight[use,None]*(delta+front_weight[:,None]*(compatible-delta))
            yy,xx = y[use],x[use]
            patch[yy,xx] = np.rint(original[use]+delta).clip(0,255).astype(np.uint8)
            changed += int(np.any(patch[yy,xx]!=original[use],axis=1).sum())

            _, fs, fr = sample_camera(front, xyz[use], n[use], False, .055, .12)
            fscore = np.where(fs>0,fs,.45*fr)
            share = score[use]/np.maximum(score[use]+fscore,1e-7)
            frontal_facing = facing_camera(front, xyz[use], n[use])
            frontal_clear = remap_field(front_clearance, frame[use])
            preserve = smoothstep(frontal_facing,.35,.60)*smoothstep(frontal_clear,4.,12.)
            alpha = region[use]*smoothstep(share,.47,.71)*(1-preserve)
            alpha *= smoothstep(score[use],.006,.057)*smoothstep(side_clear[use],4.,16.)
            # The dominant side photo supplies detail. Match broad exposure
            # across the visible overlap and feather into frontal skin.
            light = np.clip(remap_field(front_light,frame[use])-remap_field(side_light,local[use]),-47,47)
            balance = .60*smoothstep(frontal_facing,.06,.44)*smoothstep(frontal_clear,3.,12.)
            donor = sample_rgb(cam.photo,native[use])+balance[:,None]*light
            rgb = np.rint(original[use]+alpha[:,None]*(donor-original[use])).clip(0,255).astype(np.uint8)
            reprojected[yy,xx] = rgb
            modified = np.any(rgb!=original[use],axis=1)
            rebaked += int(modified.sum())
            dominant = modified & (alpha >= .5)
            label = VIEWS.index(side)+1
            reassigned[yy[dominant],xx[dominant]] = np.where(alpha[dominant]>=.999,label,label+3)

        if not (changed or rebaked):
            report[side] = {"applied":False, "reason":"no supported color correction"}
            continue
        for candidate, tags, count, method in ((reprojected, reassigned, rebaked, "side_photo_reprojection"),
                                               (patch, provenance, changed, "local_exposure")):
            if not count:
                continue
            passed, audit = validate_patch(candidate, views, side, direction, front_landmarks, ready, distance, owner,
                                           reprojection=method == "side_photo_reprojection")
            audit.update(method=method, existing_source_boundary_pixels=int(seam.sum()))
            if passed:
                audit["retouched_texels"] = count
                result, provenance = candidate, tags
                report[side] = audit
                break
            audit["reason"] = "held-out lateral or other capture view did not pass"
            report.setdefault(side, audit)
    return result, provenance, report
