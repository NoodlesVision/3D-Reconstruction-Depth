"""Fit two effective cameras and one bounded local surface against original photo detail."""

import json
import shutil

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from beining_inputs import VIEWS, write_json
from face_refinement_quality import verify_local_geometry
from texture_head_case9 import project, rasterize, smoothstep


def shape_fields(xy, points):
    eye = np.mean([np.linalg.norm(points[i]-points[i+3]) for i in (36, 42)])
    if not np.isfinite(eye) or eye < 5:
        raise ValueError("Expected measurable frontal eye landmarks")
    fields = []
    for i, ids in enumerate((slice(36, 42), slice(42, 48), slice(29, 36))):
        x, y = ((xy-points[ids].mean(0))/eye).T
        sx, sy = (1.15, .84) if i < 2 else (1.04, .90)
        weight = 1-smoothstep(np.hypot(x/sx, y/sy), .5, 1.35)
        fields.extend((weight, weight*x, weight*y))
    return np.column_stack(fields)


def photo_pyramid(photo, size):
    with Image.open(photo) as im:
        gray = np.asarray(im.convert("L").resize(tuple(size), Image.Resampling.LANCZOS), dtype=np.float32)
    bands = []
    for sigma in (3., 1.4, .7):
        band = cv2.GaussianBlur(gray, (0, 0), sigma)-cv2.GaussianBlur(gray, (0, 0), 4*sigma+1)
        power = cv2.GaussianBlur(band**2, (0, 0), 4*sigma+2)
        bands.append(np.clip(band/np.sqrt(power+5.), -3., 3.))
    return bands


def bilinear(im, pixels):
    # Continuous sampling is required for the finite-difference pose Jacobian.
    x, y = pixels.T
    i, j = np.floor(x).astype(int).clip(0, im.shape[1]-2), np.floor(y).astype(int).clip(0, im.shape[0]-2)
    a, b = (x-i).clip(0, 1), (y-j).clip(0, 1)
    return (1-b)*((1-a)*im[j, i]+a*im[j, i+1])+b*((1-a)*im[j+1, i]+a*im[j+1, i+1])


def adjusted_pose(params, prior, center):
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_rotvec(params[:3]).as_matrix() @ prior[:3, :3]
    pose[:3, 3] = center @ prior[:3, :3].T + prior[:3, 3]+params[3:6]-pose[:3, :3]@center
    return pose


def fit_surface(mesh, cameras, sources, photos):
    vv, ff = mesh["vertices"], mesh["faces"]
    bands, points, depths = {}, {}, {}
    for v in VIEWS:
        c = cameras[v]
        frame = np.array(c["frame_from_native"])
        points[v] = np.asarray(sources[v]["landmarks68_native"]) @ frame[:2, :2].T+frame[:2, 2]
        bands[v] = photo_pyramid(photos/f"{v}_img_cross.jpg", c["frame_size_wh"])
        xy, z = project(vv, np.array(c["intrinsics"]), np.array(c["world_to_camera"]))
        depths[v] = rasterize(xy.astype(np.float32), ff, *c["frame_size_wh"], z.astype(np.float32))[3]
    front = cameras["F"]
    kf, ef = np.array(front["intrinsics"]), np.array(front["world_to_camera"])
    inv = np.linalg.inv(ef)
    p, depth = points["F"], depths["F"]
    hull = cv2.convexHull(np.rint(p).astype(np.int32))
    area = cv2.fillConvexPoly(np.zeros(depth.shape, np.uint8), hull, 1)
    iy, ix = np.nonzero(np.isfinite(depth) & (area > 0))
    pixels = np.column_stack((ix, iy))
    rays = np.column_stack((pixels, np.ones(len(ix)))) @ np.linalg.inv(kf).T
    xyz = depth[iy, ix, None]*rays
    weights = shape_fields(pixels, p)
    rng = np.random.default_rng(741)
    sets = []
    for v in ("L", "R"):
        c = cameras[v]
        k = np.array(c["intrinsics"])
        prior = np.array(c["world_to_camera"]) @ inv
        xy, z = project(xyz, k, prior)
        sx, sy = np.rint(xy).astype(int).T
        sd = depths[v]
        d = sd[sy.clip(0, sd.shape[0]-1), sx.clip(0, sd.shape[1]-1)]
        valid = np.all((xy > 6) & (xy < np.array(sd.shape[::-1])-7), axis=1)
        valid &= np.isfinite(d) & (np.abs(z-d) < .003*z)
        start, far, sign = (42, 0, 1) if v == "L" else (36, 3, -1)
        hull = cv2.convexHull(np.rint(p[start:start+6]*16).astype(np.int32))
        lids = cv2.fillConvexPoly(np.ones(depth.shape, np.uint8), hull, 0, shift=4)
        near = cv2.distanceTransform(lids, cv2.DIST_L2, 5)[iy, ix] < .27*np.linalg.norm(p[start+3]-p[start])
        nose = (weights[:, 6] > .82) & ((ix-p[30, 0])*sign > -6)
        labels = np.where(near, 1, np.where(nose, 2, 0))
        valid &= weights[:, far] < .6
        samples = []
        for g, n in enumerate((2200, 2400, 2400)):
            ids = np.flatnonzero(valid & (labels == g))
            samples.append(rng.choice(ids, min(n, len(ids)), replace=False))
        i = np.concatenate(samples)
        x, y, groups = ix[i], iy[i], labels[i]
        hold = (x//14 + 2*(y//14)) % 4 == 0
        if any(min((hold & (groups == g)).sum(), (~hold & (groups == g)).sum()) < 50 for g in range(3)):
            return None, {"applied": False, "reason": f"{v}: insufficient independent feature samples"}
        sets.append((k, prior, xyz[i], rays[i], weights[i], x, y, groups, hold, np.median(xyz[i], axis=0)))
    bounds = np.r_[([.10]*3+[.028, .028, .05])*2, [.020, .024, .024]*3]
    params = np.zeros(len(bounds))
    for stage in range(3):
        training = []
        for v, (k, prior, pts, ray, w, x, y, g, hold, center) in zip(("L", "R"), sets):
            use = ~hold
            training.append((k, prior, pts[use], ray[use], w[use], np.choose(g[use], [.65, 2.4, 1.]),
                             center, bands["F"][stage][y[use], x[use]], bands[v][stage]))

        def loss(a):
            errors = []
            for i, (k, prior, pts, ray, w, strength, center, target, im) in enumerate(training):
                pose = adjusted_pose(a[6*i:6*i+6], prior, center)
                xy = project(pts+ray*(w@a[12:])[:, None], k, pose)[0]
                errors.append((bilinear(im, xy)-target)*strength)
            return np.concatenate(errors+[1.7*a/bounds])

        opt = least_squares(loss, params, bounds=(-bounds, bounds), loss="soft_l1", f_scale=1.5,
                            max_nfev=90, x_scale=bounds, ftol=1e-5)
        if not opt.success:
            return None, {"applied": False, "reason": f"photometric fit did not converge at scale {stage}"}
        params = opt.x
    report = {"applied": False, "held_out_14px_blocks": {}}
    poses, gains = {}, []
    for i, (k, prior, pts, ray, w, x, y, groups, hold, center) in enumerate(sets):
        v = ("L", "R")[i]
        pose = adjusted_pose(params[6*i:6*i+6], prior, center)
        poses[v] = pose @ ef
        q0 = project(pts, k, prior)[0]
        q1 = project(pts+ray*(w@params[12:])[:, None], k, pose)[0]
        row = {}
        for g, name in enumerate(("surround", "eye", "nose")):
            use = hold & (groups == g)
            ref = bands["F"][-1][y[use], x[use]]
            vals = []
            for xy in (q0, q1):
                measured = bilinear(bands[v][-1], xy[use])
                if min(np.std(ref), np.std(measured)) < .05:
                    return None, {"applied": False, "reason": f"{v}/{name}: insufficient photo detail to validate"}
                vals.append(float(np.corrcoef(ref, measured)[0, 1]))
            row[name] = {"pixels": int(use.sum()), "correlation": vals}
            gains.append(vals[1]-vals[0])
        report["held_out_14px_blocks"][v] = row
    if min(gains) < -.025 or np.mean(gains) < .05 or min(np.mean(gains[1:3]), np.mean(gains[4:6])) < .025:
        report["reason"] = "insufficient held-out cross-photo improvement"
        return None, report
    xy, z = project(vv, kf, ef)
    # Move adjoining sides of a surface fold together. A pixelwise Z-buffer mask
    # at vertices would tear the nasal fold where projected visibility switches.
    facial_z = xyz[np.max(weights[:, ::3], axis=1) > .05, 2]
    rear = np.quantile(facial_z, .999)
    volume = 1-smoothstep(z, rear, rear+.12*np.median(facial_z))
    dz = (shape_fields(xy, p) @ params[12:])*volume
    dz[np.unique(ff[mesh["crown_face_mask"]])] = 0.
    local = vv @ ef[:3, :3].T+ef[:3, 3]
    refined = vv+dz[:, None]*(local/z[:, None] @ inv[:3, :3].T)
    audit = verify_local_geometry(vv, refined, ff, dz == 0)
    report["geometry_checks"] = audit
    if not audit["accepted"] or audit["counts"]["moved_unprotected_boundary_vertices"]:
        report["reason"] = "candidate changes mesh topology, shape bounds or an open boundary"
        return None, report
    if not np.allclose(project(refined, kf, ef)[0], xy, atol=1e-8, rtol=0):
        raise ValueError("Frontal projection changed during a ray-depth fit")
    report.update(applied=True, frontal_projection_fixed=True, depth_coefficients=params[12:].tolist())
    return (refined, poses), report


def apply_surface_fit(mesh, cameras, sources, photos, depth, destination, alignment):
    solution, audit = fit_surface(mesh, cameras, sources, photos)
    alignment["photometric_surface_fit"] = audit
    if solution is None:
        return depth
    mesh["vertices"], poses = solution
    return install_projectors(cameras, depth, destination, alignment, poses, "held-out photometric 3D surface and camera fit")


def install_projectors(cameras, depth, destination, alignment, poses, method):
    front = np.array(cameras["F"]["world_to_camera"])
    metadata = json.loads((depth/"report.json").read_text())
    destination.mkdir()
    for v in VIEWS:
        if v not in poses:
            shutil.copyfile(depth/f"{v}.npz", destination/f"{v}.npz")
            continue
        pose = poses[v]
        old = alignment["sides"].get(v, {})
        fit = {"applied": True, "method": method,
               "depth_scale": old.get("depth_scale", 1.), "side_from_front": (pose @ np.linalg.inv(front)).tolist(),
               "prior_registration": old}
        alignment["sides"][v] = fit
        with np.load(depth/f"{v}.npz", allow_pickle=False) as archive:
            values = dict(archive)
        values["world_to_camera"] = pose
        np.savez_compressed(destination/f"{v}.npz", **values)
        center = np.linalg.solve(pose[:3, :3], -pose[:3, 3])
        cameras[v].update(world_to_camera=pose.tolist(), center_in_front=(center@front[:3, :3].T+front[:3, 3]).tolist())
    alignment["applied"] = True
    metadata.update(registration=alignment, pose_source="DA3 and validated head-only registration against the reconstructed surface")
    write_json(destination/"report.json", metadata)
    return destination
