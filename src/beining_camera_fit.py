"""Use same-capture anatomy to recover grossly misregistered DA3 side views."""

import json
import shutil

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from beining_facemesh import FaceMeshNotObserved, MODEL_SHA, load_model, observations, stable_ids
from beining_inputs import VIEWS, write_json


SCREEN = [27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 39, 42, 45, 48, 51, 54, 57, 62, 66]


def landmark_sets(view):
    near, opposite, brow = (42, 39, 22) if view == "L" else (36, 42, 17)
    train = [near, near+3, brow, brow+3, 27, 30, 33, 48, 54, 51, opposite]
    hold = [near+1, near+4, brow+2, brow+4, 28, 29, 35 if view == "L" else 31, 52, 56, 57, 8]
    return train, hold


def local_observations(path, source, required):
    with np.load(path, allow_pickle=False) as data:
        pose, k, frame = (data[key] for key in ("world_to_camera", "intrinsics", "native_to_frame"))
        xy = np.asarray(source["landmarks68_native"]) @ frame[:2, :2].T + frame[:2, 2]
        x, y = xy.astype(np.float32).T
        z = cv2.remap(data["depth"], x[:, None], y[:, None], cv2.INTER_LINEAR).ravel()
        wh = data["depth"].shape[::-1]
    valid = np.isfinite(z) & (z > 0) & ((xy >= 0) & (xy <= np.array(wh)-1)).all(axis=1)
    if not valid[required].all():
        raise ValueError(f"{path.name}: a required calibration landmark has no valid in-frame depth")
    z[~valid] = np.nan
    points = (np.column_stack((xy, np.ones(len(xy)))) @ np.linalg.inv(k).T) * z[:, None]
    return points, xy, k, pose, max(wh)


def projection(points, k):
    image = points @ k.T
    if np.any(image[:, 2] <= 0):
        raise ValueError("Anatomical registration projects behind a camera")
    return image[:, :2] / image[:, 2:]


def paired_errors(front, side, pose, scale, ids):
    x, u, k = front[:3]
    y, v, h = side[:3]
    r, t = pose[:3, :3], pose[:3, 3]
    forward = x[ids] @ r.T + t
    backward = (scale * y[ids] - t) @ r
    dz = (forward[:, 2] - scale*y[ids, 2]) * h[0, 0] / np.median(y[ids, 2])
    return projection(forward, h) - v[ids], projection(backward, k) - u[ids], dz


def medians(errors):
    return np.array([np.median(np.linalg.norm(e, axis=1)) for e in errors[:2]])


def fit_side(front, side, view):
    x, _, _, f, frame_side = front
    y, _, _, camera, _ = side
    train, hold = landmark_sets(view)
    prior = camera @ np.linalg.inv(f)
    width = np.ptp(x[[0, 16], 0])
    center_f, center_s = np.median(x[train], axis=0), np.median(y[train], axis=0)

    def heldout(pose, scale):
        return medians(paired_errors(front, side, pose, scale, hold))

    def solve(with_scale):
        def unpack(a):
            pose = np.eye(4)
            pose[:3, :3] = Rotation.from_rotvec(a[:3]).as_matrix() @ prior[:3, :3]
            scale = np.exp(a[6]) if with_scale else 1.
            pose[:3, 3] = scale*center_s + width*a[3:6] - pose[:3, :3] @ center_f
            return pose, scale

        def residual(a):
            forward, backward, dz = paired_errors(front, side, *unpack(a), train)
            return np.concatenate([forward.ravel(), backward.ravel(), .35*dz, 4*a[:3], a[3:6], 8*a[6:]])

        bounds = np.array([.90]*3 + [1.2]*3 + ([.6] if with_scale else []))
        sol = least_squares(residual, np.zeros(len(bounds)), bounds=(-bounds, bounds),
                            loss="soft_l1", f_scale=4., max_nfev=130)
        if not sol.success:
            raise RuntimeError(f"{view}: anatomical camera fit did not converge: {sol.message}")
        pose, scale = unpack(sol.x)
        return pose, scale, heldout(pose, scale), float(np.rad2deg(np.linalg.norm(sol.x[:3])))

    before = heldout(prior, 1.)
    best = solve(False)
    if max(best[2]) > .025*frame_side:
        alternative = solve(True)
        if max(alternative[2]) < .8*max(best[2]) and .75 <= alternative[1] <= 1.35 and alternative[3] <= 25.:
            best = alternative
    pose, scale, after, angle = best
    accept = bool(np.all(after < .8*before) and max(after) <= .028*frame_side and angle <= 25.)
    audit = {"applied": accept, "method": "FAN 68", "fit_ids_0_based": train, "held_out_ids_0_based": hold,
             "held_out_directions": ["front_to_side", "side_to_front"],
             "held_out_median_px_before": before.tolist(), "held_out_median_px_candidate": after.tolist(),
             "rotation_change_deg_candidate": angle, "depth_scale": float(scale if accept else 1.),
             "side_from_front": (pose if accept else prior).tolist()}
    return audit


def fit_facemesh(front, side, sparse, view):
    train, hold = stable_ids(front, side, view)
    sparse_hold = landmark_sets(view)[1]
    prior = side[3] @ np.linalg.inv(front[3])
    width = np.ptp(sparse["F"][0][[0, 16], 0])
    center_f, center_s = (np.median(o[0][train], axis=0) for o in (front, side))

    def unpack(a):
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_rotvec(a[:3]).as_matrix() @ prior[:3, :3]
        pose[:3, 3] = center_s + width*a[3:] - pose[:3, :3] @ center_f
        return pose

    def residual(a):
        forward, backward, dz = paired_errors(front, side, unpack(a), 1., train)
        return np.r_[forward.ravel(), backward.ravel(), .4*dz, 4*a[:3]]

    bounds = np.array([.5]*3 + [1.]*3)
    sol = least_squares(residual, np.zeros(6), bounds=(-bounds, bounds), loss="soft_l1", f_scale=4., max_nfev=90)
    pose = unpack(sol.x)
    dense_before, dense_after = [medians(paired_errors(front, side, p, 1., hold)) for p in (prior, pose)]
    fan_before, fan_after = [medians(paired_errors(sparse["F"], sparse[view], p, 1., sparse_hold)) for p in (prior, pose)]
    angle = float(np.rad2deg(np.linalg.norm(sol.x[:3])))
    accept = bool(sol.success and angle <= 25. and np.all(dense_after < .8*dense_before)
                  and max(dense_after) <= .028*front[4] and np.all(fan_after < fan_before)
                  and max(fan_after) < .85*max(fan_before))
    return {"applied": accept, "method": "MediaPipe FaceMesh 468", "fit_ids_0_based": train.tolist(),
            "held_out_ids_0_based": hold.tolist(), "held_out_directions": ["front_to_side", "side_to_front"],
            "held_out_median_px_before": dense_before.tolist(), "held_out_median_px_candidate": dense_after.tolist(),
            "independent_fan_median_px_before": fan_before.tolist(), "independent_fan_median_px_candidate": fan_after.tolist(),
            "rotation_change_deg_candidate": angle, "depth_scale": 1.,
            "side_from_front": (pose if accept else prior).tolist()}


def feature_residuals(front, side, pose, scale, view):
    eye = 42 if view == "L" else 36
    ala = 35 if view == "L" else 31
    return {name: medians(paired_errors(front, side, pose, scale, ids)).tolist()
            for name, ids in (("visible_eyelid", [eye+1, eye+2, eye+4, eye+5]),
                              ("nose", [28, 29, ala]))}


def calibrate(inputs, raw, destination, face_mesh=None, inspect_features=False):
    sources = json.loads((inputs / "sources.json").read_text())["views"]
    required = {v: np.unique(np.concatenate(landmark_sets(v))) for v in ("L", "R")}
    required["F"] = np.unique(np.r_[0, 16, SCREEN, required["L"], required["R"]])
    obs = {v: local_observations(raw / f"{v}.npz", sources[v], required[v]) for v in VIEWS}
    x, _, _, front_pose, long_side = obs["F"]
    screen = {}
    for v in ("L", "R"):
        _, xy, k, camera, _ = obs[v]
        prior = camera @ np.linalg.inv(front_pose)
        err = projection(x[SCREEN] @ prior[:3, :3].T + prior[:3, 3], k) - xy[SCREEN]
        screen[v] = float(np.median(np.linalg.norm(err, axis=1)))
    audit = {"front_to_side_screen_median_px": screen, "screen_threshold_px": .05*long_side,
             "source_sha256": {v: sources[v]["sha256"] for v in VIEWS}, "applied": False, "sides": {}}
    sides = ("L", "R")
    if max(screen.values()) > audit["screen_threshold_px"]:
        audit["sides"] = {v: fit_side(obs["F"], obs[v], v) for v in sides}
    elif inspect_features:
        audit["features"] = {}
        for v in sides:
            prior = obs[v][3] @ np.linalg.inv(front_pose)
            near = 42 if v == "L" else 36
            lids = [near+1, near+2, near+4, near+5]
            if not all(np.isfinite(o[0][lids]).all() for o in (obs["F"], obs[v])):
                audit["features"][v] = {"rejected": "missing visible eyelid depth"}
                continue
            before = feature_residuals(obs["F"], obs[v], prior, 1., v)
            record = {"before": before, "trigger_px": .018*long_side}
            audit["features"][v] = record
            if max(np.max(e) for e in before.values()) <= record["trigger_px"]:
                continue
            fit = fit_side(obs["F"], obs[v], v)
            if fit["applied"]:
                after = feature_residuals(obs["F"], obs[v], np.array(fit["side_from_front"]), fit["depth_scale"], v)
                record["candidate"] = after
                if all(np.max(after[k]) < np.max(before[k]) for k in before):
                    audit["sides"][v] = fit
    remaining = {}
    for v in sides:
        fit = audit["sides"].get(v)
        prior = obs[v][3] @ np.linalg.inv(front_pose)
        pose, scale = (np.asarray(fit["side_from_front"]), fit["depth_scale"]) if fit else (prior, 1.)
        remaining[v] = float(max(medians(paired_errors(obs["F"], obs[v], pose, scale, landmark_sets(v)[1]))))
    audit["fan_max_bidirectional_median_px"] = remaining
    if face_mesh is not None and max(remaining.values()) > .04*long_side:
        audit["face_mesh"] = {"sha256": MODEL_SHA, "trigger_px": .04*long_side, "candidates": {}}
        net = load_model(face_mesh)
        try:
            front = observations(net, inputs, raw, "F", sources["F"])
        except FaceMeshNotObserved as exc:
            audit["face_mesh"]["rejected"] = str(exc)
        else:
            for v in sides:
                try:
                    dense = observations(net, inputs, raw, v, sources[v])
                    candidate = fit_facemesh(front, dense, obs, v)
                    audit["face_mesh"]["candidates"][v] = candidate
                    if candidate["applied"] and max(candidate["independent_fan_median_px_candidate"]) < remaining[v]:
                        audit["sides"][v] = candidate
                except FaceMeshNotObserved as exc:
                    audit["face_mesh"]["candidates"][v] = {"applied": False, "rejected": str(exc)}
    if not any(r["applied"] for r in audit["sides"].values()):
        return raw, audit
    audit["applied"] = True
    destination.mkdir()
    report = json.loads((raw / "report.json").read_text())
    report["pose_source"] = "joint DA3; subject-specific bidirectional anatomical registration on accepted side views"
    report["registration"] = audit
    for v in VIEWS:
        path = raw / f"{v}.npz"
        fit = audit["sides"].get(v)
        if not fit or not fit["applied"]:
            shutil.copyfile(path, destination / path.name)
            continue
        with np.load(path, allow_pickle=False) as data:
            arrays = dict(data)
        arrays["world_to_camera"] = np.asarray(fit["side_from_front"]) @ front_pose
        if fit["depth_scale"] != 1.:
            arrays["predicted_depth"] = arrays["depth"]
            arrays["depth"] = arrays["depth"] * np.float32(fit["depth_scale"])
            report["views"][v]["relative_depth_p01_p50_p99"] = np.quantile(
                arrays["depth"][arrays["valid"]], [.01, .5, .99]).tolist()
        np.savez_compressed(destination / path.name, **arrays)
    write_json(destination / "report.json", report)
    return destination, audit
