"""Recover supported depth near the upper head outline and smooth small crown gaps."""

import cv2
import numpy as np
from scipy import ndimage


def upper_head_envelope(outline, shape):
    """Bridge inward crown dents while following the source outline below them."""
    observed = cv2.fillPoly(np.zeros(shape, np.uint8), [outline], 1)
    hull = cv2.fillConvexPoly(np.zeros_like(observed), cv2.convexHull(outline), 1)
    rows = np.arange(shape[0])[:, None]
    first = np.where(observed.any(axis=0), observed.argmax(axis=0), shape[0])
    crown_limit = outline[:, 1].min() + .37 * np.ptp(outline[:, 1])
    above_crown = (rows < first) & (first <= crown_limit)
    envelope = observed | (hull & above_crown)
    contours, _ = cv2.findContours(envelope, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return cv2.approxPolyDP(max(contours, key=cv2.contourArea), .7, True)[:, 0, :]


def crown_depth_fringe(frames):
    """Return per-camera pixels that have continuous depth and another head observation."""
    interiors = {
        view: (cv2.distanceTransform(frame["mask"], cv2.DIST_L2, 5) >= 2) & frame["valid"]
        for view, frame in frames.items()
    }
    recovered = {}
    for view, frame in frames.items():
        depth, valid, mask = frame["depth"], frame["valid"], frame["mask"]
        known = valid & (mask > 0)
        rows = np.flatnonzero(known.any(axis=1))
        height = rows[-1] - rows[0] + 1
        band = max(3, round(.026 * height))
        distance, nearest = ndimage.distance_transform_edt(~known, return_indices=True)
        nearby = depth[tuple(nearest)]
        envelope = frame.get("depth_envelope")
        search = distance <= band if envelope is None else envelope > 0
        candidate = (valid & (mask == 0) & search
                     & (np.arange(depth.shape[0])[:, None] < rows[0] + .37 * height)
                     & (np.abs(depth - nearby) <= .018 * nearby))
        if frame["capture_limit"] is not None:
            candidate &= frame["capture_limit"] > 0
        y, x = np.nonzero(candidate)
        local = (np.column_stack((x, y, np.ones(len(y)))) @ np.linalg.inv(frame["intrinsics"]).T) * depth[y, x, None]
        pose = frame["world_to_camera"]
        world = (local - pose[:3, 3]) @ pose[:3, :3]
        supported = np.zeros(len(x), dtype=bool)
        for other, target in frames.items():
            if other == view:
                continue
            pose = target["world_to_camera"]
            local = world @ pose[:3, :3].T + pose[:3, 3]
            z = local[:, 2]
            xy = np.rint((local @ target["intrinsics"].T)[:, :2] / np.maximum(z[:, None], 1e-7))
            h, w = target["depth"].shape
            visible = (z > 0) & (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
            tx, ty = xy[visible].astype(int).T
            match = np.abs(z[visible] - target["depth"][ty, tx]) <= .022 * z[visible]
            supported[visible] |= interiors[other][ty, tx] & match
        fringe = np.zeros_like(known)
        fringe[y[supported], x[supported]] = True
        recovered[view] = fringe
    return recovered


def crown_edge_gaps(domain, lower, upper):
    """Extend the open rim across valleys bracketed by nearby crown surface."""
    height, width = domain.shape
    first = np.where(domain.any(axis=0), domain.argmax(axis=0), height)
    window = 2 * round(width * .105) + 1
    envelope = ndimage.grey_opening(first, size=window, mode="nearest")
    envelope = ndimage.gaussian_filter1d(envelope.astype(float), max(1., width * .019))
    rows = np.arange(height)[:, None]
    azimuth = np.abs(np.rad2deg(np.linspace(lower[0], upper[0], width)))
    taper = np.clip((112 - azimuth) / 26, 0, 1)
    lift = np.clip(first - envelope, 0, .105 * height) * taper
    elevation = np.linspace(lower[1], upper[1], height)[:, None]
    distance = ndimage.distance_transform_edt(~domain)
    gaps = ((rows >= first - lift) & (rows < first) & (first < height)
            & (elevation < -.54) & (distance <= .075 * height))

    # A clipped side view can leave an indentation across rows rather than
    # across columns. Limit side interpolation to the uppermost flank.
    flank = np.zeros_like(domain)
    for region, output in ((domain, flank), (domain[:, ::-1], flank[:, ::-1])):
        end = np.where(region.any(axis=1), width - 1 - region[:, ::-1].argmax(axis=1), -1)
        envelope = ndimage.grey_closing(end, size=2 * round(height * .058) + 1, mode="nearest")
        envelope = ndimage.gaussian_filter1d(envelope.astype(float), max(1., height * .012))
        extend = np.minimum(envelope - end, .09 * width)
        upper_flank = (end > .80 * width) & (elevation[:, 0] < -.56) & (rows[:, 0] > 3)
        if np.any(upper_flank & (extend > .025 * width)):
            columns = np.arange(width)
            output |= ((columns > end[:, None]) & (columns <= (end + extend)[:, None]) & upper_flank[:, None])
    return gaps | (flank & (distance <= .048 * height))
