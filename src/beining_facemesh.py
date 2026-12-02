"""Optional local MediaPipe 468-point observations for difficult captures."""

import cv2
import numpy as np
from PIL import Image

from file_hash import digest


MODEL_SHA = "3ca77cf59c18e4da0eccb46695bf604683fa564253e3385892981a5c274fb10f"
OVAL = [10, 21, 54, 58, 67, 93, 103, 109, 127, 132, 136, 148, 149, 150, 152, 162, 172, 176,
        234, 251, 284, 288, 297, 323, 332, 338, 356, 361, 365, 377, 378, 379, 389, 397, 400, 454]


class FaceMeshNotObserved(ValueError):
    """The model did not detect a face usable for an optional refinement."""


def load_model(path):
    if digest(path) != MODEL_SHA:
        raise ValueError("Expected the pinned MediaPipe FaceMesh ONNX export")
    cv2.setNumThreads(2)
    return cv2.dnn.readNetFromONNX(str(path))


def observations(network, input_dir, depth_dir, view, source):
    with np.load(depth_dir / f"{view}.npz", allow_pickle=False) as archive:
        depth, intrinsics, pose, frame = (archive[k] for k in ("depth", "intrinsics", "world_to_camera", "native_to_frame"))
    wh = depth.shape[::-1]
    with Image.open(input_dir / "photos" / f"{view}_img_cross.jpg") as im:
        image = np.asarray(im.convert("RGB").resize(wh, Image.Resampling.BILINEAR))
    sparse = np.asarray(source["landmarks68_native"]) @ frame[:2, :2].T + frame[:2, 2]
    span = np.ptp(sparse, axis=0)
    center = (sparse.min(axis=0) + sparse.max(axis=0)) / 2
    center[1] -= .16 * span[1]
    crop = cv2.getRotationMatrix2D(tuple(center), 0., 192 / (1.65 * max(span)))
    crop[:, 2] += 96 - center
    rgb = cv2.warpAffine(image, crop, (192, 192))
    network.setInput(cv2.dnn.blobFromImage(rgb, 1/255, (192, 192)))
    output = network.forward(network.getUnconnectedOutLayersNames())
    xyz, = (value.reshape(468, 3) for value in output if value.size == 468*3)
    logit, = (float(value.ravel()[0]) for value in output if value.size == 1)
    if not np.isfinite(xyz).all() or not np.isfinite(logit):
        raise ValueError(f"{view}: invalid FaceMesh model output")
    if logit <= 0.:
        raise FaceMeshNotObserved(f"{view}: FaceMesh did not detect a confident face")
    inverse = cv2.invertAffineTransform(crop)
    xy = xyz[:, :2] @ inverse[:, :2].T + inverse[:, 2]
    x, y = xy.astype(np.float32).T
    z = cv2.remap(depth, x[:, None], y[:, None], cv2.INTER_LINEAR).ravel()
    valid = np.isfinite(z) & (z > 0) & ((xy >= 0) & (xy <= np.array(wh)-1)).all(axis=1)
    z[~valid] = np.nan
    local = (np.column_stack((xy, np.ones(len(xy)))) @ np.linalg.inv(intrinsics).T) * z[:, None]
    return local, xy, intrinsics, pose, max(wh)


def stable_ids(front, side, view):
    x, u = front[:2]
    y, v = side[:2]
    ids = np.arange(468)
    front_width = abs(u[234, 0] - u[454, 0])
    front_height = abs(u[152, 1] - u[10, 1])
    eye_span = abs(v[33, 0] - v[263, 0])
    if min(front_width, front_height, eye_span) < 20:
        raise FaceMeshNotObserved(f"{view}: degenerate FaceMesh landmark separation")
    ux = (u[:, 0] - u[1, 0]) / front_width
    uy = (u[:, 1] - u[1, 1]) / front_height
    vx = (v[:, 0] - v[1, 0]) / eye_span
    # Profile outlines and far-side hallucinated points are not fixed 3D correspondences.
    usable = (~np.isin(ids, OVAL)) & (np.abs(ux) < .38) & (uy > -.58) & (uy < .40)
    usable &= np.isfinite(x[:, 2]) & np.isfinite(y[:, 2])
    usable &= vx > -.28 if view == "L" else vx < .28
    hold = ids[usable & (ids % 5 == 1)]
    train = ids[usable & (ids % 5 != 1)]
    _, first = np.unique(np.floor(u[train]/19).astype(int), axis=0, return_index=True)
    train = train[first]
    if len(train) < 24 or len(hold) < 12:
        raise FaceMeshNotObserved(f"{view}: insufficient visible interior FaceMesh landmarks")
    return train, hold
