"""Prepare subject-specific Cross triplets, head masks and feature regions."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from file_hash import digest
from head_depth_boundary import upper_head_envelope


VIEWS = ("F", "L", "R")
PARSER_SHA = "0d9bd318e46987c3bdbfacae9e2c0f461cae1c6ac6ea6d43bbe541a91727e33f"
FEATURES = {"brows": [(17, 22), (22, 27)], "eyelids_and_lashes": [(36, 42), (42, 48)],
            "nose": [(27, 36)], "lips": [(48, 68)]}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def eligible(root):
    return sorted((p for p in root.iterdir() if p.name.isascii() and p.name.isdecimal()
                   and not p.is_symlink() and p.is_dir()), key=lambda p: int(p.name))


def triplet(case):
    if not case.name.isascii() or not case.name.isdecimal():
        raise ValueError(f"Not an eligible test set: {case.name}")
    if (case / "F_img_cross.jpg").is_file():
        paths = [case / f"{v}_img_cross.jpg" for v in VIEWS]
    elif all((case / f"cross-{v.lower()}.jpg").is_file() for v in VIEWS):
        paths = [case / f"cross-{v.lower()}.jpg" for v in VIEWS]
    elif (case / "Plv").is_dir():
        paths = [case / "Plv" / (name + ".png") for name in ("middle", "left", "right")]
    elif case.name == "7" and (case / "cross03.jpg").is_file():
        paths = [case / name for name in ("cross03.jpg", "cross2.jpg", "cross4.jpg")]
    else:
        paths = []
        for side in ("center", "left", "right"):
            choices = list(case.glob(f"*{side}交叉偏振.jpg"))
            if len(choices) != 1:
                raise ValueError(f"{case.name}: expected exactly one Cross image for {side}")
            paths.extend(choices)
    if any(not p.is_file() or not p.resolve().is_relative_to(case.resolve()) for p in paths):
        raise ValueError(f"{case.name}: missing Cross photograph or external link")
    return dict(zip(VIEWS, paths))


def head_component(binary, points):
    binary = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    _, labels = cv2.connectedComponents(binary)
    ix, iy = np.rint(points[17:]).astype(int).clip(0, 511).T
    hits = np.bincount(labels[iy, ix], minlength=2)
    choice = 1 + np.argmax(hits[1:])
    if hits[choice] < .65 * len(ix):
        raise ValueError("No segmented head component contains the facial features")
    mask = (labels == choice).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    outline = cv2.approxPolyDP(max(contours, key=cv2.contourArea), 1.1, True)[:, 0, :]
    if not .035 < mask.mean() < .96 or len(outline) < 10:
        raise ValueError("Head mask has implausible coverage or outline")
    return mask, outline


def semantic_labels(parser, image512):
    blob = (np.asarray(image512, np.float32)/255-np.float32([.485,.456,.406]))/np.float32([.229,.224,.225])
    parser.setInput(np.ascontiguousarray(blob.transpose(2,0,1)[None]))
    return parser.forward("output")[0].argmax(0)


def save_face_mask(dest, view, facial, photograph_hash):
    path = dest/f"face_mask_{view}.png"
    Image.fromarray(facial.astype(np.uint8)*255).save(path)
    return {"photo_sha256": photograph_hash, "mask_sha256": digest(path)}


def prepare_case(case, dest, parser, detector, review=None):
    paths = triplet(case)
    photos = dest / "photos"
    photos.mkdir(parents=True, mode=0o700)
    record = {"case": case.name, "spectrum": "Cross", "views": {}, "parser_sha256": PARSER_SHA}
    if review:
        record["crown_occluded"] = review["crown_occluded"]
    roi = {"reference_width": 512, "reference_height": 512, "polygons": {}, "photo_sha256": {}}
    mosaic = Image.new("RGB", (3 * 224, 300), "#20272c")
    refs, semantic = {}, {}
    for i, (view, path) in enumerate(paths.items()):
        (photos / f"{view}_img_cross.jpg").symlink_to(path.resolve())
        with Image.open(path) as original:
            if original.getexif().get(274, 1) != 1 or ("A" in original.getbands() and original.getchannel("A").getextrema() != (255, 255)):
                raise ValueError(f"{case.name}/{view}: unsupported orientation or transparency")
            wh = np.array(original.size)
            actual_format = original.format
            image = original.convert("RGB")
            small = image.resize((512, 512), Image.Resampling.BILINEAR)
            image.thumbnail((680, 680), Image.Resampling.LANCZOS)
        detections = detector.get_landmarks_from_image(np.asarray(image))
        if detections is None or len(detections) != 1 or detections[0].shape != (68, 2):
            raise ValueError(f"{case.name}/{view}: expected one 68-landmark face")
        points = (detections[0].astype(float) + .5) * 512 / image.size - .5
        labels = semantic_labels(parser, small)
        facial = (labels >= 1) & (labels <= 13) & (labels != 9)
        head = facial | (labels == 17)
        chin = points[8, 1]
        head[int(min(512, chin + .065 * np.ptp(points[:, 1]))):] = False
        fingerprint = digest(path)
        semantic[view] = save_face_mask(dest, view, facial, fingerprint)
        if review:
            checked = review["views"][view]
            if fingerprint != checked["sha256"]:
                raise ValueError(f"{case.name}/{view}: outline review belongs to a different photograph")
            bounds = np.asarray(checked["polygon_260x330"], dtype=float)
            if (bounds.ndim != 2 or bounds.shape[1] != 2 or len(bounds) < 3 or not np.isfinite(bounds).all()
                    or (bounds < 0).any() or (bounds > [259, 329]).any()):
                raise ValueError(f"{case.name}/{view}: invalid fixture exclusion polygon")
            bounds = (bounds + .5) * 512 / [260, 330] - .5
            keep = cv2.fillPoly(np.zeros_like(head, dtype=np.uint8), [np.rint(bounds * 16).astype(np.int32)], 1, shift=4)
            head &= keep.astype(bool)
            roi.setdefault("capture_limits", {})[view] = bounds.tolist()
        mask, poly = head_component(head, points)
        depth_poly = upper_head_envelope(poly, mask.shape)
        roi.setdefault("depth_polygons", {})[view] = depth_poly.tolist()
        _, face = head_component(facial, points)
        Image.fromarray(mask * 255).save(dest / f"mask_{view}.png")
        hair_path = dest / f"hair_{view}.png"
        Image.fromarray(((labels == 17) & (mask > 0)).astype(np.uint8)*255).save(hair_path)
        Image.fromarray((np.isin(labels, (7, 8)) & (mask > 0)).astype(np.uint8)*255).save(dest / f"ears_{view}.png")
        roi["polygons"][view] = poly.tolist()
        roi["photo_sha256"][view] = fingerprint
        native = (points + .5) * wh / 512 - .5
        x, y, w, h = cv2.boundingRect(poly)
        lo = np.maximum(0, np.floor((np.array([x, y]) - 9) * wh / 512)).astype(int)
        hi = np.minimum(wh, np.ceil((np.array([x+w, y+h]) + 9) * wh / 512)).astype(int)
        refs[view] = {"crop_xywh": [*lo.tolist(), *(hi - lo).tolist()], "file": f"reference_{view}.jpg"}
        record["views"][view] = {"source": str(path.relative_to(case)), "sha256": fingerprint, "format": actual_format,
                                 "native_wh": wh.tolist(), "hair_mask_sha256": digest(hair_path), "mask_fraction": float(mask.mean()),
                                 "clipped_top_width_fraction": float(mask[0].mean()), "landmarks68_native": native.tolist()}
        if view == "F":
            ref = (points + .5) * [600/512, 900/512] - .5
            boxes = {k: [[*ref[a:b].min(axis=0).tolist(), *ref[a:b].max(axis=0).tolist()]
                         for a, b in groups] for k, groups in FEATURES.items()}
            profile = {"image_size": wh.tolist(), "image_sha256": fingerprint, "feature_boxes": boxes,
                       "face_polygon": ((face + .5) * wh / 512 - .5).tolist(), "strand_band": []}
            write_json(dest / "front_profile.json", {"views": {"F": profile}})
        draw = ImageDraw.Draw(image)
        line = (depth_poly + .5) * image.size / 512 - .5
        line = [tuple(x) for x in line.tolist()]
        draw.line(line + line[:1], fill="#49ffad", width=3)
        image.thumbnail((223, 273), Image.Resampling.LANCZOS)
        mosaic.paste(image, (i*224 + (224-image.width)//2, 22))
        ImageDraw.Draw(mosaic).text((i*224+8, 3), f"{case.name} / {view}", fill="white")
    if len({tuple(r["native_wh"]) for r in record["views"].values()}) != 1:
        raise ValueError(f"{case.name}: unequal image sizes")
    mosaic.save(dest / "outlines.jpg", quality=90)
    write_json(dest / "sources.json", record)
    write_json(dest / "face_masks.json", {"parser_sha256": PARSER_SHA, "views": semantic})
    write_json(dest / "head_rois.json", roi)
    write_json(dest / "reference.json", {"views": refs})


if __name__ == "__main__":
    import face_alignment
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "work", "parser"):
        p.add_argument("--"+arg, required=True, type=Path)
    p.add_argument("--outline-review", type=Path, help="Optional hash-bound limits excluding capture fixtures")
    p.add_argument("--case", action="append", help="Select a numeric case ID; repeat for several cases")
    args = p.parse_args()
    if digest(args.parser) != PARSER_SHA:
        p.error("Expected the pinned yakhyo ResNet-18 face parser")
    cases = eligible(args.source)
    if args.case:
        selected = set(args.case)
        cases = [case for case in cases if case.name in selected]
        if {case.name for case in cases} != selected:
            p.error("At least one requested case does not exist or is excluded")
    if not cases or args.work.resolve().is_relative_to(args.source.resolve()):
        p.error("Expected nonexcluded inputs and a new work directory outside the source tree")
    args.work.mkdir(parents=True, exist_ok=False, mode=0o700)
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    parser = cv2.dnn.readNetFromONNX(str(args.parser))
    detector = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, device="cuda", flip_input=False)
    reviews = json.loads(args.outline_review.read_text()) if args.outline_review else {}
    for case in cases:
        print(f"Preparing {case.name}", flush=True)
        prepare_case(case, args.work / case.name, parser, detector, reviews.get(case.name))
    write_json(args.work / "batch.json", {"sets": [p.name for p in cases], "excluded": []})
