"""Quilt a display crown from the same head's photographed upper-edge hair."""

import cv2
import numpy as np
from PIL import Image, ImageDraw

from beining_inputs import VIEWS
from complete_head_crown import UnsupportedCrown, edge_counts
from file_hash import digest
from texture_head_case9 import rasterize, sample_rgb, smoothstep


def texture_band(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return np.abs(cv2.GaussianBlur(gray, (0, 0), .8)-cv2.GaussianBlur(gray, (0, 0), 3.2))


def edge_exemplars(inputs, sources, side):
    patches, records = [], []
    for v in VIEWS:
        source = sources[v]
        hair_path = inputs/f"hair_{v}.png"
        photo_path = inputs/"photos"/f"{v}_img_cross.jpg"
        if digest(hair_path) != source["hair_mask_sha256"] or digest(photo_path) != source["sha256"]:
            raise ValueError(f"{v}: unbound crown hair mask or source photograph")
        with Image.open(hair_path) as im, Image.open(inputs/f"mask_{v}.png") as head_im:
            hair, head = np.asarray(im) > 0, np.asarray(head_im) > 0
        if hair.shape != head.shape or np.any(hair & ~head):
            raise ValueError(f"{v}: hair mask is outside the reviewed head")
        mh, mw = head.shape
        wh = np.array(source["native_wh"])
        yy, xx = np.nonzero(head)
        brow_y = (np.array(source["landmarks68_native"])[17:27, 1].mean()+.5)*mh/wh[1]-.5
        top = head.argmax(axis=0)
        upper = np.minimum(top+.26*(np.ptp(yy)+1), brow_y+.04*(np.ptp(yy)+1))
        allow = hair & (np.arange(mh)[:, None] < upper)
        bad = cv2.integral((~allow).astype(np.uint8))
        texel_scale = wh[0]*(np.ptp(xx)+1)/mw
        with Image.open(photo_path) as original:
            if tuple(wh) != original.size:
                raise ValueError(f"{v}: wrong donor image size")
            for fraction in (.085, .060, .040):
                length = max(12, round(fraction*texel_scale))
                step = max(4, round(.35*length))
                x, y = np.meshgrid(np.arange(step, wh[0]-length-step, step),
                                   np.arange(step, wh[1]-length-step, step))
                pos = np.column_stack((x.ravel(), y.ravel()))
                lo = np.floor(pos*[mw, mh]/wh).astype(int)-1
                hi = np.ceil((pos+length)*[mw, mh]/wh).astype(int)+1
                inside = ((lo >= 0) & (hi <= [mw, mh])).all(axis=1)
                pos, lo, hi = pos[inside], lo[inside], hi[inside]
                count = bad[hi[:, 1], hi[:, 0]]+bad[lo[:, 1], lo[:, 0]]-bad[hi[:, 1], lo[:, 0]]-bad[lo[:, 1], hi[:, 0]]
                pos = pos[count == 0]
                if len(pos) < 3:
                    continue
                for x, y in pos[np.linspace(0, len(pos)-1, min(len(pos), 55)).astype(int)]:
                    patch = np.asarray(original.crop((x, y, x+length, y+length)).convert("RGB")
                                       .resize((side, side), Image.Resampling.LANCZOS))
                    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY).astype(np.float32)
                    band = float(texture_band(patch).mean())
                    if band < .3 or np.percentile(gray, 95)-np.percentile(gray, 5) < 4:
                        continue
                    dx = cv2.Sobel(gray, -1, 1, 0)
                    dy = cv2.Sobel(gray, -1, 0, 1)
                    turn = int(np.mean(dy*dy) > np.mean(dx*dx))
                    mirror = bool((np.mean(dx*dy) < 0) != bool(turn))
                    patch = np.rot90(patch, turn)
                    patch = np.ascontiguousarray(patch[:, ::-1] if mirror else patch)
                    patches.append(patch)
                    lo_tone, hi_tone = np.percentile(cv2.GaussianBlur(gray, (0, 0), .09*side), [8, 92])
                    records.append({"view": v, "native_xywh": [int(x), int(y), length, length], "quarter_turn": turn,
                                    "mirror_x": mirror, "mean_luma": float(gray.mean()), "tone_span": float(hi_tone-lo_tone),
                                    "detail_band": band})
                break
    if len(patches) < 3:
        raise UnsupportedCrown("Insufficient textured hair patches fully inside the photographed upper edge")
    light = np.array([r["mean_luma"] for r in records])
    lower, upper = np.percentile(light, [8, 87])
    detail = np.array([r["detail_band"] for r in records])
    mixed = np.array([r["tone_span"] for r in records])
    chosen = np.flatnonzero((light >= lower) & (light <= upper) & (detail >= np.percentile(detail, 25))
                            & (mixed <= np.percentile(mixed, 65)))
    if len(chosen) < 3:
        raise UnsupportedCrown("Insufficient consistent upper-edge material")
    return np.stack([patches[i] for i in chosen]), [records[i] for i in chosen]


def seam(error):
    height, width = error.shape
    cumulative = error[0].copy()
    parent = np.zeros((height, width), dtype=np.int8)
    for row in range(1, height):
        neighbors = np.stack((np.r_[np.inf, cumulative[:-1]], cumulative, np.r_[cumulative[1:], np.inf]))
        parent[row] = neighbors.argmin(axis=0)-1
        cumulative = error[row]+neighbors.min(axis=0)
    path = np.empty(height, dtype=int)
    path[-1] = cumulative.argmin()
    for row in range(height-1, 0, -1):
        path[row-1] = path[row]+parent[row, path[row]]
    return path


def quilt(patches, shape):
    """Keep actual exemplar pixels on both sides of each minimum-error seam."""
    n, side = patches.shape[:2]
    overlap = max(4, side//4)
    step = side-overlap
    height, width = shape
    canvas = np.zeros((height+side, width+side, 3), patches.dtype)
    counts = np.zeros(n, int)
    placements = []
    rng = np.random.default_rng(413)
    for y in range(0, height, step):
        for x in range(0, width, step):
            target = canvas[y:y+side, x:x+side]
            use = np.zeros((side, side), bool)
            if x:
                use[:, :overlap] = True
            if y:
                use[:overlap] = True
            samples = use[::4, ::4]
            if samples.any():
                delta = patches[:, ::4, ::4][:, samples].astype(np.float32)-target[::4, ::4][samples]
                scores = np.sqrt(np.mean(delta**2, axis=(1, 2)))+.35*counts
                choices = np.flatnonzero(scores <= scores.min()+max(.65, .12*scores.min()))
                pick = int(rng.choice(choices))
            else:
                pick = int(rng.integers(n))
            patch = patches[pick]
            error = np.mean((target.astype(np.float32)-patch)**2, axis=2)
            take = np.ones((side, side), bool)
            if x:
                take[:, :overlap] &= np.arange(overlap)[None, :] >= seam(error[:, :overlap])[:, None]
            if y:
                take[:overlap] &= np.arange(overlap)[:, None] >= seam(error[:overlap].T)[None, :]
            target[take] = patch[take]
            counts[pick] += 1
            placements.append([x, y, pick])
    return canvas[:height, :width], counts, placements


def seam_samples(mesh, pixels, atlas):
    faces, uv_faces, cap = mesh["faces"], mesh["uv_faces"], mesh["crown_face_mask"]
    body_ids, body_idx = np.unique(faces[~cap], return_index=True)
    cap_ids, cap_idx = np.unique(faces[cap], return_index=True)
    _, edges, _, count, _ = edge_counts(faces[cap])
    shared = edges[(count == 1) & np.isin(edges, body_ids).all(axis=1)]
    source = pixels[uv_faces[~cap].ravel()[body_idx[np.searchsorted(body_ids, shared)]]]
    target = pixels[uv_faces[cap].ravel()[cap_idx[np.searchsorted(cap_ids, shared)]]]
    steps = np.maximum(1, np.ceil(np.linalg.norm(target[:, 0]-target[:, 1], axis=1)*1.5).astype(int))
    ids = np.repeat(np.arange(len(steps)), steps)
    t = ((np.arange(len(ids))-(np.cumsum(steps)-steps)[ids])/steps[ids])[:, None]
    return target[ids, 0]*(1-t)+target[ids, 1]*t, sample_rgb(atlas, source[ids, 0]*(1-t)+source[ids, 1]*t)


def match_hair_exposure(raw):
    """Keep strand structure, not the alternating shadows of disjoint donor crops."""
    side = raw.shape[1]
    means = np.mean(raw, axis=(1, 2))
    target = np.median(means, axis=0)
    choice = int(np.argmin(np.linalg.norm(means-target, axis=1)))
    tone = cv2.GaussianBlur(raw[choice].astype(np.float32), (0, 0), .20*side)
    details = []
    for patch in raw:
        p = patch.astype(np.float32)
        details.append(p-cv2.GaussianBlur(p, (0, 0), max(3., .060*side)))
    return np.stack(details).astype(np.float32), tone, choice


def paint_crown(atlas, provenance, mesh, gutter, inputs, sources):
    """Paint only the inferred UV island and its gutter, never the observed face or hair."""
    wh = np.array(atlas.shape[1::-1])
    inset = gutter/wh
    pixels = (((mesh["uv"]*(1-2*inset)+inset)*[1, -1]+[0, 1])*wh-.5).astype(np.float32)
    cap = mesh["crown_face_mask"]
    faces = mesh["uv_faces"][cap]
    rim = pixels[np.unique(faces)]
    lo = np.maximum(0, np.floor(rim.min(0)).astype(int)-gutter-1)
    hi = np.minimum(wh, np.ceil(rim.max(0)).astype(int)+gutter+2)
    width, height = hi-lo
    covered = rasterize(pixels-lo, faces, width, height, np.empty(0, np.float32))[0] >= 0
    body = rasterize(pixels-lo, mesh["uv_faces"][~cap], width, height, np.empty(0, np.float32))[0] >= 0
    if not covered.any() or np.any(body & covered):
        raise ValueError("Invalid or overlapping display crown UV island")
    pad_distance = cv2.distanceTransform((~covered).astype(np.uint8), cv2.DIST_L2, 5)
    active = (pad_distance <= gutter) & ~body
    side = int(np.clip(round(.095*max(width, height)), 52, 192))
    patches, records = edge_exemplars(inputs, sources, side)
    strands, field, tone_id = match_hair_exposure(patches)
    woven, counts, placements = quilt(strands, (height, width))
    woven = np.rint(woven+cv2.resize(field, (width, height), interpolation=cv2.INTER_CUBIC)).clip(0, 255).astype(np.uint8)
    target, rgb = seam_samples(mesh, pixels, atlas)
    xy = np.rint(target-lo).astype(int)
    good = (np.abs(rgb-105).max(axis=1) > 4) & ((xy >= 0) & (xy < [width, height])).all(axis=1)
    if np.count_nonzero(good) < 12:
        raise UnsupportedCrown("Insufficient measured material at the shared crown seam")
    x, y = xy[good].T
    seeds = np.ones((height, width), dtype=np.uint8)
    seeds[y, x] = 0
    dist, labels = cv2.distanceTransformWithLabels(seeds, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    colors = np.zeros((int(labels.max())+1, 3), np.uint8)
    colors[labels[y, x]] = np.rint(rgb[good]).clip(0, 255).astype(np.uint8)
    transition = max(4., min(width, height)*.010)
    weight = smoothstep(dist, .5, transition)
    core = covered & (weight == 1)
    direct_fraction = float(core.sum()/covered.sum())
    band = float(texture_band(woven)[core].mean()) if core.any() else 0.
    donor_band = float(np.average([r["detail_band"] for r in records], weights=counts))
    if direct_fraction < .90 or not .55 <= band/donor_band <= 1.75:
        raise UnsupportedCrown("Insufficient measured upper-edge texture in the cap interior")
    out = atlas[lo[1]:hi[1], lo[0]:hi[0]]
    out[active] = woven[active]
    collar = active & (weight < 1)
    out[collar] = np.rint(colors[labels[collar]]*(1-weight[collar, None])+woven[collar]*weight[collar, None]).astype(np.uint8)
    provenance[lo[1]:hi[1], lo[0]:hi[0]][active] = 0
    proof = Image.new("RGB", (4*144, 164), "#20272c")
    ordered = np.argsort(-counts)
    for j in range(4):
        idx = ordered[j % np.count_nonzero(counts)]
        proof.paste(Image.fromarray(patches[idx]).resize((144, 144), Image.Resampling.LANCZOS), (j*144, 20))
        ImageDraw.Draw(proof).text((j*144+3, 3), f"{records[idx]['view']} / patch {idx}", fill="white")
    report = {"method": "minimum-error quilting of photographed upper-edge strands; one continuous exposure from the same hair",
              "cap_texels": int(covered.sum()), "direct_exemplar_fraction": direct_fraction,
              "cap_core_detail_band": band, "source_patch_detail_band": donor_band, "unique_used_patches": int((counts > 0).sum()),
              "source_sha256": {v: sources[v]["sha256"] for v in VIEWS},
              "hair_mask_sha256": {v: sources[v]["hair_mask_sha256"] for v in VIEWS},
              "patch_side_texels": side, "exposure_patch": tone_id, "atlas_origin_xy": lo.tolist(), "seam_width_texels": transition,
              "candidate_patches": records, "placements_xy_patch": placements, "observed_surface_edited_texels": 0}
    return report, proof
