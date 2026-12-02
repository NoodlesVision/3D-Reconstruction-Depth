"""Finish an occluded upper head for display, without treating the new cap as a measurement."""

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from complete_head_crown import UnsupportedCrown, edge_counts, place_cap_uv


class UnsupportedFlank(UnsupportedCrown):
    """Optional posterior trimming would damage already observed anatomy."""


class NoUpperSection(UnsupportedCrown):
    """This candidate plane does not cut one continuous observed upper rim."""


def clip_surface(points, faces, uv, signed):
    """Clip triangles with one welded intersection per crossed mesh edge."""
    inside = signed > 0
    counts = inside[faces].sum(axis=1)
    positions, coords, triangles, segments = [], [], [], []
    crossings = {}
    for tri in faces[(counts > 0) & (counts < 3)]:
        polygon, cut = [], []
        for i, j in zip(tri, np.roll(tri, -1)):
            if inside[i]:
                polygon.append(i)
            if inside[i] != inside[j]:
                key = (min(i, j), max(i, j))
                if key not in crossings:
                    fraction = signed[i] / (signed[i]-signed[j])
                    crossings[key] = len(points) + len(positions)
                    positions.append(points[i] + fraction * (points[j] - points[i]))
                    coords.append(uv[i] + fraction * (uv[j] - uv[i]))
                polygon.append(crossings[key])
                cut.append(crossings[key])
        for j in range(1, len(polygon)-1):
            triangles.append((polygon[0], polygon[j], polygon[j+1]))
        for i, j in zip(polygon, np.roll(polygon, -1)):
            if i in cut and j in cut:
                segments.append((i, j))
    if not triangles:
        if not inside.all():
            raise NoUpperSection("The proposed cut has no continuous sampled boundary")
        return points, faces, uv, np.empty((0, 2), int)
    all_faces = np.vstack((faces[counts == 3], triangles))
    used, inverse = np.unique(all_faces, return_inverse=True)
    return (np.vstack((points, positions))[used], inverse.reshape(all_faces.shape).astype(np.int32),
            np.vstack((uv, coords))[used], np.searchsorted(used, segments))


def section(points, faces, uv, height):
    kept, body, body_uv, segments = clip_surface(points, faces, uv, points[:, 1]-height)
    if not len(segments):
        raise NoUpperSection("No connected section above the brows")
    forward = dict(segments)
    ends = set(forward) - {j for _, j in segments}
    if len(ends) != 1 or len(forward) != len(segments):
        raise NoUpperSection("Cut intersects several open upper rims")
    chain = [ends.pop()]
    while chain[-1] in forward and len(chain) <= len(segments):
        chain.append(forward[chain[-1]])
    if len(chain) != len(segments)+1 or chain[-1] in forward:
        raise NoUpperSection("Detached upper rim or hole at the cut")
    return kept, body, body_uv, np.array(chain)


def trim_unseen_flanks(local, faces, uv, supported, grid, eye_and_nose_heights=None):
    """Drop uncoloured terminal chart strips, not internal holes or photographed facial features."""
    (width, height), limits = grid
    px = (uv[:, 0]-.025)*(width-1)/.95
    py = (.975-uv[:, 1])*(height-1)/.95
    x, y = np.rint(px).astype(int), np.rint(py).astype(int)
    if not (np.allclose(px, x, atol=1e-5) and np.allclose(py, y, atol=1e-5)):
        raise ValueError("Expected the original angular head chart for the display cut")
    domain = np.zeros((height, width), bool)
    domain[y, x] = True
    observed = np.zeros_like(domain)
    observed[y, x] = supported
    gaussian = lambda a: ndimage.gaussian_filter(a.astype(np.float32), (3., 2.))
    confidence = gaussian(observed)/np.maximum(.001, gaussian(domain))
    theta = np.linspace(limits[0][0], limits[1][0], width)
    field = np.full(len(uv), float(width))
    upper = np.ones(len(uv))
    if eye_and_nose_heights is not None:
        eye, nose = eye_and_nose_heights
        if not nose > eye:
            raise UnsupportedCrown("No valid measured upper-head trim range")
        t = np.clip((local[:, 1]-eye)/(nose-eye), 0, 1)
        upper = 1-t*t*(3-2*t)
    for sign in (-1, 1):
        order = np.flatnonzero(sign*theta >= 72.)
        if sign < 0:
            order = order[::-1]
        if len(order) < 12:
            continue
        cuts = np.full(height, len(order)+1., dtype=float)
        for row in range(height):
            exists = domain[row, order]
            where = np.flatnonzero(exists)
            if not len(where):
                continue
            end = where[-1]+1
            trust = confidence[row, order[:end]]
            bad = exists[:end] & (trust < .65)
            groups, n = ndimage.label(bad)
            for region in ndimage.find_objects(groups, max_label=n):
                path = region[0]
                if path.stop-path.start < 5:
                    continue
                # Do not cut through an independently supported ear farther back.
                confirmed = exists[path.stop:end] & (trust[path.stop:end] > .82)
                if confirmed.sum() > max(10, .45*(end-path.stop)):
                    continue
                cuts[row] = max(.25, path.start-2.5)
                break
        # A narrow unsupported spur must not grow back when neighbouring rows
        # extend farther. Smooth conservatively from the photographed side.
        rounded = ndimage.percentile_filter(cuts, 30, size=13, mode="nearest")
        cuts = np.minimum(cuts, ndimage.gaussian_filter1d(rounded, 3.5, mode="nearest"))
        limit = (1-upper)*(len(order)+1)+upper*cuts[y]
        field = np.minimum(field, limit-sign*(px-order[0]))
    removed = field <= 0
    if not removed.any():
        return local, faces, uv, supported, {"trimmed_vertices": 0}
    if (np.abs(theta[x[removed]]) < 71.9).any():
        raise ValueError("The posterior trim intersects the protected facial chart")
    kept, body, new_uv, _ = clip_surface(local, faces, uv, field)
    graph = coo_matrix((np.ones(body.size, bool), (body.ravel(), body[:, [1, 2, 0]].ravel())),
                       shape=(len(kept), len(kept)))
    count, group = connected_components(graph, directed=False)
    detached = 0
    pending = {}
    if count > 1:
        main = np.bincount(group).argmax()
        drop = group != main
        detached = int(drop.sum())
        yaw = limits[0][0] + (new_uv[drop, 0]-.025)/.95*(limits[1][0]-limits[0][0])
        if np.any(np.abs(yaw) < 65):
            raise UnsupportedFlank("Posterior cut would detach a supported head region")
        if detached > .001*len(kept):
            bottom = float(kept[drop, 1].max())
            if eye_and_nose_heights is None or bottom >= eye_and_nose_heights[0]:
                raise UnsupportedFlank("Posterior cut would detach a lower head region")
            # Keep the whole island until a cap plane removes it completely.
            pending = {"upper_island_vertices": detached, "required_cut_below_y": bottom}
            detached = 0
        else:
            used, ids = np.unique(body[group[body[:, 0]] == main], return_inverse=True)
            kept, body, new_uv = kept[used], ids.reshape(-1, 3).astype(np.int32), new_uv[used]
    gx = np.rint((new_uv[:, 0]-.025)*(width-1)/.95).astype(int)
    gy = np.rint((.975-new_uv[:, 1])*(height-1)/.95).astype(int)
    return kept, body, new_uv, observed[gy, gx], {"trimmed_vertices": int(removed.sum()),
                "trimmed_without_photo_support": int((removed & ~supported).sum()), "front_protected_yaw_degrees": 72,
                "detached_fringe_vertices_removed": detached, "nose_and_lower_region_fixed": eye_and_nose_heights is not None,
                **pending}


def simple_ring(ring):
    end = np.roll(ring, -1, axis=0)
    lo, hi = np.minimum(ring, end), np.maximum(ring, end)
    for i in range(len(ring)-2):
        js = np.arange(i+2, len(ring)-(i == 0))
        js = js[np.all((lo[js] <= hi[i]) & (hi[js] >= lo[i]), axis=1)]
        if not len(js):
            continue
        ab, cd = end[i]-ring[i], end[js]-ring[js]
        ac, ad = ring[js]-ring[i], end[js]-ring[i]
        if np.any((np.cross(ab, ac)*np.cross(ab, ad) <= 0) &
                  (np.cross(cd, -ac)*np.cross(cd, end[i]-ring[js]) <= 0)):
            return False
    return True


def check_open_rim(vertices, faces, rim, normal, offset):
    rim = np.asarray(rim)
    if (rim.ndim != 1 or rim.dtype.kind not in "iu" or len(rim) < 3 or len(np.unique(rim)) != len(rim)
            or rim.min()<0 or rim.max()>=len(vertices)):
        raise ValueError("Invalid measured cut rim")
    signed = vertices @ np.asarray(normal) - offset
    scale = np.ptp(vertices, axis=0).max()
    marked = np.zeros(len(vertices), bool)
    marked[rim] = True
    _, edges, _, count, _ = edge_counts(faces)
    on_plane = marked[edges].all(axis=1)
    if (signed.min() < -scale*1e-6 or np.max(np.abs(signed[rim])) > scale*1e-6
            or (np.abs(signed[faces]) < scale*1e-10).all(axis=1).any()
            or marked[faces].all(axis=1).any() or np.any(count[on_plane] != 1)):
        raise ValueError("Expected an open planar rim, without a lid or geometry above the cut")
    expected = np.sort(np.column_stack((rim[:-1], rim[1:])), axis=1)
    key = lambda a: np.sort(a[:, 0].astype(np.int64)*len(vertices)+a[:, 1])
    if not np.array_equal(key(expected), key(edges[on_plane])):
        raise ValueError("The photographed upper rim is not one continuous open boundary chain")
    return {"upper_boundary_edges": len(expected), "triangles_in_cut_plane": 0,
            "rim_height_range_relative_to_head": float(np.ptp(signed[rim])/scale)}


def display_crown(mesh, camera, pivot, landmarks, photo_support=None, grid=None, *, open_top=False):
    vertices, faces, uv = (mesh[k] for k in ("vertices", "faces", "uv"))
    if "uv_faces" in mesh and not np.array_equal(faces, mesh["uv_faces"]):
        raise UnsupportedCrown("Expected a single observed angular chart")
    frame = np.array(camera["world_to_camera"])
    direction = landmarks[42:48, :2].mean(0) - landmarks[36:42, :2].mean(0)
    if np.linalg.norm(direction) <= 1e-8:
        raise UnsupportedCrown("Undefined interocular direction")
    dx, dy = direction / np.linalg.norm(direction)
    axes = np.array([[dx, dy, 0.], [-dy, dx, 0.], [0., 0., 1.]])
    local = (vertices @ frame[:3, :3].T + frame[:3, 3]) @ axes.T
    flank = {"trimmed_vertices": 0}
    if photo_support is not None and grid is not None:
        heights = (np.mean(landmarks[36:48]@axes[1]), np.median(landmarks[31:36]@axes[1]))
        try:
            local, faces, uv, photo_support, flank = trim_unseen_flanks(local, faces, uv, photo_support, grid, heights)
        except UnsupportedFlank as exc:
            if not open_top:
                raise
            upper = (np.min(landmarks[17:27]@axes[1]), heights[0])
            try:
                local, faces, uv, photo_support, flank = trim_unseen_flanks(local, faces, uv, photo_support, grid, upper)
                flank["range_limited_to_above_eyes"] = str(exc)
            except UnsupportedFlank as upper_error:
                # The upper plane still has to pass; do not sacrifice an ear
                # or jaw to make an optional posterior silhouette adjustment.
                flank = {"trimmed_vertices": 0, "posterior_trim_rejected": str(upper_error)}
    pivot = np.asarray(pivot) @ axes.T
    brow = np.min(landmarks[17:27] @ axes[1])
    excluded = 0
    if open_top and "depth_supported" in mesh:
        (w, h), _ = grid
        at = lambda u: (np.rint((.975-u[:, 1])*(h-1)/.95).astype(int),
                        np.rint((u[:, 0]-.025)*(w-1)/.95).astype(int))
        observed = np.zeros((h, w), bool)
        observed[at(mesh["uv"])] = mesh["depth_supported"]
        supported = observed[at(uv)]
        measured_faces = ~((~supported & (local[:, 1] < brow))[faces]).any(axis=1)
        excluded = int((~measured_faces).sum())
        used, ids = np.unique(faces[measured_faces], return_inverse=True)
        local, faces, uv = local[used], ids.reshape(-1, 3).astype(np.int32), uv[used]
        if photo_support is not None:
            photo_support = photo_support[used]
    high = np.quantile(local[:, 1], .025)
    if not high < brow:
        raise UnsupportedCrown("No observed collar above the brows")
    # Seek the highest continuous collar, not the topmost isolated hair/fixture tips.
    centered = local-pivot
    front_arc = np.abs(np.arctan2(centered[:, 0], -centered[:, 2])) < np.deg2rad(100)
    span_y = np.ptp(local[:, 1])
    candidates = []
    if open_top:
        yaw = np.rad2deg(np.arctan2(centered[:, 0], -centered[:, 2]))
        tops = []
        for angle in range(-72, 73, 6):
            in_strip = (np.abs(yaw-angle) <= 3.2) & (local[:, 1] < brow)
            if photo_support is not None:
                in_strip &= photo_support
            if in_strip.any():
                tops.append(float(np.quantile(local[in_strip, 1], .01)))
        if len(tops) < 23:
            raise UnsupportedCrown("Insufficient measured forehead span for a level open cut")
        # Begin at the lowest onset of reliable data across the frontal arc.
        # Step down only to get a single, supported rim; never bridge a notch.
        start = max(high, max(tops))
        stop = brow-.10*(brow-high)
        if start >= stop:
            raise UnsupportedCrown("The observed gap reaches too close to the brows for a safe trim")
        cuts = np.arange(start, stop, max(.006*span_y, (stop-start)/48))
    else:
        cuts = high + np.array([.20,.25,.30,.35,.40,.45,.50,.55,.60,.65])*(brow-high)
    for cut in cuts:
        if cut <= flank.get("required_cut_below_y", -np.inf):
            continue
        unsupported = None
        if photo_support is not None:
            collar = front_arc & (local[:, 1] >= cut) & (local[:, 1] < cut+.055*span_y)
            if not collar.any():
                continue
            unsupported = float((~photo_support[collar]).mean())
            if unsupported > .20:
                continue
        # Prefer the highest fully coloured collar. For heavy occlusion choose
        # the best supported continuous section, never isolated jagged tips.
        rank = 0 if unsupported is None or unsupported <= .0015 else 1+round(100*unsupported)
        candidates.append((0 if open_top else rank, cut, unsupported))
    for _, cut, unsupported in sorted(candidates):
        try:
            kept, body, body_uv, seam = section(local, faces, uv, cut)
        except UnsupportedCrown:
            continue
        rim = kept[seam][:, [0, 2]] - pivot[[0, 2]]
        yaw = np.unwrap(np.arctan2(rim[:, 0], -rim[:, 1]))
        arc = yaw[-1] - yaw[0]
        if not (np.deg2rad(148) < abs(arc) < np.deg2rad(330) and rim[:, 1].min() < 0):
            continue
        if open_top:
            graph = coo_matrix((np.ones(body.size, bool), (body.ravel(), body[:, [1, 2, 0]].ravel())),
                               shape=(len(kept), len(kept)))
            if connected_components(graph, directed=False, return_labels=False) != 1:
                continue
            world = (kept @ axes-frame[:3, 3]) @ np.linalg.inv(frame[:3, :3]).T
            normal = axes[1] @ frame[:3, :3]
            offset = cut - axes[1] @ frame[:3, 3]
            mesh = {"vertices": world, "faces": body, "uv": body_uv, "top_rim_indices": seam,
                    "crown_face_mask": np.zeros(len(body), bool)}
            return mesh, {"status": "open_trim", "method": "level cut at the first continuous measured upper rim; no lid",
                          "added_triangles": 0, "cut_height": float(cut), "first_observed_cut": float(start),
                          "plane_normal_world": normal.tolist(), "plane_offset_world": float(offset),
                          "unsupported_upper_triangles_excluded_before_cut": excluded, "posterior_display_trim": flank,
                          "visible_collar_neutral_placeholder_fraction": unsupported,
                          **check_open_rim(world, body, seam, normal, offset)}
        sweep = np.sign(arc)*2*np.pi - arc
        mix = np.linspace(0, 1, max(12, round(abs(sweep)*48)))[1:-1]
        theta = yaw[-1] + mix*sweep
        radii = (1-mix)*np.linalg.norm(rim[-1]) + mix*np.linalg.norm(rim[0])
        rear = np.column_stack((radii*np.sin(theta), -radii*np.cos(theta)))
        ring = np.vstack((rim, rear))
        length = np.linalg.norm(np.roll(ring, -1, axis=0)-ring, axis=1)
        if length.min() > 1e-10 and simple_ring(ring):
            break
    else:
        raise UnsupportedCrown("No single sufficiently wide upper collar above the brows")

    unit = np.r_[0., length.cumsum()[:-1]]/length.sum()
    theta = 2*np.pi*unit
    circle = np.column_stack((np.cos(theta), np.sin(theta)))
    center = (length[:, None]*(ring + np.roll(ring, -1, axis=0))/2).sum(0)/length.sum()
    uniform = np.arange(512)/512
    regular = np.column_stack([np.interp(uniform, unit, column, period=1.) for column in ring.T])
    regular = ndimage.gaussian_filter1d(regular, 15, axis=0, mode="wrap")
    rounded = np.column_stack([np.interp(unit, uniform, column, period=1.) for column in regular.T])
    ring_ids = np.r_[seam, np.arange(len(kept), len(kept)+len(rear))]
    rear_local = np.column_stack((rear[:, 0]+pivot[0], np.full(len(rear), cut), rear[:, 1]+pivot[2]))
    layers, chart, cap_geo, cap_tex = [kept, rear_local], [circle], [], []
    n = len(unit)
    prev, prev_uv = ring_ids, np.arange(n)
    span = np.ptp(ring[:, 0])
    rise = np.clip(cut-np.quantile(local[:, 1], .004), .13*span, .33*span)
    for j in range(1, 25):
        angle = j*np.pi/50
        radius = np.cos(angle)
        contour = ring + min(1., 3*np.sin(angle))*(rounded-ring)
        xy = center + radius*(contour-center) + pivot[[0, 2]]
        layers.append(np.column_stack((xy[:, 0], np.full(n, cut-rise*np.sin(angle)), xy[:, 1])))
        nxt = np.arange(n)+len(kept)+len(rear)+(j-1)*n
        next_uv = np.arange(n)+j*n
        for before, after, out in ((prev, nxt, cap_geo), (prev_uv, next_uv, cap_tex)):
            out.extend((np.column_stack((np.roll(before, -1), before, after)),
                        np.column_stack((np.roll(before, -1), after, np.roll(after, -1)))))
        chart.append(radius*circle)
        prev, prev_uv = nxt, next_uv
    layers.append(np.array([[center[0]+pivot[0], cut-rise, center[1]+pivot[2]]]))
    chart.append(np.zeros((1, 2)))
    capped = np.vstack(layers)
    for prev_ring, pole, out in ((prev, len(capped)-1, cap_geo), (prev_uv, 25*n, cap_tex)):
        out.append(np.column_stack((np.roll(prev_ring, -1), prev_ring, np.full(n, pole))))
    new_faces = np.vstack((body, *cap_geo)).astype(np.int32)
    _, edges, _, count, winding = edge_counts(new_faces)
    boundary = edges[count == 1]
    if np.any(count > 2) or np.any(winding[count == 2] != 0) or (capped[boundary, 1] < cut-1e-8).any():
        raise UnsupportedCrown("Nonmanifold seam, inconsistent winding, or remaining open top")
    ring_chart = place_cap_uv(body_uv, body, circle)
    chart_center = ring_chart[0] - (ring_chart.max(0)-ring_chart.min(0))/np.ptp(circle, axis=0)*circle[0]
    chart_scale = np.ptp(ring_chart, axis=0)/np.ptp(circle, axis=0)
    cap_uv = chart_center+np.vstack(chart)*chart_scale
    new_uv_faces = np.vstack((body, len(body_uv)+np.vstack(cap_tex))).astype(np.int32)
    result = {"vertices": (capped @ axes-frame[:3, 3]) @ frame[:3, :3], "faces": new_faces,
              "uv": np.vstack((body_uv, cap_uv)), "uv_faces": new_uv_faces,
              "crown_face_mask": np.arange(len(new_faces)) >= len(body)}
    original_boundary = edge_counts(faces)
    old_edges = original_boundary[1][original_boundary[3] == 1]
    audit = {"status": "inferred", "method": "display dome on an eye-aligned planar cut; posterior below the cut stays open",
             "added_triangles": len(new_faces)-len(body), "retained_or_clipped_triangles": len(body),
             "cut_height": float(cut), "height_above_cut": float(rise), "shared_cut_vertices": len(seam),
             "open_edges_above_cut_before": int(np.any(local[old_edges, 1] < cut-1e-8, axis=1).sum()),
             "open_edges_above_cut_after": 0, "simple_cut_circumference": True, "observed_crown": False,
             "visible_collar_neutral_placeholder_fraction": unsupported, "posterior_display_trim": flank}
    return result, audit
