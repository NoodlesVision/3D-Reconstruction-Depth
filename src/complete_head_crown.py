"""Complete the inferred crown of the case-9 angular head mesh."""

import argparse
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from scipy import sparse
from scipy.ndimage import binary_dilation
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scipy.spatial import Delaunay, cKDTree

from face_refinement_quality import _triangle_overlap


class UnsupportedCrown(ValueError):
    """The observed rim cannot support a validated inferred cap."""


def edge_counts(faces):
    oriented = faces[:, (0, 1, 1, 2, 2, 0)].reshape(-1, 2)
    edges, inverse, count = np.unique(np.sort(oriented, axis=1), axis=0, return_inverse=True, return_counts=True)
    winding = np.bincount(inverse, np.where(oriented[:, 0] < oriented[:, 1], 1., -1.))
    return oriented, edges, inverse, count, winding


def crown_rim(faces, directions, lower_collar):
    oriented, _, inverse, count, _ = edge_counts(faces)
    outside = oriented[count[inverse] == 1]
    following = dict(outside)
    if len(following) != len(outside) or len(np.unique(outside[:, 1])) != len(outside):
        raise UnsupportedCrown("Expected oriented, non-branching head boundaries")
    beta = np.arcsin(np.clip(directions[:, 1], -1., 1.))
    start = int(outside[np.argmin(beta[outside[:, 0]]), 0])
    chain = [start]
    while following[chain[-1]] != start:
        chain.append(following[chain[-1]])
    chain = np.asarray(chain)
    lower = beta[chain] >= lower_collar
    if not lower.any():
        raise UnsupportedCrown("Crown boundary does not reach the lower collar")
    a = np.flatnonzero(lower)[0]+1
    b = np.flatnonzero(lower[::-1])[0]+1
    seam = np.r_[chain[-b:], chain[:a]]
    yaw = np.arctan2(directions[:, 0], -directions[:, 2])
    if yaw[seam[0]] < 1.3 or yaw[seam[-1]] > -1.3:
        raise UnsupportedCrown("Crown endpoints do not reach both posterior side boundaries")
    # Join the open crown only above the ears. Along the rear arc, raise the
    # free edge toward the crown instead of extending down the unseen neck.
    u = np.linspace(0, 1, 154)[1:-1]
    theta = (1-u)*yaw[seam[-1]] + u*(yaw[seam[0]]-2*np.pi)
    arc_beta = (1-u)*beta[seam[-1]] + u*beta[seam[0]] - np.deg2rad(12.)*np.sin(np.pi*u)**2
    arc = np.column_stack((np.cos(arc_beta)*np.sin(theta), np.sin(arc_beta), -np.cos(arc_beta)*np.cos(theta)))
    ring = np.vstack((directions[seam], arc))
    # Central projection sends straight edges to straight edges. Using this
    # plane gives an exact 2D check for the shared 3D boundary segments.
    planar = ring[:, [0, 2]] / -ring[:, 1, None]
    return seam, planar


def triangulate_cap(ring):
    polygon = ring.astype(np.float32)
    low, high = ring.min(axis=0), ring.max(axis=0)
    rim_ids = np.arange(len(ring))
    rim_edges = np.sort(np.column_stack((rim_ids, np.roll(rim_ids, -1))), axis=1)
    for spacing in (.036, .031, .047):
        u, v = np.meshgrid(np.arange(low[0], high[0], spacing), np.arange(low[1], high[1], spacing*np.sqrt(.75)))
        u[1::2] += spacing/2
        grid = np.column_stack((u.ravel(), v.ravel()))
        interior = np.fromiter((cv2.pointPolygonTest(polygon, tuple(p), True) > .011 for p in grid), bool, len(grid))
        points = np.vstack((ring, grid[interior]))
        faces = Delaunay(points).simplices
        center = points[faces].mean(axis=1)
        interior_faces = np.fromiter((cv2.pointPolygonTest(polygon, tuple(p), False) >= 0 for p in center), bool, len(center))
        faces = faces[interior_faces]
        _, edges, _, incidence, _ = edge_counts(faces)
        edge_key = lambda q: q[:, 0]*len(points) + q[:, 1]
        if np.array_equal(np.sort(edge_key(edges[incidence == 1])), np.sort(edge_key(rim_edges))):
            # The boundary of the new faces must oppose the source rim.
            if cv2.contourArea(polygon, oriented=True) > 0:
                faces = faces[:, [0, 2, 1]]
            return points, faces
    raise UnsupportedCrown("Triangulation did not preserve every crown boundary edge")


def quadratic(directions):
    x, z = directions[:, 0], directions[:, 2]
    return np.column_stack((np.ones(len(x)), x, z, x*x, x*z, z*z))


def crown_radii(points, faces, source_directions, source_radii, seam):
    rays = np.column_stack((points[:, 0], -np.ones(len(points)), points[:, 1]))
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    collar = np.flatnonzero(source_directions[:, 1] < -.43)
    distance = cKDTree(source_directions[seam]).query(source_directions[collar])[0]
    collar = collar[distance < .20]
    weight = np.exp(-.5*(distance[distance < .20]/.13)**2)
    q = quadratic(source_directions[collar])
    measured = source_radii[collar]
    robust = weight.copy()
    for _ in range(4):
        scale = np.sqrt(robust)
        fit = np.linalg.lstsq(q*scale[:, None], measured*scale, rcond=None)[0]
        residual = np.abs(measured - q@fit)
        cutoff = 2.8*np.median(residual) + 1e-5
        robust = weight * np.minimum(1., cutoff/np.maximum(residual, 1e-7))
    bounds = np.percentile(measured, [12, 90])
    reference = np.clip(quadratic(rays)@fit, *bounds)

    # Match the source seam exactly and taper its residual into the inferred
    # surface using a screened finite-element Laplacian in the crown plane.
    corners = points[faces]
    twice_area = np.abs(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]))
    count = len(points)
    matrix = sparse.csr_matrix((count, count), dtype=float)
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        cot = .5*np.einsum("ij,ij->i", corners[:, a] - corners[:, c], corners[:, b] - corners[:, c])/twice_area
        i, j = faces[:, a], faces[:, b]
        matrix += sparse.csr_matrix((np.r_[cot,cot], (np.r_[i,j], np.r_[j,i])), shape=(count,count))
    matrix.data = np.maximum(matrix.data, 0.)
    mass = np.bincount(faces.ravel(), weights=np.repeat(twice_area/6,3), minlength=count)
    laplace = sparse.diags(np.asarray(matrix.sum(axis=1)).ravel() + mass/.30**2) - matrix
    n = len(seam)
    difference = source_radii[seam] - reference[:n]
    correction = spsolve(laplace[n:, n:], -laplace[n:, :n]@difference)
    return rays, reference + np.r_[difference, correction]


def place_cap_uv(source_uv, source_faces, points):
    # Pack an independent continuous crown chart into a certified unused atlas
    # rectangle. Original texture vertices and corner indices stay exact.
    size = 512
    occupancy = np.zeros((size,size), dtype=np.uint8)
    q = np.rint(source_uv[source_faces]*((size-1)*16)).astype(np.int32)
    for face in q:
        cv2.fillConvexPoly(occupancy, face, 1, shift=4)
    unused = ~binary_dilation(occupancy, iterations=3)
    span = np.ptp(points, axis=0)
    heights = np.zeros(size, dtype=int)
    best = (0., None)
    for bottom, row in enumerate(unused):
        heights = (heights+1)*row
        stack = []
        for right, height in enumerate(np.r_[heights, 0]):
            left = right
            while stack and stack[-1][1] > height:
                left, high = stack.pop()
                scale = min((right-left-2)/span[0], (high-2)/span[1])
                if scale > best[0]:
                    best = (scale, (left+1, bottom-high+2))
            if not stack or stack[-1][1] < height:
                stack.append((left, height))
    if best[1] is None or best[0]*min(span) < 35:
        raise UnsupportedCrown("No free native UV atlas space for the inferred crown")
    return (np.asarray(best[1]) + (points - points.min(axis=0))*best[0])/(size-1)


def collision_check(vertices, input_faces, patch_faces):
    """Check all nonadjacent triangle pairs incident to the new cap."""
    patch = vertices[patch_faces]
    previous = vertices[input_faces]
    patch_min,patch_max = patch.min(axis=(0,1)),patch.max(axis=(0,1))
    tolerance = np.ptp(vertices, axis=0).max()*1e-9
    applicable = np.all((previous.min(axis=1) <= patch_max+tolerance) &
                        (previous.max(axis=1) >= patch_min-tolerance), axis=1)
    candidates = np.vstack((patch_faces, input_faces[applicable]))
    corners = vertices[candidates]
    low, high = corners.min(axis=1), corners.max(axis=1)
    center = (low+high)/2
    radius = (high-center).max(axis=1)
    tree = cKDTree(center)
    tests = 0
    for a in range(0, len(patch), 512):
        ids = np.arange(a, min(a+512, len(patch)))
        coarse = tree.query_ball_point(center[ids], radius[ids]+radius.max()+tolerance, p=np.inf)
        i = np.repeat(ids, [len(x) for x in coarse])
        j = np.concatenate(coarse).astype(int)
        same_box = (i < j) & np.all((low[i] <= high[j]+tolerance) & (low[j] <= high[i]+tolerance), axis=1)
        i,j = i[same_box],j[same_box]
        unrelated = ~np.any(candidates[i, :, None] == candidates[j, None, :], axis=(1, 2))
        i,j = i[unrelated],j[unrelated]
        tests += len(i)
        hits = _triangle_overlap(corners[i], corners[j], tolerance)
        if np.any(hits):
            raise UnsupportedCrown(f"Inferred crown introduces {np.count_nonzero(hits)} overlapping triangle pairs")
    return tests


def complete_crown(source, camera, report):
    """Extend only the source upper boundary and retain the old mesh prefix."""
    vertices, faces, uv = (source[k] for k in ("vertices","faces","uv"))
    original_uv_faces = source["uv_faces"] if "uv_faces" in source else faces
    front = np.asarray(camera["views"]["F"]["world_to_camera"])
    pivot = np.asarray(report["pivot_in_front_camera"])
    local = vertices @ front[:3, :3].T + front[:3, 3]
    radial = local-pivot
    radius = np.linalg.norm(radial,axis=1)
    seam, ring = crown_rim(faces, radial/radius[:, None], np.deg2rad(-28.))
    points, cap = triangulate_cap(ring)
    directions, r = crown_radii(points, cap, radial/radius[:, None], radius, seam)
    n = len(seam)
    inferred = pivot+directions[n:]*r[n:, None]
    inverse = np.linalg.inv(front)
    inferred_world = inferred@inverse[:3, :3].T+inverse[:3, 3]
    combined = np.vstack((vertices, inferred_world))
    global_ids = np.r_[seam, np.arange(len(vertices), len(combined))]
    new_faces = global_ids[cap].astype(np.int32)
    all_faces = np.vstack((faces,new_faces))
    cap_uv = place_cap_uv(uv, original_uv_faces, points)
    all_uv = np.vstack((uv, cap_uv))
    all_uv_faces = np.vstack((original_uv_faces, len(uv)+cap)).astype(np.int32)
    _, edges, _, count, winding = edge_counts(all_faces)
    normals = np.cross(combined[new_faces[:, 1]]-combined[new_faces[:, 0]], combined[new_faces[:, 2]]-combined[new_faces[:, 0]])
    graph = sparse.coo_matrix((np.ones(len(edges),dtype=bool),edges.T),shape=(len(combined),len(combined))).tocsr()
    components = connected_components(graph, directed=False, return_labels=False)
    if np.any(count>2) or np.any((count==2) & (winding!=0)) or np.any(np.linalg.norm(normals,axis=1)<1e-12) or components!=1:
        raise UnsupportedCrown("Inferred crown failed manifold, area, connectivity, or winding checks")
    collision_tests = collision_check(combined, faces, new_faces)
    marker = np.arange(len(all_faces)) >= len(faces)
    result = dict(vertices=combined, faces=all_faces, uv=all_uv, uv_faces=all_uv_faces,
                  crown_face_mask=marker, crown_rim_old_indices=seam)
    audit = dict(vertex_count=len(combined), triangle_count=len(all_faces), added_vertices=len(inferred),
                 added_triangles=len(new_faces), shared_crown_rim_vertices=n, connected_components=components,
                 open_boundary_edges=int(np.count_nonzero(count==1)), nonmanifold_edges=0,
                 degenerate_crown_faces=0, added_nonadjacent_triangle_overlaps=0,
                 nonadjacent_triangle_pairs_exact_checked=collision_tests,
                 original_geometry_and_atlas_prefix_unchanged=True,
                 inferred_bounds_front_frame=[inferred.min(axis=0).tolist(), inferred.max(axis=0).tolist()],
                 crown_uv_bounds=[cap_uv.min(axis=0).tolist(),cap_uv.max(axis=0).tolist()],
                 crown_uv_layout="separate continuous cap chart, packed in unused original atlas area",
                 crown_provenance="inferred from a fitted source crown collar; no image observation of the rear or zenith was assumed")
    return result, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    camera_path = args.input / "camera.json"
    camera = json.loads(camera_path.read_text(encoding="utf-8"))
    report = json.loads((args.input/"geometry_report.json").read_text(encoding="utf-8"))
    with np.load(args.input/"mesh.npz", allow_pickle=False) as source:
        result, audit = complete_crown(source, camera, report)
    args.output.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(args.output/"mesh.npz", **result)
    shutil.copyfile(camera_path, args.output/"camera.json")
    if "mesh_validation" in report:
        report["input_mesh_validation"] = report.pop("mesh_validation")
    report.update(vertex_count=audit["vertex_count"], triangle_count=audit["triangle_count"], crown_repair=audit)
    (args.output/"geometry_report.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(audit, indent=2),flush=True)


if __name__ == "__main__":
    main()
