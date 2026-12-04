"""Refine the open display boundary of an already delivered V5 reconstruction."""

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from audit_beining_features import orbit_views, render_views
from audit_head_fusion import save_panels, screen_surface
from beining_delivery import finalize, index
from beining_display import measure_upper_collar
from beining_display_crown import clip_surface
from beining_inputs import VIEWS, write_json
from beining_jaw_boundary import fair_outline, relax_lower_curve
from mesh_topology import edge_counts
from file_hash import digest
from fuse_head_case9 import head_samples
from reconstruction_kernels import make_mesh, radial_bins, radial_samples
from texture_head_case9 import (UNOBSERVED, bake_rows, load_camera, primary_normals, project,
                               rasterize, read_mask, write_obj, write_package)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def chart_coordinates(uv, shape):
    height, width = shape
    return (uv[..., 0]-.025)*(width-1)/.95, (.975-uv[..., 1])*(height-1)/.95


def raster_uv(uv, faces, size):
    xy = ((uv*[1,-1]+[0,1])*np.asarray(size)-.5).astype(np.float32)
    return rasterize(xy, faces, *size, np.empty(0, np.float32))


def compact_mesh(vertices, faces, uv, support=None):
    used, indices = np.unique(faces, return_inverse=True)
    result = {"vertices": vertices[used], "faces": indices.reshape(-1, 3).astype(np.int32),
              "uv": uv[used], "crown_face_mask": np.zeros(len(faces), bool)}
    if support is not None:
        result["depth_supported"] = support[used]
    return result


def single_surface(mesh):
    v, f, u = (mesh[k] for k in ("vertices", "faces", "uv"))
    _, edges, _, counts, winding = edge_counts(f)
    graph = coo_matrix((np.ones(len(edges)), edges.T), shape=(len(v), len(v))).tocsr()
    n, groups = connected_components(graph, directed=False)
    if n > 1:
        main = np.bincount(groups).argmax()
        f = f[groups[f[:,0]] == main]
    if (counts > 2).any() or (winding[counts == 2] != 0).any():
        raise ValueError("The edge refinement produced inconsistent triangle connectivity")
    return compact_mesh(v, f, u, mesh.get("depth_supported"))


def remove_pinched_triangles(mesh):
    """Release a free-edge pinch made of two triangles sharing only one vertex."""
    v,f,u = (mesh[k] for k in ("vertices","faces","uv"))
    _, edges, _, counts, _ = edge_counts(f)
    degree = np.bincount(edges[counts==1].ravel(),minlength=len(v))
    keep = np.ones(len(f),bool)
    for vertex in np.flatnonzero(degree==4):
        incident = np.flatnonzero((f==vertex).any(axis=1))
        if len(incident)==2 and len(np.intersect1d(*f[incident]))==1:
            a,b,c = np.moveaxis(v[f[incident]],1,0)
            area = np.linalg.norm(np.cross(b-a,c-a),axis=1)
            keep[incident[area.argmin()]] = False
    if keep.all():
        return mesh
    return single_surface({"vertices":v,"faces":f[keep],"uv":u})


def face_photo_support(base, points, normals, *, tolerance=.085, clearance_px=2.):
    """Match the candidate through each calibrated view to visible facial tissue."""
    support = np.zeros(len(points), np.uint8)
    if not len(points):
        return support
    for view in VIEWS:
        with np.load(base/"depth"/f"{view}.npz", allow_pickle=False) as camera:
            depth = camera["depth"]
            pose = camera["world_to_camera"]
            xy, z = project(points, camera["intrinsics"], pose)
            valid_depth = camera["valid"]
        with Image.open(base/f"face_mask_{view}.png") as mask:
            face = cv2.resize(np.asarray(mask), depth.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
        clearance = cv2.distanceTransform(face.astype(np.uint8), cv2.DIST_L2, 5)
        x, y = np.rint(xy).astype(int).T
        h,w = depth.shape
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        x, y = x.clip(0,w-1), y.clip(0,h-1)
        to_camera = -pose[:3,3] @ pose[:3,:3] - points
        facing = np.sum(normals*to_camera, axis=1) > .05*np.linalg.norm(to_camera, axis=1)
        measured = depth[y,x]
        visible = inside & facing & (clearance[y,x] >= clearance_px) & (z > 0)
        if tolerance is not None:
            visible &= valid_depth[y,x] & (np.abs(z-measured) <= tolerance*measured)
        support += visible
    return support


def recover_jaw(base, mesh, geometry):
    lower, upper = np.asarray(geometry["angular_limits_degrees"]) * (np.pi/180)
    width, height = geometry["angular_grid_wh"]
    shape = height, width
    x, y = (np.rint(a).astype(int) for a in chart_coordinates(mesh["uv"], shape))
    domain = np.zeros(shape, bool)
    domain[y,x] = True
    support = domain.copy()
    support[y,x] = mesh["depth_supported"]
    front, frames, samples, weights, _ = head_samples(base/"depth", load(base/"head_rois.json"), 0, True)
    pivot = np.array(geometry["pivot_in_front_camera"])
    local = mesh["vertices"] @ front[:3,:3].T + front[:3,3]
    xyz = np.zeros((*shape,3))
    xyz[y,x] = mesh["vertices"]
    width_3d = np.ptp(np.quantile(local[:,0], [.02,.98]))
    radius = np.zeros(shape)
    radius[y,x] = np.linalg.norm(local-pivot, axis=1)
    distance, nearest = ndimage.distance_transform_edt(~domain, return_indices=True)
    nearby = tuple(nearest)
    nearest_radius = radius[nearby]
    stacked = []
    for view in VIEWS:
        center = np.asarray(frames[view]["center_in_front"])
        angles, radii, quality = radial_samples(samples[view], weights[view], pivot, center, width_3d/2, view == "F")
        count, mass, weighted = radial_bins(angles, radii, quality, lower, upper, width, height)
        confidence = ndimage.gaussian_filter(mass, 1.35)
        radii = ndimage.gaussian_filter(weighted, 1.35) / np.maximum(confidence, 1e-12)
        valid = ((ndimage.distance_transform_edt(count == 0) <= 2.9) &
                 (np.abs(radii-nearest_radius) <= .12*width_3d))
        stacked.append((radii, np.where(valid, confidence, 0.)))
    mean = sum(r*w for r,w in stacked) / np.maximum(sum(w for _,w in stacked), 1e-12)
    beta = np.linspace(lower[1], upper[1], height)
    yaw = np.linspace(lower[0], upper[0], width)
    envelope = (beta[:,None] > .19) & (np.abs(yaw[None,:]) < np.deg2rad(115))
    supported = (sum(w for _,w in stacked) > 1e-5) & envelope
    grow = ~domain & supported & (distance <= max(5., .034*width))
    # Attach only to the established jaw. One-view observations can widen the
    # contour by a few cells, while wider gaps need compatible observations.
    votes = sum((w > 1e-5).astype(np.int8) for _,w in stacked)
    grow &= (votes >= 2) | (distance <= .016*width)
    joined = ndimage.binary_closing(domain | grow, iterations=2)
    grow &= joined
    # Blend any model-depth bias back to the measured boundary.
    mix = np.clip(distance / 9., 0., .70)
    theta, pitch = np.meshgrid(yaw, beta)
    rays = np.stack((np.cos(pitch)*np.sin(theta), np.sin(pitch), -np.cos(pitch)*np.cos(theta)), axis=-1)
    candidate_radius = nearest_radius*(1-mix) + mean*mix
    to_world = lambda direction, r: (direction*r[:,None] + pivot - front[:3,3]) @ front[:3,:3]
    xyz[grow] = to_world(rays[grow], candidate_radius[grow])
    legacy_count = int((domain | grow).sum())
    lateral = (np.abs(theta) > np.deg2rad(42)) & (np.abs(theta) < np.deg2rad(123))
    cheek = (~domain & ~grow & lateral & (pitch > -.09) & (pitch < 1.14) &
             (distance <= .034*width) & (votes > 0))
    proposed = to_world(rays[cheek],candidate_radius[cheek])
    approved = face_photo_support(base, proposed, rays[cheek] @ front[:3,:3]) > 0
    xyz[cheek] = proposed
    cheek[cheek] = approved
    # Keep the original chart spacing so the new edge doesn't resample the crown again.
    jaw_count = int(grow.sum())
    grow |= cheek
    domain |= grow
    support |= grow
    # Close only narrow cheek notches between existing parts of the rim. The
    # candidate must still lie on the photographed face in a calibrated view.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(29,19))
    closed = cv2.morphologyEx(domain.astype(np.uint8),cv2.MORPH_CLOSE,kernel)>0
    bridge = (closed & ~domain & lateral & (pitch>-.07) &
              (distance <= .021*width))
    normalized = ndimage.gaussian_filter(domain.astype(float),4)
    patch_radius = np.zeros(shape)
    patch_radius[y,x] = radius[y,x]
    patch_radius[grow] = candidate_radius[grow]
    patch_radius = ndimage.gaussian_filter(patch_radius,4) / np.maximum(normalized,1e-9)
    proposed = to_world(rays[bridge],patch_radius[bridge])
    approved = face_photo_support(base,proposed,rays[bridge] @ front[:3,:3],
                                  tolerance=None,clearance_px=1.5)>0
    xyz[bridge] = proposed
    bridge[bridge] = approved
    domain |= bridge
    grow |= bridge

    # Limit sampling to the recorded working image resolution and footprint.
    # Reposition samples within the baked chart so the original UVs remain valid.
    target = min(182000, max(12000, round(.54*np.median([len(s) for s in samples.values()]))))
    ratio = min(1., np.sqrt(target / legacy_count))
    nw, nh = max(2, round(width*ratio)), max(2, round(height*ratio))
    gy, gx = np.meshgrid(np.linspace(0,height-1,nh), np.linspace(0,width-1,nw), indexing="ij")
    coords = gy, gx
    nearest = tuple(ndimage.distance_transform_edt(~domain, return_distances=False, return_indices=True))
    extrapolated = xyz[nearest]
    values = np.stack([ndimage.map_coordinates(extrapolated[:,:,j], coords, order=1) for j in range(3)], axis=-1)
    present = ndimage.map_coordinates(domain.astype(np.float32), coords, order=1) >= .50
    observed = ndimage.map_coordinates(support.astype(np.float32), coords, order=1) >= .5
    # The established diagonal and indexing come from the V5 chart builder.
    _, faces, uv = make_mesh(np.ones(present.shape), present, lower, upper, pivot, front)
    ix, iy = (np.rint(a).astype(int) for a in chart_coordinates(uv, present.shape))
    chart = single_surface({"vertices": values[iy,ix], "faces": faces, "uv": uv,
                            "depth_supported": observed[iy,ix]})
    info = {"sampled_head_pixels": {v:len(samples[v]) for v in VIEWS}, "density_target": target,
            "chart_resolution_wh": [nw,nh], "supported_jaw_cells_restored": jaw_count,
            "photo_supported_cheek_cells_restored": int(cheek.sum()),
            "interpolated_cheek_notch_cells": int(bridge.sum())}
    return chart, info, grow


def clip_open_body(mesh, field):
    """Shorten free edges without punching holes through the interior."""
    v, f, u = (mesh[k] for k in ("vertices", "faces", "uv"))
    rejected = field <= 0
    if not rejected.any():
        return mesh, 0
    _, edges, _, counts, _ = edge_counts(f)
    removed_edges = edges[rejected[edges].all(axis=1)]
    graph = coo_matrix((np.ones(len(removed_edges),bool),removed_edges.T),
                       shape=(len(v),len(v))).tocsr()
    _, labels = connected_components(graph, directed=False)
    boundary = np.unique(edges[counts == 1])
    exterior = np.isin(labels, labels[boundary[rejected[boundary]]])
    # A free-edge trim must not punch a new hole through the interior.
    field = np.where(rejected & ~exterior, np.maximum(1e-10,-field), field)
    v, f, u, _ = clip_surface(v, f, u, field)
    return single_surface({"vertices": v, "faces": f, "uv": u}), int(np.count_nonzero(field<=0))


def trim_crown_tips(mesh, camera, pivot, collar):
    """Retain the frontal crest and use a smoothly deeper cut at the rear tips."""
    vertices = mesh["vertices"]
    pose = np.asarray(camera["world_to_camera"])
    local = vertices@pose[:3,:3].T + pose[:3,3]
    width = np.ptp(np.quantile(local[:,0],[.025,.975]))
    relative = local-pivot
    yaw = np.abs(np.rad2deg(np.arctan2(relative[:,0],-relative[:,2])))
    mix = np.clip((yaw-38.)/72.,0.,1.)
    mix = mix*mix*(3-2*mix)
    level = vertices@collar["plane_normal_world"]-collar["plane_offset_world"]
    field = level + width*(.105*(1-mix)-.062*mix)
    return clip_open_body(mesh,field)


def gray(rgb):
    return np.max(np.abs(rgb.astype(np.int16)-np.array(UNOBSERVED)), axis=-1) <= 3


def remove_lower_fringe(base, mesh, atlas, inset, geometry):
    """Trim only unresolved lower-rim strips that are open to the exterior."""
    uv = mesh["uv"]*(1-2*inset)+inset
    size = np.array(atlas.shape[1::-1])
    coarse = tuple(np.rint(1370*size/size.max()).astype(int))
    covered = raster_uv(uv,mesh["faces"],coarse)[0]>=0
    clearance = cv2.distanceTransform(covered.astype(np.uint8),cv2.DIST_L2,5)
    image = cv2.resize(atlas,coarse,interpolation=cv2.INTER_NEAREST)
    y,x = np.indices(covered.shape)
    u = (np.stack(((x+.5)/coarse[0],1-(y+.5)/coarse[1]),axis=-1)-inset)/(1-2*inset)
    lower, upper = np.asarray(geometry["angular_limits_degrees"])
    theta = lower[0] + (upper[0]-lower[0])*(u[:,:,0]-.025)/.95
    beta = lower[1] + (upper[1]-lower[1])*(.975-u[:,:,1])/.95
    # The remaining dark tabs below the ears and chin are fixture/background
    # leaks. Facial features and the ear band stay outside this search.
    dark = (image.max(axis=2) < 29) & (((np.abs(theta)>84)&(beta>11)) | (beta>35))
    near_cheek = (np.abs(theta)>46) & (np.abs(theta)<122) & (beta>-.5)
    opened = cv2.morphologyEx(covered.astype(np.uint8),cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15)))>0
    thin = near_cheek & covered & ~opened
    poor = covered & (beta>9) & (gray(image) | dark)
    poor |= thin
    strip = ndimage.binary_propagation(poor & (clearance<3.5),mask=poor)
    if not strip.any():
        return mesh, 0, 0
    field = ndimage.distance_transform_edt(~strip)-ndimage.distance_transform_edt(strip)
    field = ndimage.gaussian_filter(field.astype(np.float32),2.3)
    p = (uv*[1,-1]+[0,1])*coarse-.5
    signed = np.empty(len(p),np.float32)
    for i in range(0,len(p),16000):
        x,y = p[i:i+16000].astype(np.float32).T
        signed[i:i+len(x)] = cv2.remap(field,x[None],y[None],cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_REPLICATE)[0]
    field = signed-.25
    candidates = field<=0
    vertices,faces = mesh["vertices"],mesh["faces"]
    normals = primary_normals(vertices,faces)
    protected = face_photo_support(base,vertices[candidates],normals[candidates],tolerance=.10)>0
    field[candidates] = np.where(protected,np.maximum(.25,-field[candidates]),field[candidates])
    clipped,count = clip_open_body(mesh,field)
    return clipped,count,int(protected.sum())


def repair_color(base, photos, mesh, atlas, provenance, inset, additions, sources):
    v, f, uv = (mesh[k] for k in ("vertices","faces","uv"))
    norm = primary_normals(v,f)
    tex = uv*(1-2*inset)+inset
    size = atlas.shape[1::-1]
    x, y = (np.rint(a).astype(int).clip(0,b-1) for a,b in zip(chart_coordinates(uv,additions.shape), additions.shape[::-1]))
    new = additions[y,x]
    ids, _, _, _, _ = raster_uv(tex,f,tuple(round(d*1200/max(size)) for d in size))
    coverage = ids>=0
    clearance = cv2.distanceTransform(coverage.astype(np.uint8),cv2.DIST_L2,5)
    neighborhood = np.zeros(len(f), bool)
    neighborhood[ids[coverage & (clearance < 54)]] = True
    active = f[neighborhood | new[f].any(axis=1)]
    # Work on a reduced boundary set so the high-resolution facial texture is untouched.
    ids, a, b, _, overlap = raster_uv(tex,active,size)
    if overlap:
        raise ValueError("Overlapping UV interiors in the repaired rim")
    polygon = read_mask(base/"head_rois.json")
    cameras = []
    for view in VIEWS:
        camera = load_camera(view,base/"depth",photos,polygon,v,f)[0]
        with Image.open(base/f"face_mask_{view}.png") as im:
            tissue = cv2.resize(np.asarray(im),camera.depth.shape[::-1],interpolation=cv2.INTER_NEAREST)>0
        lip_y = np.asarray(sources[view]["landmarks68_native"])[48:60,1].mean()
        start = int(lip_y*camera.depth.shape[0]/sources[view]["native_wh"][1])
        boundary = cv2.distanceTransform(tissue.astype(np.uint8),cv2.DIST_L2,5)
        camera.mask_distance[start:] = np.minimum(camera.mask_distance[start:],boundary[start:])
        cameras.append(camera)
    lit = extended = 0
    is_new = new[active].any(axis=1)
    targets = np.zeros(atlas.shape[:2],bool)
    for top in range(0,len(ids),96):
        sl = slice(top,top+96)
        face = ids[sl]
        selected = (face >= 0) & (gray(atlas[sl]) | is_new[np.maximum(0,face)])
        targets[sl] = selected
        yy,xx = np.nonzero(selected)
        if not len(yy):
            continue
        # Reliable picture projection selected by geometry, camera visibility and depth.
        color, owner, _, _ = bake_rows(face[selected],a[sl][selected],b[sl][selected],
                                      v,active,norm,cameras,.095,.16,None)
        yy += top
        valid = owner >= 0
        atlas[yy[valid],xx[valid]] = color[valid]
        provenance[yy[valid],xx[valid]] = owner[valid]+1
        lit += int(valid.sum())
    remaining = targets & gray(atlas)
    # Infill thin unphotographed margins from the adjacent UV chart only.
    # Estimate coarse color first, with a mask to avoid mixing background.
    coarse = coverage.shape[::-1]
    colors = cv2.resize(atlas,coarse,interpolation=cv2.INTER_NEAREST)
    seed = coverage & ~gray(colors) & (colors.max(axis=2) > 28)
    distance, near = ndimage.distance_transform_edt(~seed, return_indices=True)
    small = coverage & (distance <= .030*max(coarse))
    colors = ndimage.gaussian_filter(colors[tuple(near)].astype(np.float32),(.8,.8,0))
    for top in range(0,len(ids),96):
        sl = slice(top,top+96)
        yy,xx = np.nonzero(remaining[sl])
        if not len(yy):
            continue
        yy += top
        cy = np.minimum(coarse[1]-1,(yy*coarse[1]/size[1]).astype(int))
        cx = np.minimum(coarse[0]-1,(xx*coarse[0]/size[0]).astype(int))
        use = small[cy,cx]
        atlas[yy[use],xx[use]] = np.rint(colors[cy[use],cx[use]]).astype(np.uint8)
        extended += int(use.sum())
    return {"rebaked_texels_from_photos": lit, "small_margin_color_extensions": extended,
            "remaining_neutral_rim_texels": int(remaining.sum())-extended}


def underside_views(base):
    reference = {}
    c = load(base/"camera.json")["views"]["F"]
    front = np.asarray(c["world_to_camera"])
    with np.load(base/"mesh.npz") as mesh:
        xyz = mesh["vertices"] @ front[:3,:3].T + front[:3,3]
    span = np.ptp(xyz[:,1])
    center = np.median(xyz,axis=0)+[0,0,.1*span]
    for key, yaw, pitch in (("Lower L", -53, -48), ("Lower R", 53, -48), ("Lower F", 0, -37)):
        y,p = np.deg2rad([yaw,pitch])
        axis = np.array([-np.sin(y)*np.cos(p),np.sin(p),np.cos(y)*np.cos(p)])
        right = np.cross([0,1,0],axis)
        right /= np.linalg.norm(right)
        pose = np.eye(4)
        pose[:3,:3] = [right,np.cross(axis,right),axis]
        pose[:3,3] = -pose[:3,:3]@(center-2.3*span*axis)
        reference[key] = {"world_to_camera": (pose@front).tolist(), "frame_size_wh":[660,740],
                          "intrinsics":[[1100,0,330.],[0,1100,370.],[0,0,1]]}
    return reference


def trim_visible_slivers(base, mesh, geometry):
    """Remove unsupported free-edge fragments isolated in the underside silhouette."""
    v, f, uv = (mesh[k] for k in ("vertices","faces","uv"))
    marked = np.zeros(len(v),bool)
    for view in underside_views(base).values():
        size = tuple(view["frame_size_wh"])
        ids, _, _, _ = screen_surface(v,f,uv,f,np.array(size),view,size,front_only=True)
        visible = ids>=0
        labels, n = ndimage.label(visible,np.ones((3,3),bool))
        if n < 2:
            continue
        area = np.bincount(labels.ravel())
        main = 1+int(np.argmax(area[1:]))
        small = (area>=4) & (area<.008*area[main])
        small[0] = False
        faces = np.setdiff1d(np.unique(ids[small[labels]]),np.unique(ids[labels==main]))
        marked[np.unique(f[faces])] = True
    lo, hi = np.deg2rad(np.asarray(geometry["angular_limits_degrees"]))
    yaw = lo[0]+(hi[0]-lo[0])*(uv[:,0]-.025)/.95
    beta = lo[1]+(hi[1]-lo[1])*(.975-uv[:,1])/.95
    marked &= (beta>.14) | ((beta>-.03) & (np.abs(yaw)>1.64))
    if not marked.any():
        return mesh, 0
    support = face_photo_support(base, v[marked], primary_normals(v, f)[marked],
                                 tolerance=.02, clearance_px=2)
    marked[marked] = support==0
    return clip_open_body(mesh,np.where(marked,-1.,1.))


def inspect_rim(base, out, sources):
    reference = {**orbit_views(base), **underside_views(base)}
    before = render_views(base,reference)
    after = render_views(out,reference)
    report, panels = {}, []
    for name in ("Crown","Oblique","Lower L","Lower R"):
        original, a = before[name]
        revised, b = after[name]
        roi = cv2.boundingRect((a|b).astype(np.uint8))
        x,y,w,h = roi
        sl = np.s_[max(0,y-9):y+h+9,max(0,x-9):x+w+9]
        panels.append((name,[original[sl],revised[sl]]))
        report[name] = {"neutral_pixels_before_after": [int((a & gray(original)).sum()),int((b & gray(revised)).sum())],
                        "surface_pixels_before_after": [int(a.sum()),int(b.sum())]}
    save_panels(panels,out/"rim_comparison.jpg",("V5","Refined rim"))
    size, masks = read_mask(base/"head_rois.json")
    report["lower_photo_coverage"] = {}
    report["cheek_photo_boundary_coverage"] = {}
    for view in VIEWS:
        native = np.asarray(sources[view]["native_wh"])
        a, b = before[view][1], after[view][1]
        wh = np.asarray(a.shape[::-1])
        chin = (np.asarray(sources[view]["landmarks68_native"])[48:60,1].mean()+.5)*wh[1]/native[1]-.5
        polygon = np.rint(((masks[view]+.5)*wh/size-.5)*16).astype(np.int32)
        mask = cv2.fillPoly(np.zeros(a.shape,np.uint8),[polygon],1,shift=4).astype(bool)
        mask[:int(chin)] = False
        report["lower_photo_coverage"][view] = [float((f & mask).sum()/max(1,mask.sum())) for f in (a,b)]
        with Image.open(base/f"face_mask_{view}.png") as im:
            facial = cv2.resize(np.asarray(im),tuple(wh),interpolation=cv2.INTER_NEAREST)>0
        clearance = cv2.distanceTransform(facial.astype(np.uint8),cv2.DIST_L2,5)
        lm = (np.asarray(sources[view]["landmarks68_native"])+.5)*wh/native-.5
        span = np.ptp(lm[:17,0])
        y,x = np.ogrid[:a.shape[0],:a.shape[1]]
        rim = facial & (clearance <= .055*span) & (y > lm[36:48,1].mean())
        rim &= (y <= lm[:17,1].max()+.03*span) & (np.abs(x-lm[30,0]) > .12*span)
        report["cheek_photo_boundary_coverage"][view] = [
            float((f & rim).sum()/max(1,rim.sum())) for f in (a,b)]
    return report


def refine(base, inputs, out):
    geometry, camera, texture, fusion, photo = (load(base/k) for k in (
        "geometry_report.json","camera.json","texture_report.json","fusion_report.json","sources.json"))
    sources = photo["views"]
    if geometry["crown_repair"]["status"] != "original_edge":
        raise ValueError("Expected a complete original-edge V5 result")
    for view in VIEWS:
        if digest(inputs/"photos"/f"{view}_img_cross.jpg") != sources[view]["sha256"]:
            raise ValueError(f"{view} does not match the V5 input photograph")
    with np.load(base/"mesh.npz",allow_pickle=False) as d:
        mesh = dict(d)
    with Image.open(base/"head.png") as im, Image.open(base/"detail_source.png") as tags:
        atlas, provenance = np.array(im.convert("RGB")), np.array(tags)
    inset = texture["gutter_texels"]/np.array(atlas.shape[1::-1])
    chart, stats, additions = recover_jaw(base,mesh,geometry)
    trim_input = dict(geometry,angular_grid_wh=stats["chart_resolution_wh"])
    _, collar = measure_upper_collar(chart,base/"depth",camera["views"],trim_input,sources,atlas,
                                     chart["uv"]*(1-2*inset)+inset)
    stats.update(repair_color(base, inputs/"photos", chart, atlas, provenance, inset, additions, sources))
    chart, trimmed, protected = remove_lower_fringe(base, chart, atlas, inset, geometry)
    stats["unsupported_lower_vertices_trimmed"] = trimmed
    stats["photo_supported_fringe_vertices_retained"] = protected

    def support(points, normals, strong):
        tolerance, clearance = (.023, 3.) if strong else (.072, .5)
        return face_photo_support(base, points, normals, tolerance=tolerance, clearance_px=clearance) > 0

    chart, repaired, stats["jaw_boundary"] = fair_outline(chart, trim_input, camera["views"]["F"], support)
    final, stats["upper_vertices_trimmed"] = trim_crown_tips(
        single_surface(chart), camera["views"]["F"], geometry["pivot_in_front_camera"], collar)
    trim = {"status": "open_curve", "method": "forehead-preserving tapered crop of upper edge", "added_triangles": 0}
    final, stats["underside_sliver_vertices_trimmed"] = trim_visible_slivers(base, final, geometry)
    final = remove_pinched_triangles(final)
    for _ in range(2):
        faired_vertices = relax_lower_curve(final, geometry)
    stats["jaw_boundary"]["vertices_faired_at_arclength"] = faired_vertices
    stats["jaw_boundary"]["texture"] = repair_color(
        base, inputs/"photos", final, atlas, provenance, inset, repaired, sources)
    if len(final["vertices"]) >= 200000:
        raise ValueError("The refined display exceeds the vertex budget")

    keep = ("camera.json","depth_report.json","alignment_report.json","sources.json","head_rois.json",
            "outlines.jpg","head.mtl","owner_control.png","face_masks.json",
            *(f"face_mask_{view}.png" for view in VIEWS))
    out.mkdir()
    for name in keep:
        shutil.copyfile(base/name,out/name)
    shutil.copytree(base/"depth",out/"depth")
    geometry.update(crown_repair=trim,vertex_count=len(final["vertices"]),triangle_count=len(final["faces"]),
                    angular_grid_wh=stats["chart_resolution_wh"],rim_refinement=stats)
    write_json(out/"geometry_report.json",geometry)
    write_json(out/"texture_report.json",texture)
    fusion["detail_texels"] = {s:int(((provenance == i+1)|(provenance == i+4)).sum()) for i,s in enumerate(VIEWS)}
    for key in ("overlap_repair","forehead_refinement"):
        fusion.pop(key,None)
    write_json(out/"fusion_report.json",fusion)
    np.savez_compressed(out/"mesh.npz",**final)
    v, f, uv = (final[k] for k in ("vertices","faces","uv"))
    write_obj(out,v,f,uv*(1-2*inset)+inset,f,primary_normals(v,f))
    Image.fromarray(atlas).save(out/"head.png",compress_level=3)
    Image.fromarray(provenance).save(out/"detail_source.png",compress_level=3)
    write_package(out)
    audit = inspect_rim(base,out,sources)
    write_json(out/"rim_report.json",{"baseline_texture_sha256":digest(base/"head.png"),
               "after_texture_sha256":digest(out/"head.png"),"after_mesh_sha256":digest(out/"mesh.npz"),
               **stats,"views":audit})
    finalize(inputs,out,reference=base)
    print(out.name,stats,audit,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base","inputs","output"):
        parser.add_argument("--"+arg, type=Path, required=True)
    args = parser.parse_args()
    args.base, args.inputs = args.base.resolve(strict=True), args.inputs.resolve(strict=True)
    cases = load(args.inputs/"batch.json")["sets"]
    if not cases or len(set(cases)) != len(cases) or any(not k.isascii() or not k.isdecimal() for k in cases):
        parser.error("Expected distinct numeric case IDs")
    args.output = args.output.absolute()
    if args.output.exists() or args.output.is_symlink() or any(
            args.output.resolve().is_relative_to(p) for p in (args.base,args.inputs)):
        parser.error("Expected a new output outside the inputs")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(4)
    with TemporaryDirectory(prefix=".beining-rim-",dir=args.output.parent) as tmp:
        result = Path(tmp)/"result"
        result.mkdir()
        for k in cases:
            refine(args.base/k,args.inputs/k,result/k)
        index(result,{"sets":cases,"excluded":[]})
        result.rename(args.output)


if __name__ == "__main__":
    main()
