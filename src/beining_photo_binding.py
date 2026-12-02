"""Verify side photo projectors against reciprocal skin-detail correspondences on the actual mesh."""

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import least_squares

from anchor_front_head_texture import remap_field
from beining_camera_fit import landmark_sets
from beining_feature_stereo import adjusted_pose, install_projectors
from beining_inputs import VIEWS
from beining_overlap import match_pairs
from texture_head_case9 import project, rasterize


def verified_pose(xyz, target, points, landmarks, anchor_xyz, anchor_target, prior, k):
    hold = (points[:,0].astype(int)//23 + 2*(points[:,1].astype(int)//23)) % 5 == 0
    stats = {"applied": False, "training_matches": int((~hold).sum()), "held_out_matches": int(hold.sum())}
    if (~hold).sum() < 45 or hold.sum() < 12:
        return prior, dict(stats, reason="insufficient distributed held-out observations")
    span = np.ptp(points[hold], axis=0)/np.maximum(np.ptp(landmarks,axis=0),1)
    if np.min(span) < .33 or len(anchor_xyz)<5:
        return prior, dict(stats, reason="held-out observations cover too little of the face")
    center = np.median(xyz, axis=0)
    groups = []
    for ids in (slice(17,27),slice(36,48),slice(27,36),slice(48,68)):
        d = np.min(np.linalg.norm(points[:,None]-landmarks[None,ids],axis=2),axis=1)
        groups.append(d < .09*np.ptp(landmarks[:,1]))
    priority = np.where(np.any(groups,axis=0),1.6,1.)
    def errors(pose):
        return np.linalg.norm(project(xyz,k,pose)[0]-target,axis=1)
    before = errors(prior)
    baseline = np.quantile(before[hold],[.5,.9])
    anchor0 = np.linalg.norm(project(anchor_xyz,k,prior)[0]-anchor_target,axis=1)
    stats["baseline_median_p90_px"] = baseline.tolist()
    best = None
    limits = np.array([.094,.094,.094,.025,.025,.048])
    for mode in ("translation","rigid"):
        a = 3 if mode=="translation" else 0
        def pose(p):
            return adjusted_pose(np.r_[np.zeros(a),p],prior,center)
        def loss(p):
            diff = (project(xyz[~hold],k,pose(p))[0]-target[~hold])*priority[~hold,None]
            return np.r_[diff.ravel(),4*p/limits[a:]]
        fit = least_squares(loss,np.zeros(6-a),loss="soft_l1",f_scale=2.,bounds=(-limits[a:],limits[a:]),x_scale=limits[a:])
        if not fit.success:
            continue
        for amount in (1.,.72):
            proposal = pose(amount*fit.x)
            e = errors(proposal)
            measured = np.quantile(e[hold],[.5,.9])
            anchor = np.linalg.norm(project(anchor_xyz,k,proposal)[0]-anchor_target,axis=1)
            regions = [[float(np.median(z[g&hold])) for z in (before,e)] for g in groups if (g&hold).sum()>=4]
            if (measured[0] >= .82*baseline[0] or measured[1] >= .94*baseline[1] or baseline[0]-measured[0] < .65
                    or np.median(anchor) > np.median(anchor0)+.25
                    or any(y>x+max(.9,.10*x) for x,y in regions)
                    or np.linalg.norm((amount*fit.x)[:3])*int(a==0) > .105):
                continue
            cost = measured[0]+.30*measured[1]
            if best is None or cost < .90*best[0]:
                best = (cost, proposal, dict(stats, applied=True, fit=mode, held_out_median_p90_px=measured.tolist(),
                                              independent_landmark_median_px=[float(np.median(anchor0)),float(np.median(anchor))],
                                              held_out_populated_feature_regions=regions))
    if best is None:
        return prior, dict(stats, reason="rejected by held-out photo/feature or independent landmark checks")
    return best[1], best[2]


def bind_photos(mesh, cameras, sources, photos, depth, destination, alignment):
    vertices, faces = mesh["vertices"], mesh["faces"]
    zbuf, rgb, face, lm = {}, {}, {}, {}
    for view in VIEWS:
        c = cameras[view]
        k,e = np.array(c["intrinsics"]),np.array(c["world_to_camera"])
        q,z = project(vertices,k,e)
        zbuf[view] = rasterize(q.astype(np.float32),faces,*c["frame_size_wh"],z.astype(np.float32))[3]
        mat = np.array(c["frame_from_native"])
        lm[view] = np.asarray(sources[view]["landmarks68_native"]) @ mat[:2,:2].T+mat[:2,2]
        hull = cv2.convexHull(np.rint(lm[view]*16).astype(np.int32))
        face[view] = cv2.fillConvexPoly(np.zeros(zbuf[view].shape,np.uint8),hull,1,shift=4)
        with Image.open(photos/f"{view}_img_cross.jpg") as im:
            rgb[view] = cv2.resize(np.asarray(im.convert("RGB")),tuple(c["frame_size_wh"]),interpolation=cv2.INTER_AREA).astype(np.float32)
    kf,ef = np.array(cameras["F"]["intrinsics"]),np.array(cameras["F"]["world_to_camera"])
    z = zbuf["F"]
    y,x = np.indices(z.shape,dtype=np.float32)
    rays = np.dstack((x,y,np.ones_like(x))) @ np.linalg.inv(kf).T
    xyz = (rays*np.where(np.isfinite(z),z,1)[...,None]).astype(np.float32)
    audits, poses = {}, {}
    for v in ("L","R"):
        k = np.array(cameras[v]["intrinsics"])
        prior = np.array(cameras[v]["world_to_camera"])@np.linalg.inv(ef)
        xy,sz = project(xyz.reshape(-1,3),k,prior)
        xy = xy.reshape(*z.shape,2).astype(np.float32)
        sx,sy = np.rint(xy).astype(int).transpose(2,0,1)
        side_z = zbuf[v]
        h,w = side_z.shape
        ok = (sx>0)&(sx<w-1)&(sy>0)&(sy<h-1)
        sx,sy = sx.clip(0,w-1),sy.clip(0,h-1)
        d = side_z[sy,sx]
        sz = sz.reshape(z.shape)
        ok &= np.isfinite(z)&(face["F"]>0)&(face[v][sy,sx]>0)&np.isfinite(d)&(abs(sz-d)<.004*sz)
        side = cv2.remap(rgb[v],xy,None,cv2.INTER_LINEAR)
        p,q = match_pairs(rgb["F"],side,ok)
        if len(p)<45:
            audits[v] = {"applied":False,"reciprocal_matches":len(p),"reason":"insufficient reciprocal matches"}
            continue
        held = np.array(landmark_sets(v)[1])
        a = lm["F"][held]
        ax,ay = np.rint(a).astype(int).T
        valid = (ax>=0)&(ax<z.shape[1])&(ay>=0)&(ay<z.shape[0])
        valid &= np.isfinite(z[ay.clip(0,z.shape[0]-1),ax.clip(0,z.shape[1]-1)])
        if valid.sum()<5:
            audits[v] = {"applied":False,"reason":"insufficient independent landmarks on the measured mesh"}
            continue
        proposal, audits[v] = verified_pose(remap_field(xyz,p),remap_field(xy,q),p,lm["F"],
                                             remap_field(xyz,a[valid]),lm[v][held[valid]],prior,k)
        if audits[v]["applied"]:
            poses[v] = proposal@ef
    alignment["photographic_projector_check"] = audits
    if not poses:
        return depth
    return install_projectors(cameras,depth,destination,alignment,poses,"reciprocal surface-photo binding")
