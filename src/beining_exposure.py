"""Fit one bounded, smooth exposure correction to all three actual static renders."""

import cv2
import numpy as np
from scipy.optimize import minimize

from anchor_front_head_texture import remap_field
from audit_head_fusion import filtered_render, mip_chain, screen_surface
from beining_inputs import VIEWS
from beining_overlap import facial_mask, map_image
from harmonize_head_texture import atlas_raster, normalized_blur, source_boundary, surface_samples
from texture_head_case9 import primary_normals, sample_camera, smoothstep


def fit_exposure(atlas, mesh, cameras, inputs, sources, locked, owners):
    v,f,u = mesh["vertices"],mesh["faces"],mesh["uv"]
    wh = np.array(atlas.shape[1::-1])
    grid = np.rint(wh*min(1.,640/max(wh))).astype(int)
    ids,a,b = atlas_raster(u,f,*grid)
    active = ids>=0
    xyz,n = surface_samples(ids,a,b,active,v,f,primary_normals(v,f))
    control = cv2.resize(owners,tuple(grid),interpolation=cv2.INTER_NEAREST_EXACT).astype(np.int32)-1
    seams = source_boundary(control) & active
    dist = cv2.distanceTransform((~seams).astype(np.uint8),cv2.DIST_L2,5)
    surface_edge = cv2.distanceTransform(active.astype(np.uint8),cv2.DIST_L2,5)
    levels = mip_chain(atlas)
    captures, corrections, evidence = [], [], []
    protected = np.zeros(ids.shape,np.float32)
    for i,(name,cam) in enumerate(zip(VIEWS,cameras)):
        size = cam.depth.shape[::-1]
        shot = {"intrinsics": cam.intrinsics,"world_to_camera":cam.world_to_camera}
        face,xy,_,_ = screen_surface(v,f,u,f,wh,shot,size,front_only=True)
        seen = face>=0
        out = filtered_render(levels,xy,seen,charts=seen)
        photo = cv2.resize(cam.photo,size,interpolation=cv2.INTER_AREA).astype(np.float32)
        map_uv = ((xy+.5)*grid/wh-.5).astype(np.float32)
        inside = seen & (cam.mask_distance>5) & (cv2.resize(facial_mask(inputs,name,sources[name]["sha256"]),
                                                               size,interpolation=cv2.INTER_NEAREST)>0)
        valid = cv2.erode(inside.astype(np.uint8),np.ones((7,7),np.uint8))>0
        held = (np.floor((map_uv[...,0]+.5)/12)+2*np.floor((map_uv[...,1]+.5)/12)) % 5 == 0
        train = (valid&~held).astype(np.float32)
        diff = np.clip(photo-out,-65,65)
        slow = normalized_blur(diff,train,16.)
        band = normalized_blur(np.clip(diff-slow,-32,32),train,4.)
        native,strict,relaxed = sample_camera(cam,xyz,n,False,.04,.105)
        mat = np.linalg.inv(cam.frame_to_native)
        frame = native @ mat[:2,:2].T+mat[:2,2]
        s = np.where(strict>0,strict,.35*relaxed)*remap_field(valid.astype(np.float32),frame)
        weight = np.zeros(ids.shape,np.float32)
        weight[active] = s
        evidence.append(weight)
        maps = []
        for field in (slow,band):
            image = np.zeros((*ids.shape,3),np.float32)
            image[active] = remap_field(field,frame)
            maps.append(image)
        corrections.append(maps)
        if i==0:
            protected[active] = remap_field(locked,frame)*smoothstep(s,.006,.04)
        strip = valid & (map_image(dist,map_uv)<10.)
        captures.append((out,photo,map_uv,valid,strip,held))
    del levels
    weights = np.stack(evidence,axis=2)
    valid = weights>np.maximum(.005,.035*weights.max(axis=2,keepdims=True))
    weights = np.stack([cv2.GaussianBlur(np.sqrt(w),(0,0),4) for w in evidence],axis=2)*valid
    weights /= np.maximum(weights.sum(axis=2,keepdims=True),1e-8)
    taper = (1-protected)*smoothstep(surface_edge,1.5,6.)
    taper *= smoothstep(cv2.distanceTransform(valid.any(axis=2).astype(np.uint8),cv2.DIST_L2,5),1.,6.)
    broad = np.stack([r[0] for r in corrections],axis=2)
    medium = np.stack([r[1] for r in corrections],axis=2)
    basis = []
    for scales, limit in ((broad,35.),(medium,18.)):
        field = np.clip(scales,-limit,limit)
        mn = np.min(np.where(valid[...,None],field,limit),axis=2)
        mx = np.max(np.where(valid[...,None],field,-limit),axis=2)
        consensus = (np.maximum(mn,0)+np.minimum(mx,0))*(valid.sum(2)>=2)[...,None]
        basis.append(consensus*taper[...,None])
        for i in range(3):
            basis.append(field[:,:,i]*weights[...,i,None]*taper[...,None])

    def bandpass(image, mask):
        return normalized_blur(image,mask,2.)-normalized_blur(image,mask,16.)

    training, reserved = [], []
    rng = np.random.default_rng(2160)
    for out,photo,uv,area,strip,hold in captures:
        mask = area.astype(np.float32)
        error = out.astype(np.float32)-photo
        band = bandpass(error,mask)
        mapped = [map_image(b,uv) for b in basis]
        variations = [bandpass(m,mask) for m in mapped]
        for region,err,fields in ((area,error,mapped),(strip,error,mapped),(strip,band,variations)):
            for sel,collection in ((region&~hold,training),(region&hold,reserved)):
                pixels = np.flatnonzero(sel)
                if len(pixels)<50:
                    return atlas, {"applied":False,"reason":"insufficient independent capture support"}
                sample = rng.choice(pixels,min(2600,len(pixels)),replace=False)
                y,x = np.unravel_index(sample,area.shape)
                collection.append((err[y,x].ravel().astype(float),np.column_stack([m[y,x].ravel() for m in fields]).astype(float)))
    def evaluate(params, data, jacobian=False):
        values = []
        for err,mat in data:
            r = err+mat@params
            denom = np.sqrt(r*r+.64)
            values.append((r/denom)@mat/len(r) if jacobian else denom.mean())
        return np.asarray(values)
    start = np.zeros(len(basis))
    baseline = evaluate(start,training)
    weight = np.tile([.5,1.,1.4],3)/np.maximum(baseline,1.)
    constraint = dict(type="ineq", fun=lambda x: baseline+.025-evaluate(x,training),
                      jac=lambda x: -evaluate(x,training,True))
    fit = minimize(lambda x: weight@evaluate(x,training)+.008*np.dot(x,x), start,
                   jac=lambda x: weight@evaluate(x,training,True)+.016*x,
                   method="SLSQP",bounds=[(0.,1.15)]*len(start),constraints=[constraint],
                   options={"ftol":2e-6,"maxiter":65})
    if not fit.success:
        return atlas, {"applied":False,"reason":"constrained static exposure fit rejected: "+fit.message}
    old = evaluate(start,reserved)
    report = {"applied":False,"reserved_order":"F/L/R: face RGB, handoff RGB, handoff band; smooth absolute error",
              "reserved_before":old.tolist(),"train_excluded_uv_block_fraction":.20}
    for amplitude in (1.,.75,.50,.25):
        params = fit.x*amplitude
        after = evaluate(params,reserved)
        if np.max(after-old) > .14 or np.mean((after-old)/np.maximum(old,1.)) > -.005:
            continue
        adjustment = np.clip(sum(p*b for p,b in zip(params,basis)),-36,36).astype(np.float32)
        result = atlas.copy()
        for top in range(0,len(atlas),96):
            rows = np.s_[top:top+96]
            y,x = np.indices(atlas[rows].shape[:2],dtype=np.float32)
            maps = np.dstack(((x+.5)*grid[0]/wh[0]-.5,(top+y+.5)*grid[1]/wh[1]-.5))
            result[rows] = np.rint(atlas[rows]+map_image(adjustment,maps)).clip(0,255).astype(np.uint8)
        return result, dict(report,applied=True,coefficients=params.tolist(),reserved_after=after.tolist(),
                            max_rgb_correction=float(np.abs(adjustment).max()))
    return atlas, dict(report,reason="no shared correction passed the independent block check")
