"""Estimate a pinchable cross-section from an RGB target box and the surrounding surface."""
from collections import deque
import json

import numpy as np

import camera
import round_geometry


def _supported_round_body(robot, box, center):
    frames = robot.images()
    image = frames["cam_high"]
    rect = np.array(box, dtype=float)
    pad = np.maximum(4., np.ceil((rect[2:]-rect[:2])*.25))
    for _ in range(3):
        material = _target_pixels(image, rect, center)
        if material is None:
            return None
        gaps = np.r_[material.min(axis=0)-rect[:2], rect[2:]-material.max(axis=0)]
        if min(gaps)>1:
            break
        rect += np.r_[-pad,pad]
    else:
        return None
    # A sphere viewed off-axis projects to an ellipse; elongated components
    # cannot fit inside the tangent cone of a sphere at the observed location.
    eigen = np.linalg.eigvalsh(np.cov(material.T))
    if eigen[0] <= 0 or eigen[-1]/eigen[0] > 2.25:
        return None
    stride = max(4, int(np.ceil(np.sqrt(len(material)/160))))
    xyz = []
    for pixel in material[(material[:,0]%stride==0) & (material[:,1]%stride==0)]:
        estimates=[]
        for arm in ("left","right"):
            view = f"cam_{arm}_wrist"
            if view in frames:
                p = camera.match_surface(image,frames[view],robot.pose(arm),pixel)
                if p is not None:
                    estimates.append(p)
        if estimates and np.ptp(np.asarray(estimates)[:,2]) < .009:
            xyz.append(np.mean(estimates,axis=0))
    if len(xyz)<8:
        return None
    xyz=np.asarray(xyz)
    solution=round_geometry.fit(material,xyz,camera)
    if solution is None:
        return None
    x,y,r=map(float,solution)
    if 2*r>.075:
        return None
    c=np.array([x,y,camera.TABLE_Z+r])
    err=np.abs(np.linalg.norm(xyz-c,axis=1)-r)
    if np.median(err)>.007 or np.quantile(err,.9)>.016:
        return None
    # Compare the predicted silhouette across the whole image so a cropped
    # mask cannot hide a fit that extends beyond the observed material.
    v,u=np.mgrid[:image.shape[0],:image.shape[1]]
    rays=(u[:,:,None]-camera.CX)/camera.FX*camera.RIGHT-(v[:,:,None]-camera.CY)/camera.FY*camera.UP-camera.BACK
    offset=c-camera.POSITION
    distance=np.linalg.norm(offset)
    projected=rays@offset/np.linalg.norm(rays,axis=2) >= np.sqrt(distance**2-r**2)
    overlap=np.count_nonzero(projected[material[:,1],material[:,0]])
    union=np.count_nonzero(projected)+len(material)-overlap
    if overlap/union < .8:
        return None
    return dict(round_center=c.tolist(),pixel=list(camera.project(c)),width_m=2*r,
                silhouette_overlap=round(overlap/union,3),stereo_samples=len(xyz),
                quaternion=[.5,-.5,.5,.5])


def _target_pixels(rgb, box, seed):
    height, width = rgb.shape[:2]
    x0,y0,x1,y1 = (int(round(v)) for v in box)
    if not (1 <= x0 < x1 < width-1 and 1 <= y0 < y1 < height-1):
        return None
    if min(x1-x0, y1-y0) < 5 or (x1-x0)*(y1-y0) > width*height/3:
        return None
    pad = max(4, min(x1-x0, y1-y0)//4)
    left, top = max(0, x0-pad), max(0, y0-pad)
    outer = rgb[top:min(height,y1+pad+1),left:min(width,x1+pad+1),:3].astype(float)
    ring = np.ones(outer.shape[:2], dtype=bool)
    ring[y0-top:y1-top+1,x0-left:x1-left+1] = False
    background = outer[ring]
    pixels = rgb[y0:y1+1,x0:x1+1,:3].astype(float)
    # A tabletop shadow can have a large intensity difference with the same chromaticity.
    chroma = background / np.maximum(3.,background.mean(axis=1,keepdims=True))
    color = np.median(chroma,axis=0)
    scale = np.maximum(.035,1.4826*np.median(np.abs(chroma-color),axis=0))
    normalized = pixels / np.maximum(3.,pixels.mean(axis=2,keepdims=True))
    bright = np.quantile(background.mean(axis=1),.95) + 20
    mask = (np.linalg.norm((normalized-color)/scale,axis=2)>3.5) | (pixels.mean(axis=2)>bright)
    y,x = np.nonzero(mask)
    if not len(x):
        return None
    dist = (x+x0-seed[0])**2 + (y+y0-seed[1])**2
    j = int(np.argmin(dist))
    if dist[j] > (min(x1-x0,y1-y0)/3)**2:
        return None
    pending = deque([(int(y[j]),int(x[j]))])
    mask[y[j],x[j]] = False
    component = []
    while pending:
        row,col = pending.popleft()
        component.append((col+x0,row+y0))
        for rr,cc in ((row-1,col),(row+1,col),(row,col-1),(row,col+1)):
            if 0 <= rr < mask.shape[0] and 0 <= cc < mask.shape[1] and mask[rr,cc]:
                mask[rr,cc] = False
                pending.append((rr,cc))
    return np.array(component) if len(component) >= max(15,mask.size*.12) else None


def propose(rgb, box, seed):
    """Find a material cross-section with clearance over the length of a finger pad."""
    pixels = _target_pixels(rgb,box,seed)
    if pixels is None:
        return None
    height = camera.TABLE_Z + .02
    u,v = pixels.T
    rays = ((u-camera.CX)[:,None]/camera.FX*camera.RIGHT
            - (v-camera.CY)[:,None]/camera.FY*camera.UP-camera.BACK)
    xy = (camera.POSITION + ((height-camera.POSITION[2])/rays[:,2])[:,None]*rays)[:,:2]
    center = np.median(xy,axis=0)
    eigen,axes = np.linalg.eigh(np.cov(xy.T))
    if eigen[0]<=0 or eigen[1]/eigen[0]<1.4:
        return None
    short,long = axes.T
    along,across = ((xy-center)@long,(xy-center)@short)
    options=[]
    for at in np.arange(along.min()+.010,along.max()-.010,.004):
        sections=[]
        for station in (at-.007,at,at+.007):
            cross=np.sort(across[np.abs(along-station)<=.003])
            if len(cross)<3 or np.max(np.diff(cross))>.009:
                break
            sections.append((cross[0],cross[-1]))
        if len(sections)!=3:
            continue
        sections=np.array(sections)
        widths=np.diff(sections,axis=1)[:,0]
        span=float(sections[:,1].max()-sections[:,0].min())
        if min(widths)<.005 or span>.075 or np.ptp(widths)>.016:
            continue
        offset=at*long+sections[1].mean()*short
        contact=center+offset
        px=camera.project([*contact,height])
        if np.min(np.linalg.norm(pixels-px,axis=1))>1.7:
            continue
        # Favor narrow sustained sections over a wide face or a tapered tip.
        score=span+.30*np.linalg.norm(offset)+np.ptp(widths)+max(0.,.012-min(widths))
        options.append((score,span,px))
    if not options:
        return None
    _,span,pixel=min(options,key=lambda a:a[0])
    yaw=(np.arctan2(short[1],short[0])+np.pi/2)%np.pi-np.pi/2
    if yaw>np.pi/4:
        yaw-=np.pi
    c,s=np.cos(yaw/2),np.sin(yaw/2)
    return dict(pixel=list(pixel),width_m=span,
                quaternion=[float(v) for v in ((c-s)/2,-(c+s)/2,(c-s)/2,(c+s)/2)])


def _from_view(robot,name,center,arm=None,high_threshold=None):
    reply=robot.vlm(f'Locate only the {name}. Return its tight box: {{"bbox_2d":[xmin,ymin,xmax,ymax]}} in 0..1000.',
                    robot.png("cam_high"))
    try:
        data,_=json.JSONDecoder().raw_decode(reply[reply.index("{"):])
        rect=np.asarray(data["bbox_2d"],dtype=float)
    except (KeyError,TypeError,ValueError):
        return None
    if rect.shape!=(4,) or not np.all(np.isfinite(rect)&(rect>=0)&(rect<=1000)):
        return None
    box=np.r_[camera.from_normalized(*rect[:2]),camera.from_normalized(*rect[2:])]
    if np.any(center<box[:2]) or np.any(center>box[2:]):
        return None
    rounded = _supported_round_body(robot,box,center)
    if rounded is not None:
        return rounded
    if arm in ("left","right") and high_threshold is not None and robot.remaining_steps>=65:
        raised = _raised_site(robot,box,center,arm,high_threshold)
        if raised is not None:
            return raised
    return _stable_site(robot.images()["cam_high"],box,center)


def _upper_ridge(head,wrist,pose,box,center,minimum_height):
    """Find neighboring stereo-supported material above the normal open fingertips."""
    pixels = _target_pixels(head,box,center)
    if pixels is None:
        return None
    spacing = max(6,int(np.ceil(np.sqrt(len(pixels)/120))))
    grid = pixels[(pixels[:,0]%spacing==0)&(pixels[:,1]%spacing==0)]
    elevated=[]
    for pixel in grid:
        point=camera.match_surface(head,wrist,pose,pixel)
        if point is not None and point[2]-camera.TABLE_Z>=minimum_height:
            elevated.append((point,pixel))
    for point,pixel in sorted(elevated,key=lambda item:-item[0][2]):
        near=[(p,uv) for p,uv in elevated if abs(p[2]-point[2])<=.009 and np.linalg.norm(p[:2]-point[:2])<=.045]
        if len(near)<2:
            continue
        xyz,uv=map(np.array,zip(*near))
        values,axes=np.linalg.eigh(np.cov(xyz[:,:2].T))
        if values[-1]<.004**2 or values[0]>.25*values[-1]:
            continue
        # Close across the narrow upper ridge. Its lateral spread describes the observed
        # texture samples; the finger insertion depth is checked separately.
        normal=axes[:,0]
        yaw=(np.arctan2(normal[1],normal[0])+np.pi/2)%np.pi-np.pi/2
        if yaw>np.pi/4:
            yaw-=np.pi
        c,s=np.cos(yaw/2),np.sin(yaw/2)
        return dict(pixels=uv.tolist(),height=float(np.median(xyz[:,2])),
                    quaternion=[float(v) for v in ((c-s)/2,-(c+s)/2,(c-s)/2,(c+s)/2)])
    return None


def _raised_site(robot,box,center,arm,threshold):
    view=f"cam_{arm}_wrist"
    frames=robot.images()
    if view not in frames:
        return None
    before=robot.pose(arm)
    ridge=_upper_ridge(frames["cam_high"],frames[view],before,box,center,threshold)
    if ridge is None:
        return None
    # Get an independent baseline while withdrawing upward, before approaching the target.
    up=before[0].copy()
    up[2]+=.045
    robot.move_eef(arm,up,before[1],gripper_closed=False,max_steps=12,tolerance_m=.009)
    after=robot.pose(arm)
    if np.linalg.norm(after[0]-before[0])<.020:
        return None
    frames=robot.images()
    for uv in ridge["pixels"]:
        point=camera.match_surface(frames["cam_high"],frames[view],after,uv)
        if point is not None and abs(point[2]-ridge["height"])<=.012:
            return dict(pixel=uv,surface_z=float((point[2]+ridge["height"])/2),
                        quaternion=ridge["quaternion"],independent_depth_confirmed=True)
    return None


def _stable_site(rgb,box,center):
    """Keep a site only when grounding uncertainty fits inside its measured material width."""
    original = propose(rgb,box,center)
    if original is None:
        return None
    origin = camera.backproject(*original["pixel"],camera.TABLE_Z+.02)
    margin = original["width_m"] / 3
    for change in ((-3,-3,3,3),(3,3,-3,-3),(-3,0,-3,0),(3,0,3,0)):
        other = propose(rgb,np.asarray(box)+change,center)
        if other is None:
            return None
        point = camera.backproject(*other["pixel"],camera.TABLE_Z+.02)
        # For symmetric jaws, a half turn about vertical is the same physical closing line.
        dot = abs(np.dot(other["quaternion"],original["quaternion"]))
        angle = 2*np.arccos(np.clip(dot,0,1))
        angle = min(angle,abs(np.pi-angle))
        if (np.linalg.norm(point-origin) + .01*np.sin(angle) > margin
                or abs(original["width_m"]-other["width_m"]) > margin):
            return None
    return original


