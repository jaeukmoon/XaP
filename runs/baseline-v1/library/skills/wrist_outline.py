"""Recover the center of a previously measured round target from a near wrist image."""
import numpy as np


def estimate(rgb, pose, initial, radius, camera):
    eye,basis=camera.wrist_calibration(pose)
    prior=(np.array(initial)-eye)@basis
    focal=camera.WIDTH*13./20.955
    if prior[2]>=-radius or not .004<radius<.055:
        return None
    center=prior.copy()
    for _ in range(3):
        dist=np.linalg.norm(center)
        axis=center/dist
        u=np.cross(axis,[0.,1.,0.])
        u/=np.linalg.norm(u)
        v=np.cross(axis,u)
        theta=np.arange(60)*2*np.pi/60
        radial=np.cos(theta)[:,None]*u+np.sin(theta)[:,None]*v
        opening=np.arcsin(radius/dist)
        angles=opening*np.linspace(.66,1.34,53)
        dirs=np.cos(angles)[None,:,None]*axis+np.sin(angles)[None,:,None]*radial[:,None,:]
        px=np.rint(camera.CX-focal*dirs[:,:,0]/dirs[:,:,2]).astype(int)
        py=np.rint(camera.CY+focal*dirs[:,:,1]/dirs[:,:,2]).astype(int)
        inside=(px>=1)&(px<rgb.shape[1]-1)&(py>=1)&(py<rgb.shape[0]-1)
        samples=rgb[np.clip(py,0,rgb.shape[0]-1),np.clip(px,0,rgb.shape[1]-1),:3].astype(float)
        strength=np.linalg.norm(samples[:,4:]-samples[:,:-4],axis=2)
        strength[~(inside[:,4:]&inside[:,:-4])]=0
        k=strength.argmax(axis=1)
        rows=np.arange(len(k))
        good=strength[rows,k]>36
        # A flat color transition yields several equal maxima. Center this edge
        # response instead of systematically taking its near side.
        offsets=np.arange(strength.shape[1])[None,:]
        weights=np.where(np.abs(offsets-k[:,None])<=4,strength,0.)
        mid=(weights*offsets).sum(axis=1)/np.maximum(weights.sum(axis=1),1.)
        edge_angles=np.interp(mid+2,np.arange(len(angles)),angles)
        rays=(np.cos(edge_angles)[:,None]*axis+np.sin(edge_angles)[:,None]*radial)[good]
        if len(rays)<30:
            return None
        for _ in range(6):
            vectors=center-(rays@center)[:,None]*rays
            lengths=np.linalg.norm(vectors,axis=1)
            residual=lengths-radius
            j=vectors/np.maximum(lengths[:,None],1e-8)
            w=np.sqrt(1/np.maximum(1.,np.abs(residual)/.0009))
            delta=np.linalg.lstsq(j*w[:,None],-residual*w,rcond=None)[0]
            center+=delta
            if np.linalg.norm(delta)<.00004:
                break
        if np.linalg.norm(center-prior)>radius*.7:
            return None
    consistent=np.abs(residual)<.0017
    sectors=(rows[good][consistent]//10)
    if consistent.sum()<32 or len(set(sectors))<5 or np.mean(consistent)<.70:
        return None
    return {"center":(eye+basis@center).tolist(),"outline_rays":int(consistent.sum()),
            "median_residual_m":float(np.median(np.abs(residual)))}


def pad_target(first, second, first_pose, current_pose, rotation, finger_length, table_z):
    if first is None or second is None or np.linalg.norm(first_pose-current_pose)<.015:
        return None
    a,b=np.array(first["center"]),np.array(second["center"])
    if np.linalg.norm(a-b)>.006:
        return None
    center=(a+b)/2
    # Align the middle of the distal contact pad along its measured approach axis.
    target=center-rotation[:,0]*(finger_length-.007)
    tip=target+rotation[:,0]*finger_length
    # The public finger meshes extend up to 5 mm below their nominal tilted tip.
    if tip[2]<table_z+.007 or np.linalg.norm(target-current_pose)>.026:
        return None
    return target
