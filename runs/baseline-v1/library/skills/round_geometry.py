"""Fit a table-supported sphere using silhouette tangencies and visible 3-D material."""
import numpy as np

def fit(pixels, xyz, camera):
    # Each extremal silhouette ray is tangent to a sphere regardless of its color.
    directions = np.linspace(0,2*np.pi,24,endpoint=False)
    axes = np.array([np.cos(directions),np.sin(directions)])
    outline = np.unique(pixels[np.argmax(pixels@axes,axis=0)],axis=0)
    if len(outline)<6 or len(xyz)<8:
        return None
    rays = ((outline[:,0,None]-camera.CX)/camera.FX*camera.RIGHT
            -(outline[:,1,None]-camera.CY)/camera.FY*camera.UP-camera.BACK)
    rays /= np.linalg.norm(rays,axis=1)[:,None]
    def residual(p):
        c = np.array([p[0],p[1],camera.TABLE_Z+p[2]])
        v = c-camera.POSITION
        outline_errors = np.linalg.norm(v-(rays@v)[:,None]*rays,axis=1)-p[2]
        stereo_errors = np.linalg.norm(xyz-c,axis=1)-p[2]
        return np.r_[outline_errors,stereo_errors]
    p = np.r_[np.median(xyz[:,:2],axis=0),np.median(xyz[:,2])-camera.TABLE_Z]
    for _ in range(20):
        e=residual(p)
        j=np.column_stack([(residual(p+v)-e)/.0001 for v in .0001*np.eye(3)])
        w=1/np.maximum(1.,np.abs(e)/.003)
        # Equal total weight for the two sensors' constraints.
        w[:len(outline)] *= len(xyz)/len(outline)
        j=j*np.sqrt(w)[:,None]
        update=np.linalg.lstsq(j,-e*np.sqrt(w),rcond=None)[0]
        p += np.clip(update,-.025,.025)
        if np.linalg.norm(update)<.00005:
            break
    if not (.004<p[2]<.10):
        return None
    return p
