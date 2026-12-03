"""Robot-only X5 kinematics from the public X5A URDF. Distances in m, angles in rad."""
import numpy as np

# X5A.urdf sha256 7aaa308a1a5b6a213d914db86ba09ddd6252f25cb498ac9a148bfa6c7166a423.
OFFSETS = np.array([[0,0,.0605],[.02,0,.04],[-.264,0,0],[.245,0,-.056],
                    [.06775,.0005,-.0865],[.02895,0,.0865]])
AXES = np.array([[0,0,1],[0,1,0],[0,1,0],[0,1,0],[0,0,1],[1,0,0]])
LIMIT = np.array([10,10,10,10,10,3.14])
FINGER_LENGTH = .1576


def rotation(axis, angle):
    x,y,z=axis
    k=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    return np.eye(3)+np.sin(angle)*k+(1-np.cos(angle))*(k@k)


FIXED = tuple(rotation([1,0,0],a) for a in (0,0,3.1416,0,0,-3.1416))


def orientation(q):
    w,x,y,z=np.asarray(q)/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
                     [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
                     [2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])


def quaternion(r):
    # The unit eigenvector for the symmetric quaternion form stays well
    # conditioned even for rotations close to a half turn.
    k=np.array([[1+np.trace(r),r[2,1]-r[1,2],r[0,2]-r[2,0],r[1,0]-r[0,1]],
                [0,1+2*r[0,0]-np.trace(r),r[0,1]+r[1,0],r[0,2]+r[2,0]],
                [0,0,1+2*r[1,1]-np.trace(r),r[1,2]+r[2,1]],
                [0,0,0,1+2*r[2,2]-np.trace(r)]])
    k=k+k.T-np.diag(np.diag(k))
    _,v=np.linalg.eigh(k)
    q=v[:,-1]
    return q if q[0]>=0 else -q


def forward(q, root):
    p,r=(np.array(x,copy=True) for x in root)
    origins,axes=[],[]
    for offset,fixed,axis,joint in zip(OFFSETS,FIXED,AXES,q,strict=True):
        p=p+r@offset
        r=r@fixed
        origins.append(p)
        axes.append(r@axis)
        r=r@rotation(axis,joint)
    jac=np.vstack((np.cross(axes,p-np.array(origins)).T,np.array(axes).T))
    return p,r,jac


def measured_root(q, pose):
    pos,r,_=forward(q,(np.zeros(3),np.eye(3)))
    base=orientation(pose[1])@r.T
    return pose[0]-base@pos,base


def errors(p,r,target,orientation_target):
    delta=quaternion(orientation_target@r.T)
    size=np.linalg.norm(delta[1:])
    angular=delta[1:]*(2*np.arctan2(size,delta[0])/max(size,1e-12))
    return target-p,angular


def clip_norm(v,limit):
    return v*min(1.,limit/max(np.linalg.norm(v),1e-12))


def solve(q,root,target,target_r,steps=65):
    """Predict a local IK solution using only the six robot joints."""
    q=np.array(q,copy=True,dtype=float)
    for _ in range(steps):
        p,r,j=forward(q,root)
        pos,ang=errors(p,r,target,target_r)
        if np.linalg.norm(pos)<.004 and np.linalg.norm(ang)<.04:
            break
        e=np.r_[clip_norm(pos,.025),clip_norm(ang,.12)]
        dq=j.T@np.linalg.solve(j@j.T+.0004*np.eye(6),e)
        q=np.clip(q+np.clip(dq,-.1,.1),-LIMIT,LIMIT)
    p,r,_=forward(q,root)
    pos,ang=errors(p,r,target,target_r)
    return q,float(np.linalg.norm(pos)),float(np.linalg.norm(ang))

def select_pose(joints, current_pose, xy, approach_z, close_z, lift_z, desired, raised=False):
    """Keep a feasible top-down grasp; otherwise compare reachable poses about the jaw axis."""
    root = measured_root(joints, current_pose)
    down = orientation(desired)
    nominal = np.array([0., 0., -1.])
    levels = ((approach_z,.025), (close_z,.010), (lift_z,.015))
    best = None
    tilts = (0,15,-15,25,-25)
    if raised:
        tilts += (40,-40,55,-55,70,-70)
    for tilt in tilts:
        for half_turn in ((0,180) if tilt else (0,)):
            r = down @ rotation([1,0,0],np.deg2rad(half_turn)) @ rotation([0,1,0],np.deg2rad(tilt))
            shift = FINGER_LENGTH*(nominal-r[:,0])
            q = joints
            ratios = []
            for z, tolerance in levels:
                wrist = np.array([xy[0],xy[1],z]) + shift
                q, positional, angular = solve(q,root,wrist,r)
                ratios.append(max(positional/tolerance,angular/.10))
            worst = max(ratios)
            candidate = (worst,r,shift,tilt)
            if best is None or worst < best[0]:
                best = candidate
            if worst <= 1:
                return quaternion(r).tolist(), shift, {"tilt_deg":tilt, "predicted_error_ratio":round(worst,2)}
    worst,r,shift,tilt = best
    return quaternion(r).tolist(), shift, {"tilt_deg":tilt, "predicted_error_ratio":round(worst,2)}


def choose_grasp_pose(joints,current_pose,xy,approach_z,close_z,lift_z,desired,raised):
    targets = (joints,current_pose,xy,approach_z,close_z,lift_z)
    best = select_pose(*targets,desired,raised=raised)
    if not raised or best[2]["predicted_error_ratio"] <= 1:
        return best
    # The two visible samples give a ridge tangent, not an exact contact normal.
    # Keep both jaws across the ridge while testing modest angular offsets for reach.
    for degrees in (15,-15,30,-30):
        down = rotation([0,0,1],np.deg2rad(degrees)) @ orientation(desired)
        trial = select_pose(*targets,quaternion(down),raised=True)
        trial[2]["jaw_yaw_offset_deg"] = degrees
        if trial[2]["predicted_error_ratio"] < best[2]["predicted_error_ratio"]:
            best = trial
        if best[2]["predicted_error_ratio"] <= .5:
            break
    return best
