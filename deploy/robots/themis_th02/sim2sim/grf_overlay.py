"""Display-only, foot-fixed heel/toe GRF contours for THEMIS MuJoCo."""
import itertools
import numpy as np


def _hull(pts):
    pts = sorted(set(map(tuple, pts)))
    def cross(o, a, b):
        return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
    def chain(seq):
        out = []
        for p in seq:
            while len(out) >= 2 and cross(out[-2], out[-1], p) <= 0:
                out.pop()
            out.append(p)
        return out
    return chain(pts)[:-1] + chain(reversed(pts))[:-1]


def anchors(vertices, up):
    """Five paired arc positions per end. Foot +Z is forward on both shoes."""
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    vertical = int(abs(up[:2]).argmax())
    lateral = 1 - vertical
    poly = _hull(vertices[:, [lateral, 2]])
    if len(poly) < 3 or hi[2]-lo[2] < .001:
        raise ValueError('invalid sole footprint')
    centre = (lo + hi)*.5
    centre[vertical] = lo[vertical]+.003 if up[vertical] >= 0 else hi[vertical]-.003
    def row(t):
        z = lo[2] + t*(hi[2]-lo[2])
        xs = [a[0]+(b[0]-a[0])*(z-a[1])/(b[1]-a[1])
              for a,b in zip(poly, poly[1:]+poly[:1])
              if min(a[1],b[1]) <= z <= max(a[1],b[1]) and a[1]!=b[1]]
        w = max(0., min(max(xs)-centre[lateral], centre[lateral]-min(xs))) if xs else 0.
        return z,w
    def arc(toe):
        zs, ws = zip(*(row(1-t if toe else t) for t in (.18,.075,.035)))
        points = np.tile(centre,(5,1))
        points[:,2] = [zs[0], zs[1], zs[2], zs[1], zs[0]]
        outer = .92 * ws[0]
        inner = min(.55*outer, .90*ws[1])
        points[:,lateral] += [-outer,-inner,0,inner,outer]
        return points
    return centre[2], (arc(False),arc(True)), (lateral,2)


def deposit(points, pos, force, acc, axes):
    """Assign one contact vector to the closest segment's two adjacent bins."""
    xy = points[:, axes]
    p = pos[list(axes)]
    a = xy[:-1]
    d = xy[1:]-a
    t = np.clip(np.sum((p-a)*d,axis=1)/np.maximum(np.sum(d*d,axis=1),1e-12),0,1)
    i = int(np.argmin(np.sum((p-a-t[:,None]*d)**2,axis=1)))
    acc[i] += (1-t[i])*force
    acc[i+1] += t[i]*force


class FootGRF:
    def __init__(self, mj, model, data, scale):
        self.mj, self.model = mj, model
        self.minus_gravity = -np.array(model.opt.gravity)
        bw = np.linalg.norm(self.minus_gravity)*np.sum(model.body_mass)
        self.scale = scale/bw if bw > 0 else 0.
        foot_ids = {model.body(name).id for name in ('FOOT_L','FOOT_R')}
        active = [g for g in range(model.ngeom) if model.geom_contype[g] or model.geom_conaffinity[g]]
        sole_types = (mj.mjtGeom.mjGEOM_MESH, mj.mjtGeom.mjGEOM_BOX)
        self.feet = {g:int(model.geom_bodyid[g]) for g in active
                     if model.geom_bodyid[g] in foot_ids and model.geom_type[g] in sole_types}
        self.floors = {g for g in active if model.geom_bodyid[g]==0
                       and (model.geom_type[g]==mj.mjtGeom.mjGEOM_PLANE or model.geom(g).name=='ground')}
        self.geometry = {}
        for b in sorted(foot_ids):
            rb = data.xmat[b].reshape(3,3)
            verts = []
            for g,body in self.feet.items():
                if body != b:
                    continue
                if model.geom_type[g] == mj.mjtGeom.mjGEOM_MESH:
                    m = model.geom_dataid[g]
                    start, n = model.mesh_vertadr[m], model.mesh_vertnum[m]
                    xyz = model.mesh_vert[start:start+n]
                else:
                    xyz = np.array(list(itertools.product((-1.,1.),repeat=3)))*model.geom_size[g]
                rg = data.geom_xmat[g].reshape(3,3)
                verts.append((xyz@rg.T + data.geom_xpos[g] - data.xpos[b])@rb)
            if verts:
                self.geometry[b] = anchors(np.vstack(verts), self.minus_gravity@rb)
        self.wrench = np.zeros(6)
        self.colors = [np.array(c,dtype=np.float32) for c in ((.96,.25,.61,.96),(.61,.97,.20,.96))]

    def forces(self, data):
        totals = {b:np.zeros((2,5,3)) for b in self.geometry}
        for i in range(data.ncon):
            c = data.contact[i]
            if c.efc_address < 0:
                continue
            if c.geom1 in self.floors and c.geom2 in self.feet:
                b,sign = self.feet[c.geom2],1
            elif c.geom2 in self.floors and c.geom1 in self.feet:
                b,sign = self.feet[c.geom1],-1
            else:
                continue
            if b not in totals:
                continue
            self.mj.mj_contactForce(self.model,data,i,self.wrench)
            if self.wrench[0]<=0:
                continue
            vec = sign*(np.asarray(c.frame).reshape(3,3).T@self.wrench[:3])
            local = (c.pos-data.xpos[b])@data.xmat[b].reshape(3,3)
            split, points, axes = self.geometry[b]
            region = int(local[2]>=split)
            deposit(points[region],local,vec,totals[b][region],axes)
        return totals

    def draw(self, scene, data):
        for b,arr in self.forces(data).items():
            rot = data.xmat[b].reshape(3,3)
            for region,nodes in enumerate(self.geometry[b][1]):
                for pos, force in zip(nodes,arr[region]):
                    if scene.ngeom >= scene.maxgeom:
                        return
                    if np.linalg.norm(force)<.5:
                        continue
                    s = data.xpos[b]+rot@pos
                    geom = scene.geoms[scene.ngeom]
                    kind = self.mj.mjtGeom.mjGEOM_ARROW
                    self.mj.mjv_initGeom(geom,kind,np.zeros(3),np.zeros(3),np.zeros(9),self.colors[region])
                    self.mj.mjv_connector(geom,kind,.011,s,s+self.scale*force)
                    scene.ngeom += 1
