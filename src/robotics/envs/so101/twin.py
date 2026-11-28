import math
from pathlib import Path

import mujoco
import numpy as np
import rerun as rr

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

TIP_SITE = "gripperframe"
_RANGE_TOL_RAD = 1e-9
# The real arm's calibrated ranges exceed the model's joint limits by up to ~10 deg. Clamping at the
# model limits silently breaks forward kinematics used for measurement (hand-eye, touches, scans),
# so poses are only clamped well beyond the limits (garbage guard), not at them.
_OVERRANGE_RAD = math.radians(20)
_VERTICAL_AXIS_TOL = 1e-6
_SUPPORT_DIRECTIONS = 512
_TABLE_HALF_SIZE = (0.4, 0.4, 0.005)
_TABLE_RGBA = np.array([0.55, 0.45, 0.35, 1.0])


def _sphere_directions(n):
    i = np.arange(n) + 0.5
    polar = np.arccos(1 - 2 * i / n)
    azimuth = np.pi * (1 + 5**0.5) * i
    return np.stack(
        [np.cos(azimuth) * np.sin(polar), np.sin(azimuth) * np.sin(polar), np.cos(polar)], axis=1
    )


_DIRS = _sphere_directions(_SUPPORT_DIRECTIONS)


def _matmul(a, b):
    # macOS Accelerate BLAS sets spurious floating point flags on valid input; results are exact.
    with np.errstate(all="ignore"):
        return a @ b


def _support_points(points):
    # Extreme points along many directions approximate the convex hull; min z of a rigidly moved
    # point set is always attained on its hull, so this keeps the clearance exact to ~0.1 mm.
    return np.unique(points[np.argmax(_matmul(points, _DIRS.T), axis=0)], axis=0)


def _quat_to_mat(quat_wxyz):
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, np.asarray(quat_wxyz, dtype=float))
    return mat.reshape(3, 3)


def _wxyz_to_xyzw(quat):
    return [quat[1], quat[2], quat[3], quat[0]]


def tip_position(twin, joints_deg, offset=None):
    # offset: real closed-jaw tip minus the model site, in the gripper body frame (calibrated).
    twin.set_joints_deg(joints_deg)
    xyz = twin.data.site(TIP_SITE).xpos.copy()
    if offset is not None:
        xyz += twin.data.body("gripper").xmat.reshape(3, 3) @ np.asarray(offset, float)
    return [round(float(v), 4) for v in xyz]


class So101Twin:
    def __init__(self, model_path, joint_map=None, table_z=0.0, table_margin_m=0.02):
        self.model = mujoco.MjModel.from_xml_path(str(Path(model_path)))
        self.data = mujoco.MjData(self.model)
        self._scratch = mujoco.MjData(self.model)
        self.table_z = float(table_z)
        self.table_margin_m = float(table_margin_m)
        self._joints = self._build_joint_table(joint_map or {})
        mujoco.mj_kinematics(self.model, self.data)
        self._mesh_cache = {}
        self._clearance_bodies, self._clearance_points = self._build_clearance_points()

    def _build_joint_table(self, joint_map):
        unknown = set(joint_map) - set(JOINTS)
        if unknown:
            raise ValueError(f"unknown joints in joint_map: {sorted(unknown)}")
        table = {}
        for name in JOINTS:
            entry = joint_map.get(name) or {}
            model_name = entry.get("joint", name)
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, model_name)
            if jid < 0:
                raise ValueError(f"model has no joint {model_name!r} for real joint {name!r}")
            if self.model.jnt_limited[jid]:
                lo, hi = self.model.jnt_range[jid]
            else:
                lo, hi = -math.inf, math.inf
            scale = float(entry.get("scale", 1))
            if scale <= 0:
                raise ValueError(f"joint_map scale for {name!r} must be > 0, got {scale}")
            table[name] = {
                "qpos": int(self.model.jnt_qposadr[jid]),
                "sign": float(entry.get("sign", 1)),
                "scale": scale,
                "offset": math.radians(float(entry.get("offset_deg", 0.0))),
                "lo": float(lo),
                "hi": float(hi),
            }
        return table

    def to_model_rad(self, joints_deg):
        return {
            name: j["sign"] * j["scale"] * math.radians(joints_deg[name]) + j["offset"]
            for name, j in self._joints.items()
            if name in joints_deg
        }

    def to_real_deg(self, model_rad):
        return {
            name: math.degrees((model_rad[name] - j["offset"]) / (j["sign"] * j["scale"]))
            for name, j in self._joints.items()
            if name in model_rad
        }

    def model_ranges_deg(self):
        lims = {name: (j["lo"], j["hi"]) for name, j in self._joints.items()}
        lo = self.to_real_deg({name: lim[0] for name, lim in lims.items()})
        hi = self.to_real_deg({name: lim[1] for name, lim in lims.items()})
        return {name: (min(lo[name], hi[name]), max(lo[name], hi[name])) for name in lims}

    def in_model_range(self, joints_deg):
        for name, rad in self.to_model_rad(joints_deg).items():
            j = self._joints[name]
            if not j["lo"] - _RANGE_TOL_RAD <= rad <= j["hi"] + _RANGE_TOL_RAD:
                return False
        return True

    def _apply(self, data, joints_deg):
        for name, rad in self.to_model_rad(joints_deg).items():
            j = self._joints[name]
            data.qpos[j["qpos"]] = min(max(rad, j["lo"] - _OVERRANGE_RAD), j["hi"] + _OVERRANGE_RAD)

    def set_joints_deg(self, joints_deg):
        self._apply(self.data, joints_deg)
        mujoco.mj_forward(self.model, self.data)

    def joints_deg(self):
        return self.to_real_deg(
            {n: float(self.data.qpos[j["qpos"]]) for n, j in self._joints.items()}
        )

    def _height_invariant_bodies(self):
        # A body whose ancestor joints are all hinges about the world vertical axis (the base, and
        # the shoulder pan link) only spins in place: its lowest point never changes, so it cannot
        # be driven into the table and is left out of the clearance check.
        m = self.model
        ref = mujoco.MjData(m)
        mujoco.mj_kinematics(m, ref)
        invariant = set()
        for body in range(1, m.nbody):
            ok = True
            b = body
            while b > 0 and ok:
                for jid in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]):
                    vertical = abs(abs(ref.xaxis[jid][2]) - 1.0) < _VERTICAL_AXIS_TOL
                    if m.jnt_type[jid] != mujoco.mjtJoint.mjJNT_HINGE or not vertical:
                        ok = False
                b = m.body_parentid[b]
            if ok:
                invariant.add(body)
        return invariant

    def _geom_local_points(self, gid):
        m = self.model
        gtype = m.geom_type[gid]
        size = m.geom_size[gid]
        if gtype == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[gid]
            start, count = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            return _support_points(m.mesh_vert[start : start + count].astype(float))
        if gtype == mujoco.mjtGeom.mjGEOM_BOX:
            corners = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3)
            return corners * size
        if gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
            return _DIRS * size[0]
        if gtype == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            return _DIRS * size
        if gtype == mujoco.mjtGeom.mjGEOM_CAPSULE:
            caps = _DIRS * size[0]
            return np.concatenate([caps + [0, 0, size[1]], caps - [0, 0, size[1]]])
        if gtype == mujoco.mjtGeom.mjGEOM_CYLINDER:
            ring = _DIRS[np.abs(_DIRS[:, 2]) < 0.2] * [1, 1, 0]
            ring = ring / np.linalg.norm(ring, axis=1, keepdims=True) * size[0]
            return np.concatenate([ring + [0, 0, size[1]], ring - [0, 0, size[1]]])
        return None

    def _build_clearance_points(self):
        m = self.model
        invariant = self._height_invariant_bodies()
        bodies, points = [], []
        for gid in range(m.ngeom):
            body = m.geom_bodyid[gid]
            if body == 0 or body in invariant:
                continue
            local = self._geom_local_points(gid)
            if local is None:
                continue
            in_body = _matmul(local, _quat_to_mat(m.geom_quat[gid]).T) + m.geom_pos[gid]
            bodies.append(np.full(len(in_body), body))
            points.append(in_body)
        if not points:
            raise ValueError("model has no moving geometry for the table check")
        return np.concatenate(bodies), np.concatenate(points)

    def table_clearance_m(self, joints_deg):
        d = self._scratch
        d.qpos[:] = self.data.qpos
        self._apply(d, joints_deg)
        mujoco.mj_kinematics(self.model, d)
        z_rows = d.xmat[self._clearance_bodies, 6:9]
        z = d.xpos[self._clearance_bodies, 2] + np.einsum(
            "ij,ij->i", z_rows, self._clearance_points
        )
        return float(z.min()) - self.table_z

    def is_pose_safe(self, joints_deg):
        if not self.in_model_range(joints_deg):
            return False
        return self.table_clearance_m(joints_deg) >= self.table_margin_m

    def safety_margins(self, joints_deg):
        # Per-constraint margins, negative = violated: "table" in metres above table_z + margin,
        # one entry per joint in degrees inside its model range.
        margins = {"table": self.table_clearance_m(joints_deg) - self.table_margin_m}
        for name, rad in self.to_model_rad(joints_deg).items():
            j = self._joints[name]
            inside = min(rad - j["lo"], j["hi"] - rad) + _RANGE_TOL_RAD
            margins[name] = math.degrees(inside)
        return margins

    def _name(self, obj, idx, prefix):
        return mujoco.mj_id2name(self.model, obj, idx) or f"{prefix}_{idx}"

    def _visual_geoms(self):
        m = self.model
        is_visual = (m.geom_contype == 0) & (m.geom_conaffinity == 0)
        return [
            g
            for g in range(m.ngeom)
            if is_visual[g]
            and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
            and m.geom_bodyid[g] > 0
        ]

    def _mesh_arrays(self, mesh_id):
        if mesh_id not in self._mesh_cache:
            m = self.model
            vstart, fstart = m.mesh_vertadr[mesh_id], m.mesh_faceadr[mesh_id]
            faces = m.mesh_face[fstart : fstart + m.mesh_facenum[mesh_id]]
            verts = m.mesh_vert[vstart : vstart + m.mesh_vertnum[mesh_id]]
            normals = self._flat_normals(verts, faces)
            positions = verts[faces].reshape(-1, 3)
            triangles = np.arange(len(positions), dtype=np.uint32).reshape(-1, 3)
            self._mesh_cache[mesh_id] = (positions, triangles, normals)
        return self._mesh_cache[mesh_id]

    @staticmethod
    def _flat_normals(verts, faces):
        tri = verts[faces]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        return np.repeat(n, 3, axis=0)

    def _geom_rgba(self, gid):
        m = self.model
        mat = m.geom_matid[gid]
        default = np.array([0.5, 0.5, 0.5, 1.0])
        if mat >= 0 and np.allclose(m.geom_rgba[gid], default):
            return m.mat_rgba[mat].copy()
        return m.geom_rgba[gid].copy()

    def log_static(self, entity_root="world/robot", rgba=None):
        m = self.model
        for gid in self._visual_geoms():
            body = self._name(mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[gid], "body")
            path = f"{entity_root}/{body}/{self._name(mujoco.mjtObj.mjOBJ_GEOM, gid, 'geom')}"
            positions, triangles, normals = self._mesh_arrays(m.geom_dataid[gid])
            color = np.asarray(rgba if rgba is not None else self._geom_rgba(gid), dtype=float)
            rr.log(
                path,
                rr.Transform3D(
                    translation=m.geom_pos[gid],
                    quaternion=rr.Quaternion(xyzw=_wxyz_to_xyzw(m.geom_quat[gid])),
                ),
                rr.Mesh3D(
                    vertex_positions=positions,
                    triangle_indices=triangles,
                    vertex_normals=normals,
                    albedo_factor=color,
                ),
                static=True,
            )
        parent = entity_root.rsplit("/", 1)[0] if "/" in entity_root else entity_root
        rr.log(
            f"{parent}/table",
            rr.Boxes3D(
                centers=[[0.0, 0.0, self.table_z - _TABLE_HALF_SIZE[2]]],
                half_sizes=[_TABLE_HALF_SIZE],
                colors=[_TABLE_RGBA],
                fill_mode=rr.components.FillMode.Solid,
            ),
            static=True,
        )

    def log_pose(self, entity_root="world/robot"):
        d = self.data
        for body in range(1, self.model.nbody):
            rr.log(
                f"{entity_root}/{self._name(mujoco.mjtObj.mjOBJ_BODY, body, 'body')}",
                rr.Transform3D(
                    translation=d.xpos[body],
                    quaternion=rr.Quaternion(xyzw=_wxyz_to_xyzw(d.xquat[body])),
                ),
            )
