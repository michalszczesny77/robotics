"""Joint offsets and tip offset from multi-posture touches of fixed table points.

Each physical point is touched from several postures. With a correct joint_map and tip_offset_m
all touches of one point land on one spot on the table. The fit solves for joint offset_deg
changes, the tip offset and one unknown point per group (z softly held at table_z).

Two directions are not observable from touches and need a gauge:
- shoulder_pan: a pan offset rotates every touch about the vertical base axis, the free points
  follow. Fixed unless fit_pan (then only its prior holds it).
- wrist_roll vs tip azimuth: the roll joint axis passes through the gripper body origin, so a roll
  offset change is exactly a rotation of the tip about that axis. By default the tip azimuth about
  the roll axis is held at its current value (the tip geometry does not change when the servo
  horn is re-seated) and the roll offset takes the rotation; tip radius and axial position are
  fitted. fix_roll does the opposite: roll held, tip fitted in all three directions.
"""

import re
from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.optimize import least_squares

from robotics.envs.so101.twin import TIP_SITE

FIT_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
TIP_AXES = ("radial", "tangential", "axial")
GROUP_PATTERN = r"[A-Za-z]+"
ROBUST_SCALE = 2.0  # soft_l1 knee on touch residuals, in touch sigmas


def group_touches(touches, pattern=GROUP_PATTERN):
    groups, skipped = {}, []
    for touch in touches:
        match = re.match(pattern, str(touch.get("label", "")))
        if match is None or "joints_deg" not in touch:
            skipped.append(touch.get("label"))
            continue
        groups.setdefault(match.group(0), []).append(touch)
    return groups, skipped


def current_offsets(joint_map):
    joint_map = joint_map or {}
    return {j: float((joint_map.get(j) or {}).get("offset_deg", 0.0)) for j in FIT_JOINTS}


def spread_mm(tips, table_z):
    tips = np.asarray(tips, float)
    mean = tips.mean(axis=0)
    dxy = np.linalg.norm(tips[:, :2] - mean[:2], axis=1) * 1e3
    dz = np.abs(tips[:, 2] - mean[2]) * 1e3
    return {
        "n": len(tips),
        "xy_rms": float(np.sqrt(np.mean(dxy**2))),
        "xy_max": float(dxy.max()),
        "z_rms": float(np.sqrt(np.mean(dz**2))),
        "z_max": float(dz.max()),
        "z_table": float((mean[2] - table_z) * 1e3),
        "dxy": dxy,
        "dz": dz,
    }


def pooled_spread(spreads):
    dxy = np.concatenate([s["dxy"] for s in spreads])
    dz = np.concatenate([s["dz"] for s in spreads])
    return {
        "n": len(dxy),
        "xy_rms": float(np.sqrt(np.mean(dxy**2))),
        "xy_max": float(dxy.max()),
        "z_rms": float(np.sqrt(np.mean(dz**2))),
        "z_max": float(dz.max()),
        "z_table": float(np.mean([s["z_table"] for s in spreads])),
    }


class TipKinematics:
    """Tip FK with joint offset changes; matches twin.tip_position (without its 0.1 mm rounding)."""

    def __init__(self, twin, joint_map=None):
        m = twin.model
        joint_map = joint_map or {}
        self.twin = twin
        self.model = m
        self.data = mujoco.MjData(m)
        self.site = m.site(TIP_SITE).id
        self.body = m.body("gripper").id
        names = [(joint_map.get(j) or {}).get("joint", j) for j in FIT_JOINTS]
        self.qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in names])
        roll = m.joint(names[FIT_JOINTS.index("wrist_roll")]).id
        if m.jnt_bodyid[roll] != self.body or m.site_bodyid[self.site] != self.body:
            raise ValueError("expected wrist_roll joint and tip site on the gripper body")
        axis = np.asarray(m.jnt_axis[roll], float)
        self.roll_axis = axis / np.linalg.norm(axis)
        self.roll_pos = np.asarray(m.jnt_pos[roll], float)
        self.site_local = np.asarray(m.site_pos[self.site], float)

    def base_qpos(self, joints_list):
        rows = []
        for joints in joints_list:
            self.twin.set_joints_deg(joints)
            rows.append(self.twin.data.qpos.copy())
        return np.array(rows)

    def tips(self, qpos_base, offset_delta_deg, tip_offset):
        q = np.array(qpos_base, float)
        q[:, self.qadr] += np.radians(offset_delta_deg)
        tip_offset = np.asarray(tip_offset, float)
        out = np.empty((len(q), 3))
        for i, row in enumerate(q):
            self.data.qpos[:] = row
            mujoco.mj_kinematics(self.model, self.data)
            rot = self.data.xmat[self.body].reshape(3, 3)
            out[i] = self.data.site_xpos[self.site] + rot @ tip_offset
        return out

    def tip_cylinder(self, tip_offset):
        # Rows: radial, tangential, axial unit vectors about the roll axis at this tip (gripper
        # body frame), plus the tip's radius and axial coordinate.
        v = self.site_local + np.asarray(tip_offset, float) - self.roll_pos
        ez = self.roll_axis
        perp = v - (v @ ez) * ez
        radius = float(np.linalg.norm(perp))
        er = perp / radius
        return np.stack([er, np.cross(ez, er), ez]), radius, float(v @ ez)


@dataclass
class FitResult:
    offsets_deg: dict
    tip_offset_m: np.ndarray
    points: dict
    tips: dict
    tip_cyl_mm: dict
    names: list
    values: np.ndarray
    stderr: np.ndarray
    corr: np.ndarray
    noise_mm: float
    success: bool
    message: str


def _robust_loss(n_robust, scale):
    c2 = scale**2

    def loss(z):
        rho = np.vstack([z, np.ones_like(z), np.zeros_like(z)])
        s = np.sqrt(1 + z[:n_robust] / c2)
        rho[0, :n_robust] = 2 * c2 * (s - 1)
        rho[1, :n_robust] = 1 / s
        rho[2, :n_robust] = -0.5 / (c2 * s**3)
        return rho

    return loss


def fit_kinematics(
    kin,
    groups,
    offsets_deg,
    tip_offset_m,
    table_z,
    *,
    fit_pan=False,
    fix_roll=False,
    sigma_mm=1.0,
    prior_deg=5.0,
    roll_prior_deg=20.0,
    prior_tip_mm=10.0,
    table_sigma_mm=1.0,
):
    gnames = list(groups)
    joints_list = [t["joints_deg"] for g in gnames for t in groups[g]]
    gidx = np.array([i for i, g in enumerate(gnames) for _ in groups[g]])
    qbase = kin.base_qpos(joints_list)
    tip0 = np.asarray(tip_offset_m, float)
    basis, radius0, axial0 = kin.tip_cylinder(tip0)

    free_j = [
        j
        for j in FIT_JOINTS
        if (j != "shoulder_pan" or fit_pan) and (j != "wrist_roll" or not fix_roll)
    ]
    free_t = [a for a in TIP_AXES if a != "tangential" or fix_roll]
    jsel = [FIT_JOINTS.index(j) for j in free_j]
    tsel = [TIP_AXES.index(a) for a in free_t]
    nj, nt, ng = len(free_j), len(free_t), len(gnames)
    j_sigma = np.array([roll_prior_deg if j == "wrist_roll" else prior_deg for j in free_j])

    def unpack(x):
        d_off = np.zeros(len(FIT_JOINTS))
        d_off[jsel] = x[:nj]
        d_cyl = np.zeros(3)
        d_cyl[tsel] = x[nj : nj + nt]
        tip = tip0 + basis.T @ d_cyl * 1e-3
        return d_off, d_cyl, tip, x[nj + nt :].reshape(ng, 3) * 1e-3

    def residuals(x):
        d_off, _, tip, pts = unpack(x)
        tips = kin.tips(qbase, d_off, tip)
        r_touch = ((tips - pts[gidx]) * 1e3 / sigma_mm).ravel()
        r_table = (pts[:, 2] - table_z) * 1e3 / table_sigma_mm
        r_prior = np.concatenate([x[:nj] / j_sigma, x[nj : nj + nt] / prior_tip_mm])
        return np.concatenate([r_touch, r_table, r_prior])

    tips0 = kin.tips(qbase, np.zeros(len(FIT_JOINTS)), tip0)
    pts0 = np.array([tips0[gidx == i].mean(axis=0) for i in range(ng)])
    x0 = np.concatenate([np.zeros(nj + nt), pts0.ravel() * 1e3])
    n_robust = 3 * len(joints_list)
    res = least_squares(
        residuals, x0, loss=_robust_loss(n_robust, ROBUST_SCALE), x_scale=1.0, method="trf"
    )

    d_off, d_cyl, tip, pts = unpack(res.x)
    tips = kin.tips(qbase, d_off, tip)
    touch_r = res.fun[:n_robust]
    dof = n_robust - 3 * ng - nj - nt
    scale = float(np.sqrt(np.sum(touch_r**2) / dof)) if dof > 0 else 1.0
    jac = res.jac.copy()
    jac[:n_robust] /= max(scale, 1e-9)
    with np.errstate(all="ignore"):  # macOS Accelerate BLAS raises spurious flags, results exact
        cov = np.linalg.pinv(jac.T @ jac)
    se_all = np.sqrt(np.clip(np.diag(cov), 0, None))
    k = nj + nt
    se = se_all[:k]
    corr = cov[:k, :k] / np.outer(se, se) if k else np.zeros((0, 0))
    names = free_j + [f"tip_{a}" for a in free_t]
    values = np.concatenate(
        [
            [offsets_deg[j] + d_off[FIT_JOINTS.index(j)] for j in free_j],
            [{"radial": radius0, "tangential": 0.0, "axial": axial0}[a] * 1e3 for a in free_t],
        ]
    )
    values[nj:] += d_cyl[tsel]
    return FitResult(
        offsets_deg={j: offsets_deg[j] + d_off[i] for i, j in enumerate(FIT_JOINTS)},
        tip_offset_m=tip,
        points={g: pts[i] for i, g in enumerate(gnames)},
        tips={g: tips[gidx == i] for i, g in enumerate(gnames)},
        tip_cyl_mm={
            "radius": float(np.hypot(radius0 * 1e3 + d_cyl[0], d_cyl[1])),
            "axial": axial0 * 1e3 + d_cyl[2],
            "radius0": radius0 * 1e3,
            "axial0": axial0 * 1e3,
        },
        names=names,
        values=values,
        stderr=se,
        corr=corr,
        noise_mm=sigma_mm * scale,
        success=bool(res.success),
        message=str(res.message),
    )
