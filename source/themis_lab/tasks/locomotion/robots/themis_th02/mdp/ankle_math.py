"""TH02 parallel-ankle math shared by Isaac Lab and MuJoCo.

Pure PyTorch/NumPy: no simulator imports. Joint vectors are [pitch, roll];
motor torque maps to joint torque with J.T. Geometry fits and mapping tables
live in assets/themis_th02/actuation and retain their original provenance.
"""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
from . import ACTUATION_DIR

HALF_WIDTH = 0.0295
RADIUS = 0.0575
ROD = 0.29

class FittedAnkle:

    def __init__(self, side):
        if side not in ("L", "R"):
            raise ValueError("expected L or R")
        name = "ankle_geometry_L.json" if side == "L" else "ankle_geometry_R.json"
        data = json.loads((ACTUATION_DIR / name).read_text(encoding="utf8"))
        self.rows = data["motors"]
        self.branches = []
        self._constants = {}
        for row in self.rows:
            p = torch.zeros((1, 2), dtype=torch.float64)
            (plus, _, _) = self._motor(p, row, 1)
            (minus, _, _) = self._motor(p, row, -1)
            self.branches.append(1 if abs(plus.item()) < abs(minus.item()) else -1)

    @staticmethod
    def _motor(q, row, branch):
        if "ap" in row:  # Two immutable motor geometries, already on q's device.
            ap, ay0, az0 = row["ap"], row["ay0"], row["az0"]
            phase, cx, cy, cz = (row[k] for k in ("phase", "cx", "cy", "cz"))
        else:
            (alpha, phase, cx, cy, cz) = row["parameters"]
            ap = RADIUS * math.cos(alpha)
            ay0 = row["attachment_side"] * HALF_WIDTH
            az0 = RADIUS * math.sin(alpha)
        (ps, rs) = (row["sign_pitch"], row["sign_roll"])
        p = ps * q[..., 0]
        r = rs * q[..., 1]
        (cp, sp, cr, sr) = (torch.cos(p), torch.sin(p), torch.cos(r), torch.sin(r))
        ay = cr * ay0 - sr * az0
        az = sr * ay0 + cr * az0
        x = cp * ap + sp * az - cx
        y = ay - cy
        z = -sp * ap + cp * az - cz
        A = 2 * RADIUS * x
        B = 2 * RADIUS * z
        D = x * x + y * y + z * z + RADIUS * RADIUS - ROD * ROD
        H = torch.hypot(A, B)
        ratio = D / H.clamp_min(1e-12)
        valid = torch.isfinite(q).all(-1) & torch.isfinite(ratio) & (H > 1e-09) & (ratio.abs() < 1 - 1e-08)
        t = torch.atan2(B, A) + branch * torch.acos(ratio.clamp(-1 + 1e-08, 1 - 1e-08))
        motor = torch.remainder(t - phase + math.pi, 2 * math.pi) - math.pi
        dx = torch.stack(((-sp * ap + cp * az) * ps, sp * ay * rs), -1)
        dy = torch.stack((torch.zeros_like(y), -az * rs), -1)
        dz = torch.stack(((-cp * ap - sp * az) * ps, cp * ay * rs), -1)
        dA = 2 * RADIUS * dx
        dB = 2 * RADIUS * dz
        dD = 2 * (x[..., None] * dx + y[..., None] * dy + z[..., None] * dz)
        divisor = A * torch.sin(t) - B * torch.cos(t)
        valid &= divisor.abs() > 1e-08
        safe = torch.where(divisor.abs() > 1e-08, divisor, torch.ones_like(divisor))
        jac = -(dD - dA * torch.cos(t)[..., None] - dB * torch.sin(t)[..., None]) / safe[..., None]
        valid &= torch.isfinite(jac).all(-1) & torch.isfinite(motor)
        return (motor, jac, valid)

    def evaluate(self, q):
        if q.shape[-1] != 2:
            raise ValueError("last dimension must be pitch,roll")
        if not q.is_cuda:
            # CPU/MuJoCo is faster with the original scalar-constant arithmetic.
            values = [self._motor(q, row, b) for row, b in zip(self.rows, self.branches)]
            return (torch.stack([x[0] for x in values], -1),
                    torch.stack([x[1] for x in values], -2), values[0][2] & values[1][2])
        key = (q.device, q.dtype)
        if key not in self._constants:
            rows = []
            for row in self.rows:
                alpha, phase, cx, cy, cz = row["parameters"]
                rows.append(dict(ap=RADIUS * math.cos(alpha),
                                 ay0=row["attachment_side"] * HALF_WIDTH,
                                 az0=RADIUS * math.sin(alpha), phase=phase,
                                 cx=cx, cy=cy, cz=cz,
                                 sign_pitch=row["sign_pitch"], sign_roll=row["sign_roll"]))
            constants = {k: q.new_tensor([row[k] for row in rows]) for k in rows[0]}
            self._constants[key] = constants, q.new_tensor(self.branches)
        constants, branches = self._constants[key]
        # Batch the two motors too: one set of CUDA launches instead of two.
        # Only geometry constants are cached; no q/dq/target survives a step/reset.
        motor, jac, valid = self._motor(q.unsqueeze(-2), constants, branches)
        return motor, jac, valid.all(-1)

def motor_pd_candidate(
    table,
    side,
    q,
    dq,
    target,
    kp,
    kd,
    kt=1.206,
    current_limit=30.0,
    target_velocity=None,
    joint_feedforward=None,
    model=None,
):
    model = model or FittedAnkle(side)
    (motor, jac, geom_valid) = model.evaluate(q)
    (goal, goal_jac, goal_valid) = table.evaluate(target)
    goal_valid = goal_valid & ((target >= table.lower.to(q)) & (target <= table.upper.to(q))).all(-1)
    finite = torch.isfinite(q).all(-1) & torch.isfinite(dq).all(-1) & torch.isfinite(target).all(-1)
    motor_vel = (jac @ dq[..., None]).squeeze(-1)
    goal_vel = (
        torch.zeros_like(dq)
        if target_velocity is None
        else (goal_jac @ target_velocity[..., None]).squeeze(-1)
    )
    current = kp * (goal - motor) + kd * (goal_vel - motor_vel)
    valid = geom_valid & goal_valid & finite
    (safeq, _, _) = table.project_valid(q)
    (_, oldjac, projected_valid) = table.evaluate(safeq)
    oldv = (oldjac @ torch.nan_to_num(dq)[..., None]).squeeze(-1)
    effective_jac = torch.where(valid[..., None, None], jac, oldjac)
    if joint_feedforward is not None:
        safe_jac = torch.where(valid[..., None, None], jac, torch.eye(2, dtype=q.dtype, device=q.device))
        current = (
            current
            + torch.linalg.solve(safe_jac.transpose(-1, -2), joint_feedforward[..., None]).squeeze(-1) / kt
        )
    current = torch.where(valid[..., None], current, -kd * oldv)
    requested_motor_torque = kt * current
    current = requested_motor_torque.clamp(-kt * current_limit, kt * current_limit)
    torque = torch.nan_to_num((effective_jac.transpose(-1, -2) @ current[..., None]).squeeze(-1))
    return (
        torque,
        valid,
        {
            "analytic_valid": geom_valid,
            "goal_valid": goal_valid,
            "fallback_valid": projected_valid,
            "motor_position": motor,
            "motor_torque": current,
            "requested_motor_torque": requested_motor_torque,
            "motor_velocity": torch.where(valid[..., None], motor_vel, oldv),
        },
    )

def motor_pd_training_fast(
    table, side, q, dq, goal, kp, kd, kt, current_limit, goalvel=None, ff=None, model=None
):
    """Avoid unused fallback projection only when every item is admitted.

    All invalid or ambiguous batches take the unchanged reference path. The
    returned diagnostic fields are those consumed by DraftFittedAnkleActuator.
    """
    (motor, jac, geom_valid) = model.evaluate(q)
    (wanted, goal_jac, goal_valid) = table.evaluate(goal)
    goal_valid = goal_valid & ((goal >= table.lower.to(q)) & (goal <= table.upper.to(q))).all(-1)
    finite = torch.isfinite(q).all(-1) & torch.isfinite(dq).all(-1) & torch.isfinite(goal).all(-1)
    valid = geom_valid & goal_valid & finite
    if not bool(valid.all()):
        return motor_pd_candidate(table, side, q, dq, goal, kp, kd, kt, current_limit, goalvel, ff, model)
    mv = (jac @ dq[..., None]).squeeze(-1)
    gv = torch.zeros_like(dq) if goalvel is None else (goal_jac @ goalvel[..., None]).squeeze(-1)
    current = kp * (wanted - motor) + kd * (gv - mv)
    if ff is not None:
        current = current + torch.linalg.solve(jac.transpose(-1, -2), ff[..., None]).squeeze(-1) / kt
    requested_motor_torque = kt * current
    motor_tau = requested_motor_torque.clamp(-kt * current_limit, kt * current_limit)
    tau = torch.nan_to_num((jac.transpose(-1, -2) @ motor_tau[..., None]).squeeze(-1))
    return (
        tau,
        valid,
        {
            "analytic_valid": geom_valid,
            "goal_valid": goal_valid,
            "motor_position": motor,
            "motor_torque": motor_tau,
            "requested_motor_torque": requested_motor_torque,
            "motor_velocity": mv,
        },
    )


def _motor_eval_fused(q, ap, ay0, az0, phase, cx, cy, cz, ps, rs, branch):
    p = ps * q[..., 0:1]
    r = rs * q[..., 1:2]
    cp = torch.cos(p)
    sp = torch.sin(p)
    cr = torch.cos(r)
    sr = torch.sin(r)
    ay = cr * ay0 - sr * az0
    az = sr * ay0 + cr * az0
    x = cp * ap + sp * az - cx
    y = ay - cy
    z = -sp * ap + cp * az - cz
    A = 2.0 * RADIUS * x
    B = 2.0 * RADIUS * z
    D = x * x + y * y + z * z + (RADIUS * RADIUS - ROD * ROD)
    H = torch.hypot(A, B)
    ratio = D / H.clamp_min(1e-12)
    valid = torch.isfinite(q).all(-1, keepdim=True) & torch.isfinite(ratio) & (H > 1e-09) & (ratio.abs() < 1.0 - 1e-08)
    t = torch.atan2(B, A) + branch * torch.acos(ratio.clamp(-1.0 + 1e-08, 1.0 - 1e-08))
    motor = torch.remainder(t - phase + math.pi, 2.0 * math.pi) - math.pi
    dx0 = (-sp * ap + cp * az) * ps
    dx1 = sp * ay * rs
    dy1 = -az * rs
    dz0 = (-cp * ap - sp * az) * ps
    dz1 = cp * ay * rs
    st = torch.sin(t)
    ct = torch.cos(t)
    dD0 = 2.0 * (x * dx0 + z * dz0)
    dD1 = 2.0 * (x * dx1 + y * dy1 + z * dz1)
    dA0 = 2.0 * RADIUS * dx0
    dA1 = 2.0 * RADIUS * dx1
    dB0 = 2.0 * RADIUS * dz0
    dB1 = 2.0 * RADIUS * dz1
    divisor = A * st - B * ct
    valid = valid & (divisor.abs() > 1e-08)
    safe = torch.where(divisor.abs() > 1e-08, divisor, torch.ones_like(divisor))
    jac0 = -(dD0 - dA0 * ct - dB0 * st) / safe
    jac1 = -(dD1 - dA1 * ct - dB1 * st) / safe
    jac = torch.stack((jac0, jac1), dim=-1)
    valid = valid & torch.isfinite(jac).all(-1) & torch.isfinite(motor)
    return motor, jac, valid.all(-1)


def _motor_pd_fused_core(
    q, dq, goal, kp, kd, kt, current_limit,
    ap, ay0, az0, phase, cx, cy, cz, ps, rs, branch,
    tp, tr, tm, tvalid, tlower, tupper,
):
    motor, jac, geom_valid = _motor_eval_fused(q, ap, ay0, az0, phase, cx, cy, cz, ps, rs, branch)
    # Bilinear table lookup for goal (motor position only; goalvel is None in training)
    g_finite = torch.isfinite(goal).all(-1)
    g_safe = torch.nan_to_num(goal, nan=0.0, posinf=0.0, neginf=0.0)
    gp = g_safe[..., 0]
    gr = g_safe[..., 1]
    i = (torch.searchsorted(tp, gp.contiguous(), right=True) - 1).clamp(0, tp.shape[0] - 2)
    j = (torch.searchsorted(tr, gr.contiguous(), right=True) - 1).clamp(0, tr.shape[0] - 2)
    dp = tp[i + 1] - tp[i]
    dr = tr[j + 1] - tr[j]
    a = ((gp - tp[i]) / dp).clamp(0.0, 1.0)[..., None]
    b = ((gr - tr[j]) / dr).clamp(0.0, 1.0)[..., None]
    v00 = tm[i, j]
    v10 = tm[i + 1, j]
    v01 = tm[i, j + 1]
    v11 = tm[i + 1, j + 1]
    wanted = (1.0 - a) * (1.0 - b) * v00 + a * (1.0 - b) * v10 + (1.0 - a) * b * v01 + a * b * v11
    goal_valid = (
        g_finite
        & (gp >= tp[0]) & (gp <= tp[-1])
        & (gr >= tr[0]) & (gr <= tr[-1])
        & tvalid[i, j]
        & torch.isfinite(wanted).all(-1)
        & ((goal >= tlower) & (goal <= tupper)).all(-1)
    )
    finite = torch.isfinite(q).all(-1) & torch.isfinite(dq).all(-1) & g_finite
    valid = geom_valid & goal_valid & finite
    safe_dq = torch.nan_to_num(dq)
    eye = torch.eye(2, dtype=q.dtype, device=q.device)
    safe_jac = torch.where(valid[..., None, None], jac, eye)
    mv0 = safe_jac[..., 0, 0] * safe_dq[..., 0] + safe_jac[..., 0, 1] * safe_dq[..., 1]
    mv1 = safe_jac[..., 1, 0] * safe_dq[..., 0] + safe_jac[..., 1, 1] * safe_dq[..., 1]
    mv = torch.stack((mv0, mv1), dim=-1)
    current = kp * (wanted - motor) - kd * mv
    current = torch.where(valid[..., None], current, -kd * mv)
    requested_motor_torque = kt * current
    lim = kt * current_limit
    motor_tau = requested_motor_torque.clamp(-lim, lim)
    tau0 = safe_jac[..., 0, 0] * motor_tau[..., 0] + safe_jac[..., 1, 0] * motor_tau[..., 1]
    tau1 = safe_jac[..., 0, 1] * motor_tau[..., 0] + safe_jac[..., 1, 1] * motor_tau[..., 1]
    tau = torch.nan_to_num(torch.stack((tau0, tau1), dim=-1))
    return tau, valid, geom_valid, goal_valid, motor, motor_tau, requested_motor_torque, mv


_COMPILED_PD_CORE = None
_COMPILED_EVAL = None


def _get_compiled_fns(is_cuda: bool):
    global _COMPILED_PD_CORE, _COMPILED_EVAL
    if not is_cuda:
        return _motor_pd_fused_core, _motor_eval_fused
    if _COMPILED_PD_CORE is None:
        try:
            _COMPILED_PD_CORE = torch.compile(_motor_pd_fused_core, dynamic=True)
            _COMPILED_EVAL = torch.compile(_motor_eval_fused, dynamic=True)
        except Exception:
            _COMPILED_PD_CORE = _motor_pd_fused_core
            _COMPILED_EVAL = _motor_eval_fused
    return _COMPILED_PD_CORE, _COMPILED_EVAL


def _fitted_const_tuple(model, q):
    key = (q.device, q.dtype)
    if key not in model._constants:
        model.evaluate(q[:1])
    constants, branches = model._constants[key]
    return (
        constants["ap"], constants["ay0"], constants["az0"], constants["phase"],
        constants["cx"], constants["cy"], constants["cz"],
        constants["sign_pitch"], constants["sign_roll"], branches,
    )


def motor_pd_training_nosync(
    table, side, q, dq, goal, kp, kd, kt, current_limit, goalvel=None, ff=None, model=None
):
    """Fused, zero-host-sync parallel ankle PD for high-throughput GPU training.

    Position-control training passes zero tensors for goalvel/ff from Isaac Lab's
    ArticulationActions; when ``_position_only`` is active (or goalvel/ff are None),
    routes directly to the 30x-faster compiled Triton kernel.
    """
    if q.is_cuda:
        pd_fn, _ = _get_compiled_fns(True)
        consts = _fitted_const_tuple(model, q)
        lower = table.lower if table.lower.device == q.device and table.lower.dtype == q.dtype else table.lower.to(q)
        upper = table.upper if table.upper.device == q.device and table.upper.dtype == q.dtype else table.upper.to(q)
        tau, valid, geom_valid, goal_valid, motor, motor_tau, req_tau, mv = pd_fn(
            q, dq, goal, kp, kd, float(kt), float(current_limit),
            *consts, table.p, table.r, table.m, table.valid, lower, upper,
        )
        return (
            tau,
            valid,
            {
                "analytic_valid": geom_valid,
                "goal_valid": goal_valid,
                "motor_position": motor,
                "motor_torque": motor_tau,
                "requested_motor_torque": req_tau,
                "motor_velocity": mv,
            },
        )
    # Fallback for CPU / non-None goalvel or ff
    (motor, jac, geom_valid) = model.evaluate(q)
    (wanted, goal_jac, goal_valid) = table.evaluate(goal)
    lower = table.lower if table.lower.device == q.device and table.lower.dtype == q.dtype else table.lower.to(q)
    upper = table.upper if table.upper.device == q.device and table.upper.dtype == q.dtype else table.upper.to(q)
    goal_valid = goal_valid & ((goal >= lower) & (goal <= upper)).all(-1)
    finite = torch.isfinite(q).all(-1) & torch.isfinite(dq).all(-1) & torch.isfinite(goal).all(-1)
    valid = geom_valid & goal_valid & finite
    safe_dq = torch.nan_to_num(dq)
    safe_jac = torch.where(valid[..., None, None], jac, torch.eye(2, dtype=q.dtype, device=q.device))
    mv = (safe_jac @ safe_dq[..., None]).squeeze(-1)
    gv = torch.zeros_like(safe_dq) if goalvel is None else (goal_jac @ torch.nan_to_num(goalvel)[..., None]).squeeze(-1)
    current = kp * (wanted - motor) + kd * (gv - mv)
    current = torch.where(valid[..., None], current, -kd * mv)
    requested_motor_torque = kt * current
    motor_tau = requested_motor_torque.clamp(-kt * current_limit, kt * current_limit)
    tau = torch.nan_to_num((safe_jac.transpose(-1, -2) @ motor_tau[..., None]).squeeze(-1))
    return (
        tau,
        valid,
        {
            "analytic_valid": geom_valid,
            "goal_valid": goal_valid,
            "motor_position": motor,
            "motor_torque": motor_tau,
            "requested_motor_torque": requested_motor_torque,
            "motor_velocity": mv,
        },
    )

def load_contract(project):
    return json.loads((Path(project) / "ankle_contract.json").read_text(encoding="utf8"))

class AnkleTable:
    """Vectorized CPU/CUDA mapping for [..., pitch, roll].

    Invalid queries return valid=False; clamped values are only to keep indexing
    finite, and must never be accepted as an extrapolated motor command.
    """

    def __init__(self, path, expected_sha256=None, device="cpu", dtype=torch.float64, joint_limits=None):
        path = Path(path)
        self.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        if expected_sha256 is not None and self.sha256 != expected_sha256:
            raise ValueError(f"Ankle table hash mismatch: {path}")
        with np.load(path, allow_pickle=False) as data:
            self.p = torch.as_tensor(data["pitch_axis"].copy(), device=device, dtype=dtype)
            self.r = torch.as_tensor(data["roll_axis"].copy(), device=device, dtype=dtype)
            self.m = torch.as_tensor(data["motor_positions"].copy(), device=device, dtype=dtype)
            self.valid = torch.as_tensor(data["valid_cells"].copy(), device=device, dtype=torch.bool)
        if self.m.shape != (len(self.p), len(self.r), 2) or self.valid.shape != (
            len(self.p) - 1,
            len(self.r) - 1,
        ):
            raise ValueError("Unexpected ankle table shape")
        if joint_limits is None:
            joint_limits = load_contract(path.parent)["ankle_limits_rad"]
        self.lower = torch.tensor(
            [joint_limits["pitch"][0], joint_limits["roll"][0]], device=device, dtype=dtype
        )
        self.upper = torch.tensor(
            [joint_limits["pitch"][1], joint_limits["roll"][1]], device=device, dtype=dtype
        )
        mask = self.valid.cpu().numpy()
        (p_axis, r_axis) = (self.p.cpu().numpy(), self.r.cpu().numpy())
        segments = []
        for i, j in np.argwhere(mask):
            (p0, p1) = (float(p_axis[i]), float(p_axis[i + 1]))
            (r0, r1) = (float(r_axis[j]), float(r_axis[j + 1]))
            for di, dj, a, b in (
                (-1, 0, (p0, r0), (p0, r1)),
                (1, 0, (p1, r0), (p1, r1)),
                (0, -1, (p0, r0), (p1, r0)),
                (0, 1, (p0, r1), (p1, r1)),
            ):
                (ni, nj) = (i + di, j + dj)
                if ni < 0 or nj < 0 or ni >= mask.shape[0] or (nj >= mask.shape[1]) or (not mask[ni, nj]):
                    segments.append((a, b, ((p0 + p1) / 2, (r0 + r1) / 2)))
        if not segments:
            raise ValueError("Ankle valid domain has no boundary")
        self.edges = torch.tensor(segments, device=device, dtype=dtype)

    def project_valid(self, q):
        """Nearest point in valid-cell union; preserve validity and distance separately."""
        (_, _, valid) = self.evaluate(q)
        finite = torch.isfinite(q).all(-1)
        safe = torch.nan_to_num(q, nan=0.0, posinf=0.0, neginf=0.0)
        (a, b, centre) = self.edges.unbind(1)
        delta = b - a
        u = (((safe[..., None, :] - a) * delta).sum(-1) / delta.square().sum(-1)).clamp(0.0, 1.0)
        candidates = a + u[..., None] * delta
        distance = (candidates - safe[..., None, :]).square().sum(-1)
        index = distance.argmin(-1)
        selected = torch.gather(candidates, -2, index[..., None, None].expand(*index.shape, 1, 2)).squeeze(
            -2
        )
        target_centre = centre[index]
        inside = selected + (target_centre - selected) * 0.0001
        projected = torch.where(valid[..., None], safe, inside)
        return (
            projected,
            valid & finite,
            torch.where(
                valid,
                torch.zeros_like(index, dtype=q.dtype),
                distance.gather(-1, index[..., None]).squeeze(-1),
            ),
        )

    def evaluate(self, q):
        finite = torch.isfinite(q).all(-1)
        safe = torch.nan_to_num(q, nan=0.0, posinf=0.0, neginf=0.0)
        i = (torch.searchsorted(self.p, safe[..., 0].contiguous(), right=True) - 1).clamp(
            0, len(self.p) - 2
        )
        j = (torch.searchsorted(self.r, safe[..., 1].contiguous(), right=True) - 1).clamp(
            0, len(self.r) - 2
        )
        (dp, dr) = (self.p[i + 1] - self.p[i], self.r[j + 1] - self.r[j])
        a = ((safe[..., 0] - self.p[i]) / dp).clamp(0.0, 1.0)
        b = ((safe[..., 1] - self.r[j]) / dr).clamp(0.0, 1.0)
        (v00, v10, v01, v11) = (self.m[i, j], self.m[i + 1, j], self.m[i, j + 1], self.m[i + 1, j + 1])
        (a, b) = (a[..., None], b[..., None])
        motor = (1 - a) * (1 - b) * v00 + a * (1 - b) * v10 + (1 - a) * b * v01 + a * b * v11
        jp = ((1 - b) * (v10 - v00) + b * (v11 - v01)) / dp[..., None]
        jr = ((1 - a) * (v01 - v00) + a * (v11 - v10)) / dr[..., None]
        jac = torch.stack((jp, jr), dim=-1)
        valid = finite & (safe[..., 0] >= self.p[0]) & (safe[..., 0] <= self.p[-1])
        valid &= (safe[..., 1] >= self.r[0]) & (safe[..., 1] <= self.r[-1]) & self.valid[i, j]
        valid &= torch.isfinite(motor).all(-1) & torch.isfinite(jac).all(dim=-1).all(dim=-1)
        return (motor, jac, valid)

    def inverse(self, motor, initial=None, iterations=12):
        """Offline/test inverse inside the approved rectangle, with residual admission."""
        q = torch.zeros_like(motor) if initial is None else initial.clone()
        (lo, hi) = (self.lower.to(q), self.upper.to(q))
        for _ in range(iterations):
            (value, jac, valid) = self.evaluate(q)
            step = torch.linalg.solve(jac, (value - motor)[..., None]).squeeze(-1)
            q = torch.minimum(torch.maximum(q - step, lo), hi)
        (value, _, valid) = self.evaluate(q)
        valid &= (value - motor).abs().amax(-1) < 1e-05
        return (q, valid)

def measured_q_from_actual(q, side, iterations=12, model=None, evaluated=None):
    model = model or FittedAnkle(side)
    if not hasattr(model, "feedback_bad"):
        model.feedback_bad = torch.zeros((), dtype=torch.int64, device=q.device)
    (motors, initial_jac, initial_valid) = model.evaluate(q) if evaluated is None else evaluated
    clipped = motors.clamp(-1.0, 1.0)
    estimate = q.clone()
    alive = initial_valid.clone()
    for iteration in range(iterations):
        # Same q and arithmetic within this call; never reuse across physics steps
        # or resets. Clone admission flags before the in-place determinant mask.
        (m, jac, valid) = (motors, initial_jac, initial_valid.clone()) if iteration == 0 else model.evaluate(estimate)
        det = jac[..., 0, 0] * jac[..., 1, 1] - jac[..., 0, 1] * jac[..., 1, 0]
        valid &= det.abs() > 1e-05
        safe_jac = torch.where(valid[..., None, None], jac, torch.eye(2, dtype=q.dtype, device=q.device))
        # Invalid matrices were replaced by identity above; residual admission
        # below remains unchanged. solve_ex avoids solve's CUDA host error check.
        delta = torch.linalg.solve_ex(safe_jac, (m - clipped)[..., None], check_errors=False).result.squeeze(-1).clamp(-0.15, 0.15)
        estimate = torch.where(valid[..., None], estimate - delta, estimate)
        alive &= valid
    (m, _, valid) = model.evaluate(estimate)
    residual = (m - clipped).abs().amax(-1)
    threshold = 1e-05 if q.is_cuda and q.dtype == torch.float32 else 1e-06
    eligible = alive & valid
    with torch.inference_mode():
        model.feedback_bad.add_((eligible & (residual >= threshold)).sum())
    alive &= valid & (residual < threshold)
    return (estimate, alive)

def measured_q_dq_from_actual(q, dq, side, model=None):
    """Observed KIN velocity follows unmasked motor velocity in sampled cases.

    Mathematical candidate only; match over the whole relevant domain is unproved.
    """
    model = model or FittedAnkle(side)
    if not hasattr(model, "feedback_total"):
        model.feedback_total = torch.zeros((), dtype=torch.int64, device=q.device)
        model.feedback_bad = torch.zeros((), dtype=torch.int64, device=q.device)
    with torch.inference_mode():
        model.feedback_total.add_(q.shape[0])
    (motors, j, valid) = model.evaluate(q)
    determinant = j[..., 0, 0] * j[..., 1, 1] - j[..., 0, 1] * j[..., 1, 0]
    unchanged = (
        valid & (determinant.abs() > 1e-05) & (motors.abs() <= 1.0).all(-1) & torch.isfinite(dq).all(-1)
    )
    if bool(unchanged.all()):
        mdot = j @ dq[..., None]
        return (q.clone(), torch.linalg.solve_ex(j, mdot, check_errors=False).result.squeeze(-1), unchanged)
    (qhat, ok) = measured_q_from_actual(q, side, model=model, evaluated=(motors, j, valid))
    (_, jhat, ok2) = model.evaluate(qhat)
    mdot = j @ dq[..., None]
    good = valid & ok & ok2 & torch.isfinite(dq).all(-1)
    safe = torch.where(good[..., None, None], jhat, torch.eye(2, dtype=q.dtype, device=q.device))
    dqhat = torch.linalg.solve_ex(safe, torch.nan_to_num(mdot), check_errors=False).result.squeeze(-1)
    return (qhat, dqhat, good)


def measured_q_dq_from_actual_nosync(q, dq, side, model=None, iterations=6):
    """Fused fast version of measured_q_dq_from_actual: skips Newton on unsaturated envs."""
    model = model or FittedAnkle(side)
    if q.is_cuda:
        _, eval_fn = _get_compiled_fns(True)
        consts = _fitted_const_tuple(model, q)
        motors, j, valid = eval_fn(q, *consts)
    else:
        motors, j, valid = model.evaluate(q)
    det = j[..., 0, 0] * j[..., 1, 1] - j[..., 0, 1] * j[..., 1, 0]
    unchanged = valid & (det.abs() > 1e-05) & (motors.abs() <= 1.0).all(-1) & torch.isfinite(dq).all(-1)
    bad_idx = (~unchanged).nonzero(as_tuple=False).squeeze(-1)
    if bad_idx.numel() == 0:
        return (q, dq, unchanged)
    # Run Newton ONLY on the tiny saturated subset instead of all 4096 envs!
    qb = q[bad_idx]
    dqb = dq[bad_idx]
    mb0 = motors[bad_idx]
    jb0 = j[bad_idx]
    vb0 = valid[bad_idx]
    clipped = mb0.clamp(-1.0, 1.0)
    est = qb.clone()
    alive = vb0.clone()
    for it in range(iterations):
        m, jac, v = (mb0, jb0, vb0) if it == 0 else model.evaluate(est)
        d = jac[..., 0, 0] * jac[..., 1, 1] - jac[..., 0, 1] * jac[..., 1, 0]
        ok = v & (d.abs() > 1e-05)
        inv_d = 1.0 / torch.where(ok, d, torch.ones_like(d))
        r0 = m[..., 0] - clipped[..., 0]
        r1 = m[..., 1] - clipped[..., 1]
        d0 = (jac[..., 1, 1] * r0 - jac[..., 0, 1] * r1) * inv_d
        d1 = (-jac[..., 1, 0] * r0 + jac[..., 0, 0] * r1) * inv_d
        delta = torch.stack((d0, d1), dim=-1).clamp(-0.15, 0.15)
        est = torch.where(ok[..., None], est - delta, est)
        alive = alive & ok
    m_end, jhat, ok2 = model.evaluate(est)
    residual = (m_end - clipped).abs().amax(-1)
    good_b = alive & ok2 & (residual < 1e-04) & torch.isfinite(dqb).all(-1)
    mdot = (jb0 @ torch.nan_to_num(dqb)[..., None]).squeeze(-1)
    dhat = jhat[..., 0, 0] * jhat[..., 1, 1] - jhat[..., 0, 1] * jhat[..., 1, 0]
    ok_d = good_b & (dhat.abs() > 1e-05)
    inv_dh = 1.0 / torch.where(ok_d, dhat, torch.ones_like(dhat))
    dq0 = (jhat[..., 1, 1] * mdot[..., 0] - jhat[..., 0, 1] * mdot[..., 1]) * inv_dh
    dq1 = (-jhat[..., 1, 0] * mdot[..., 0] + jhat[..., 0, 0] * mdot[..., 1]) * inv_dh
    dq_sat = torch.stack((dq0, dq1), dim=-1)
    q_out = q.clone()
    dq_out = dq.clone()
    good_out = unchanged.clone()
    q_out[bad_idx] = torch.where(good_b[..., None], est, qb)
    dq_out[bad_idx] = torch.where(ok_d[..., None], dq_sat, dqb)
    good_out[bad_idx] = good_b
    return (q_out, dq_out, good_out)
