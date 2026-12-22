"""CPU sim-to-sim adapter for the parallel ankle.

This reproduces its target/ankle arithmetic, not Isaac contact or hardware.
"""
import json
import numpy as np
import torch
from themis_lab.tasks.locomotion.robots.themis_th02.mdp import ACTUATION_DIR
from themis_lab.tasks.locomotion.robots.themis_th02.mdp.action_math import TargetTransform
from themis_lab.tasks.locomotion.robots.themis_th02.mdp.ankle_math import (
    AnkleTable, FittedAnkle, measured_q_dq_from_actual, motor_pd_candidate,
)


class ParallelAnkleAdapter:
    def __init__(self, names):
        self.names = list(names)
        self.ids = {s: [names.index('ANKLE_PITCH_' + s), names.index('ANKLE_ROLL_' + s)] for s in 'LR'}
        self.transform = TargetTransform(names)
        frozen = ACTUATION_DIR
        vendor = json.loads((frozen / 'ankle_contract.json').read_text())
        limits = vendor['ankle_limits_rad']
        self.tables = {}
        for side in 'LR':
            cfg = vendor['ankle_motor']
            table = AnkleTable(frozen / cfg['mapping_paths'][side], cfg['mapping_sha256'][side], device='cpu', dtype=torch.float32, joint_limits=limits)
            table.lower[:] = torch.tensor([-.945, -.37]); table.upper[:] = torch.tensor([.955, .37])
            self.tables[side] = table
        self.models = {s: FittedAnkle(s) for s in 'LR'}
        self.gain = json.loads((ACTUATION_DIR / 'ankle_motor_gains.json').read_text())['ankle_current_gain']
        self.previous = None
        self.invalid_observations = 0
        self.invalid_motor = 0
        torch.set_num_threads(1)

    def reset(self, q):
        self.previous = torch.as_tensor(np.array(q, copy=True), dtype=torch.float32).reshape(1, -1)

    def observe(self, q, dq):
        q = np.array(q, copy=True); dq = np.array(dq, copy=True)
        with torch.inference_mode():
            for side, ix in self.ids.items():
                x = torch.tensor(q[ix], dtype=torch.float32).reshape(1, 2)
                v = torch.tensor(dq[ix], dtype=torch.float32).reshape(1, 2)
                motor, jac, valid = self.models[side].evaluate(x)
                det = jac[:, 0, 0] * jac[:, 1, 1] - jac[:, 0, 1] * jac[:, 1, 0]
                # If clipping does nothing, each iteration in the reference
                # inverse has zero residual. Keep the original path otherwise.
                if bool((valid & (det.abs() > 1e-5) & (motor.abs() <= 1).all(-1) & torch.isfinite(v).all(-1)).all()):
                    qhat, vhat = x, v
                else:
                    qhat, vhat, valid = measured_q_dq_from_actual(x, v, side)
                if valid.item():
                    q[ix] = qhat[0].numpy(); dq[ix] = vhat[0].numpy()
                else:
                    self.invalid_observations += 1
        return q, dq

    def target(self, action):
        with torch.inference_mode():
            raw = self.transform.default[None, :] + .5 * torch.tensor(action, dtype=torch.float32).reshape(1, -1)
            next_target = self.transform.transition(raw, self.previous)
            self.previous = next_target.clone()
            return next_target[0].numpy().astype(float)

    def ankle_torques(self, q, dq, target, feedforward=None, motor_currents=None):
        result = {}
        with torch.inference_mode():
            for side, ix in self.ids.items():
                x = torch.tensor(q[ix], dtype=torch.float32).reshape(1, 2)
                v = torch.tensor(dq[ix], dtype=torch.float32).reshape(1, 2)
                goal = torch.tensor(target[ix], dtype=torch.float32).reshape(1, 2)
                kp = torch.full_like(x, self.gain['kp_A_per_rad'])
                kd = torch.full_like(x, self.gain['kd_A_per_rad_s'])
                motor, jac, geom_ok = self.models[side].evaluate(x)
                wanted, _, target_ok = self.tables[side].evaluate(goal)
                target_ok &= ((goal >= self.tables[side].lower) & (goal <= self.tables[side].upper)).all(-1)
                valid = geom_ok & target_ok & torch.isfinite(x).all(-1) & torch.isfinite(v).all(-1) & torch.isfinite(goal).all(-1)
                if bool(valid.all()):
                    mv = (jac @ v[..., None]).squeeze(-1)
                    kt = self.gain['Kt_Nm_per_A']
                    motor_tau = kt * (kp * (wanted - motor) - kd * mv)
                    if feedforward is not None and np.any(feedforward[ix]):
                        if bool((torch.linalg.det(jac).abs() > 1.e-5).all()):
                            ff = torch.as_tensor(feedforward[ix], dtype=x.dtype).reshape(1, 2, 1)
                            motor_tau += torch.linalg.solve(jac.transpose(-1, -2), ff).squeeze(-1)
                        else:
                            self.invalid_motor += 1
                    limit = kt * self.gain['current_limit_A']
                    applied_motor_tau = motor_tau.clamp(-limit, limit)
                    if motor_currents is not None:
                        motor_currents[side] = np.stack(
                            ((motor_tau / kt)[0].numpy(), (applied_motor_tau / kt)[0].numpy())
                        )
                    motor_tau = applied_motor_tau
                    tau = torch.nan_to_num((jac.transpose(-1, -2) @ motor_tau[..., None]).squeeze(-1))
                else:
                    tau, valid, _ = motor_pd_candidate(self.tables[side], side, x, v, goal, kp, kd,
                        self.gain['Kt_Nm_per_A'], self.gain['current_limit_A'], model=self.models[side])
                self.invalid_motor += int(not valid.item())
                result[side] = tau[0].numpy().astype(float)
        return result
