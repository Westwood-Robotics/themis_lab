"""Offline v3.1-R policy arithmetic. No robot, shared memory, or command writes."""
import json
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / 'assets/robot.json').read_text(encoding='utf8'))
JOINTS = CFG['isaac_joints']
DEFAULT = np.asarray([CFG['default_q'][name] for name in JOINTS], dtype=np.float32)
LOWER = np.asarray([CFG['lower'][name] for name in JOINTS], dtype=np.float32)
UPPER = np.asarray([CFG['upper'][name] for name in JOINTS], dtype=np.float32)
KNEES = [JOINTS.index('KNEE_PITCH_' + side) for side in 'LR']
HEAD = [JOINTS.index('HEAD_YAW'), JOINTS.index('HEAD_PITCH')]
ANKLES = [[JOINTS.index('ANKLE_PITCH_' + side), JOINTS.index('ANKLE_ROLL_' + side)] for side in 'LR']
SUPPORT_JOINTS = [JOINTS.index(f'{joint}_{side}')
                  for joint in ('HIP_PITCH', 'KNEE_PITCH', 'ANKLE_PITCH') for side in 'LR']
SUPPORT_DECAY_S = 2.
SUPPORT_MAX_FRACTION = .25
SUPPORT_REFERENCE_LIMIT_NM = 30.
UPPER[KNEES] = -.15
TABLES = [json.loads((HERE / 'assets' / ('ankle_diamond_' + side + '.json')).read_text(encoding='utf8')) for side in 'LR']


def finite_vector(x, n, name):
    x = np.asarray(x, dtype=np.float32)
    if x.shape != (n,) or not np.isfinite(x).all():
        raise ValueError(f'{name} must contain {n} finite values')
    return x


def handoff_support(holding_torque, elapsed_s, fraction):
    """Temporary shared-command feedforward in joint N路m, using the v3.1 decay."""
    feedforward = np.zeros(len(JOINTS))
    if fraction and elapsed_s < SUPPORT_DECAY_S:
        holding = finite_vector(holding_torque, len(JOINTS), 'HOLD torque')
        weight = fraction * max(0., 1. - max(0., elapsed_s) / SUPPORT_DECAY_S)
        cap = SUPPORT_REFERENCE_LIMIT_NM
        feedforward[SUPPORT_JOINTS] = weight * np.clip(holding[SUPPORT_JOINTS], -cap, cap)
    return feedforward


class ObservationBuilder:
    """5 frames per term, oldest first; output is 490 floats in Isaac joint order."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.history = None
        self.phase = 0.0
        self.action = np.zeros(28, dtype=np.float32)

    def __call__(self, gyro, R, command, q, dq):
        gyro = finite_vector(gyro, 3, 'gyro')
        command = finite_vector(command, 3, 'command')
        q, dq = finite_vector(q, 28, 'q'), finite_vector(dq, 28, 'dq')
        R = np.asarray(R, dtype=np.float64)
        if R.shape != (3, 3) or not np.isfinite(R).all():
            raise ValueError('rotation must be a finite 3x3 matrix')
        if self.history is not None and not (np.linalg.norm(command[:2]) < .02 and abs(command[2]) < .04):
            self.phase = (self.phase + .02 / .8) % 1.0
        yaw = np.arctan2(R[1, 0], R[0, 0])
        c, s = np.cos(-yaw), np.sin(-yaw)
        rot = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]]) @ R
        angle = 2 * np.pi * self.phase
        terms = [gyro, np.r_[rot[:, 0], rot[:, 2]], command, q, dq,
                 finite_vector(self.action, 28, 'previous action'), np.array([np.sin(angle), np.cos(angle)])]
        if self.history is None:
            self.history = [deque([term.copy() for _ in range(5)], maxlen=5) for term in terms]
        else:
            for history, term in zip(self.history, terms):
                history.append(term.copy())
        result = np.concatenate([np.concatenate(tuple(h)) for h in self.history]).astype(np.float32)
        if result.shape != (490,):
            raise RuntimeError('unexpected observation dimension')
        return result


def training_target(action, previous):
    """Reproduce the viewer's joint target transform; not a command to physical motors."""
    action = finite_vector(action, 28, 'action')
    previous = finite_vector(previous, 28, 'previous target')
    raw = DEFAULT + np.float32(.5) * action
    goal = np.clip(raw, LOWER, UPPER)
    target = previous + np.clip(goal - previous, -.5, .5)
    for (pitch, roll), table in zip(ANKLES, TABLES):
        target[pitch] = np.clip(target[pitch], -.945, .955)
        width = max(float(np.interp(target[pitch], table['pitch'], table['roll_half'])) - .03, 0.)
        target[roll] = np.clip(target[roll], -width, width)
    target[HEAD] = 0.
    return raw, target


def infer(session, obs):
    obs = finite_vector(obs, 490, 'observation')
    output = session.run(None, {session.get_inputs()[0].name: obs[None]})[0]
    return finite_vector(output[0], 28, 'actor output')
