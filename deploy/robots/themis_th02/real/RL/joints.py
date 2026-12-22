#!usr/bin/env python
'''
Shared pieces of the RL controller: joint orders, policy loading, observation, telemetry packets.

No AOS import here, so the same file is used by Play/RL/rl_controller.py on the robot, by the
MuJoCo sim2sim script and by Play/RL/rl_scope.py on a laptop.

Joint orders
* Isaac order (CONFIG['isaac_joints']): policy observation / action order, as in training;
* chain order (CONFIG['chains'], wbc chain ids +1 right leg, -1 left leg, +2 right arm, -2 left arm,
  0 head): AOS order, also used for telemetry and plots.
Joint conventions match the reviewed software mapping; physical encoder zero, signs and
coupled ankle limits still require hardware review. This module never opens hardware.
'''

import json
import socket
import struct
import sys
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / 'assets/robot.json').read_text(encoding='utf-8'))
JOINTS = CONFIG['isaac_joints']
CHAINS = {int(k): v for k, v in CONFIG['chains'].items()}
CHAIN_ORDER = [n for c in (1, -1, 2, -2, 0) for n in CHAINS[c]]          # 28 names, AOS order
CHAIN_IDX = {c: np.array([JOINTS.index(n) for n in names]) for c, names in CHAINS.items()}
TO_CHAIN_ORDER = np.array([JOINTS.index(n) for n in CHAIN_ORDER])     # isaac array -> chain order
DEFAULT_Q = np.array([CONFIG['default_q'][n] for n in JOINTS])
KP = np.array([CONFIG['kp'][n] for n in JOINTS])
KD = np.array([CONFIG['kd'][n] for n in JOINTS])
LOWER = np.array([CONFIG['lower'][n] for n in JOINTS])
UPPER = np.array([CONFIG['upper'][n] for n in JOINTS])
ANKLES = np.array([n.startswith('ANKLE') for n in JOINTS])
# WALK-only arm target limits (rl_config arm_walk_limits); other joints keep LOWER/UPPER.
WALK_LOWER, WALK_UPPER = LOWER.copy(), UPPER.copy()
for _name, (_lo, _hi) in CONFIG.get('arm_walk_limits', {}).items():
    WALK_LOWER[JOINTS.index(_name)], WALK_UPPER[JOINTS.index(_name)] = _lo, _hi
POLICY_DT = CONFIG['policy_dt']
HISTORY = CONFIG['history']
MODES = ['DAMP', 'RAMP', 'STAND', 'WALK', 'HOLD', 'OFF', 'HANDOFF']


def root_local_rot_tan_norm(R):
    """Isaac ``root_local_rot_tan_norm`` from the base rotation R_wb: yaw removed, columns 0 and 2."""
    yaw = np.arctan2(R[1, 0], R[0, 0])
    c, s = np.cos(-yaw), np.sin(-yaw)
    local = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ R
    return np.concatenate([local[:, 0], local[:, 2]])


def tilt_deg(R):
    return float(np.degrees(np.arccos(np.clip(R[2, 2], -1.0, 1.0))))






# ---------------------------------------------------------------------------------------------------
# Telemetry: one UDP datagram per policy step, read by Play/RL/rl_scope.py (robot and MuJoCo alike).
# Layout (float32, little endian): MAGIC, t, mode, command(3), gyro(3), gravity_b(3), tilt,
#   then in chain order: q(28), dq(28), tau(28), target(28), action(28)
# ---------------------------------------------------------------------------------------------------
MAGIC = 7327.0
N = len(JOINTS)
HEADER = 1 + 1 + 1 + 3 + 3 + 3 + 1
PACKET_FLOATS = HEADER + 5 * N
SCOPE_PORT = 9871


class Telemetry:
    def __init__(self, targets):
        """targets: list of 'host:port' (or 'host', port SCOPE_PORT); empty -> disabled."""
        self.addresses = []
        for t in targets or []:
            host, _, port = t.partition(':')
            self.addresses.append((host, int(port) if port else SCOPE_PORT))
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if self.addresses else None

    def send(self, t, mode, command, gyro, R, q, dq, tau, target, action):
        """Joint arrays in Isaac order; they are sent in chain order."""
        if self.sock is None:
            return
        gravity = -np.asarray(R)[2, :]
        head = [MAGIC, t, MODES.index(mode) if isinstance(mode, str) else mode, *command, *gyro, *gravity, tilt_deg(R)]
        body = np.concatenate([np.asarray(x, float)[TO_CHAIN_ORDER] for x in (q, dq, tau, target, action)])
        data = struct.pack(f'<{PACKET_FLOATS}f', *head, *body)
        for address in self.addresses:
            try:
                self.sock.sendto(data, address)
            except OSError:
                pass  # scope not reachable: never disturb the control loop


def unpack(data):
    if len(data) != PACKET_FLOATS * 4:
        return None
    v = np.frombuffer(data, dtype='<f4')
    if v.size != PACKET_FLOATS or v[0] != MAGIC or not np.isfinite(v).all() or v[2] != int(v[2]) or not 0 <= v[2] < len(MODES):
        return None
    joints = v[HEADER:].reshape(5, N)
    return {'t': float(v[1]), 'mode': int(v[2]), 'command': v[3:6], 'gyro': v[6:9], 'gravity': v[9:12],
            'tilt': float(v[12]), 'q': joints[0], 'dq': joints[1], 'tau': joints[2], 'target': joints[3],
            'action': joints[4]}
