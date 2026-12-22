"""Motor gains: joint Kp/Kd divided by hardware Kt; ankle gains are per motor.

Non-ankle gains: assets/robot.json, in Nm/rad and Nm*s/rad.
Ankle motor gains: config.json, in A/rad and A*s/rad.
Kt is read from the robot's Setting/Macros/bear_macros.py; the fallback is only
for offline inspection. Head gains retain the existing manufacturer cap.
"""
import numpy as np

from .joints import CONFIG, JOINTS
from .config import SETTINGS

# Fallback = vendor Setting/Macros/bear_macros.py (snapshot 2026-10-27), used off the robot.
KT_FALLBACK = {
    'HIP_YAW': 2.62 * .9, 'HIP_ROLL': 2.62 * .9, 'HIP_PITCH': 2.86 * .9, 'KNEE': 2.86 * .9,
    'ANKLE_IN': 1.34 * .9, 'ANKLE_OUT': 1.34 * .9, 'SHOULDER_PITCH': 1.12 * .9,
    'SHOULDER_ROLL': 1.34 * .9, 'SHOULDER_YAW': 1.34 * .9, 'ELBOW_PITCH': 1.34 * .9,
    'ELBOW_YAW': 1.34 * .9, 'WRIST_PITCH': 1.34 * .9, 'WRIST_YAW': 1.34 * .9,
    'HEAD_YAW': .35 * .9, 'HEAD_PITCH': .35 * .9}
# Vendor FORCE_PID kp (= POSITION_PID) used by MPC; RL gains must stay below them.
KP_VENDOR = {'HIP_YAW': 300, 'HIP_ROLL': 300, 'HIP_PITCH': 400, 'KNEE': 400, 'ANKLE_IN': 300,
             'ANKLE_OUT': 300, 'HEAD_YAW': 30, 'HEAD_PITCH': 30}


def motor_name(joint):
    """Isaac joint name -> BEAR macro stem, e.g. KNEE_PITCH_L -> KNEE, ANKLE_ROLL_R -> ANKLE_OUT."""
    stem = joint[:-2] if joint[-2:] in ('_L', '_R') else joint
    return {'KNEE_PITCH': 'KNEE', 'ANKLE_PITCH': 'ANKLE_IN', 'ANKLE_ROLL': 'ANKLE_OUT'}.get(stem, stem)


def torque_constants():
    """Kt per joint from the vendor macros when running inside ~/THEMIS/THEMIS, else the fallback."""
    try:
        from Setting.Macros import bear_macros as bm
        kt = {}
        for joint in JOINTS:
            side = joint[-1] if joint[-2:] in ('_L', '_R') else ''
            name = 'BEAR_' + motor_name(joint) + ('_' + side if side else '')
            kt[joint] = float(bm.BEAR[bm.BEAR_TORQUE_CONSTANT][getattr(bm, name)])
        return np.array([kt[j] for j in JOINTS]), 'vendor Setting/Macros/bear_macros.py'
    except ImportError:  # off the robot (no vendor tree): reviewed fallback table
        from pathlib import Path
        if Path('Setting/Macros/bear_macros.py').exists():
            raise  # on the robot the vendor Kt must load; never fall back silently
        return np.array([KT_FALLBACK[motor_name(j)] for j in JOINTS]), 'fallback table (2026-10-27 snapshot)'


# 17049 uses motor-space ankle gains directly; never apply the V31 lever conversion.
def motor_gains(scale=1.0, leg_divisor=None):
    if scale != 1.0 or leg_divisor is not None:
        raise ValueError('Gain scale must remain 1.0; edit a reviewed robot gain configuration instead')
    kt, source = torque_constants()
    kp, kd = convert_joint_gains(JOINTS, dict(zip(JOINTS, kt)))
    for i, joint in enumerate(JOINTS):
        limit = KP_VENDOR.get(motor_name(joint), 200)
        if joint.startswith('HEAD') and kp[i] > limit:
            kd[i] *= limit / kp[i]
            kp[i] = limit
        if kp[i] > limit:
            raise ValueError(f'{joint}: requested motor kp {kp[i]:.3f} exceeds {limit}')
    return kp, kd, kt, source


def table(scale=1.0, leg_divisor=None):
    kp, kd, kt, source = motor_gains(scale, leg_divisor)
    rows = ['Motor gains; Kt: ' + source, 'Head gains may be capped to vendor limit.', f"Parallel ankle per-motor kp={SETTINGS['ankle_motor_kp_A_per_rad']}, kd={SETTINGS['ankle_motor_kd_A_s_per_rad']}."]
    rows += [f'{j:18} Kt={kt[i]:7.3f} motor_kp={kp[i]:8.3f} motor_kd={kd[i]:8.3f}' for i,j in enumerate(JOINTS)]
    return '\n'.join(rows)

def convert_joint_gains(joints, kt):
    """Convert non-ankle joint PD gains using caller-supplied hardware Kt.

    Ankle entries represent the two motor gains, not independent pitch/roll PD.
    Firmware gain units and the mapping of those two entries must be verified
    against the running driver before these values are used for control.
    """
    if len(joints) != 28 or len(set(joints)) != 28:
        raise ValueError('expected 28 unique joints')
    kp, kd = np.zeros(28), np.zeros(28)
    for i, name in enumerate(joints):
        if name.startswith('ANKLE_'):
            kp[i], kd[i] = SETTINGS['ankle_motor_kp_A_per_rad'], SETTINGS['ankle_motor_kd_A_s_per_rad']
            continue
        p, d = CONFIG['kp'][name], CONFIG['kd'][name]
        value = float(kt[name])
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f'invalid torque constant for {name}')
        kp[i], kd[i] = p / value, d / value
    return kp, kd

if __name__ == '__main__':
    print(table())
