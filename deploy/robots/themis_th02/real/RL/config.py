"""Operator settings in config.json; model-specific guards travel beside the ONNX."""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
SETTINGS = json.loads((HERE / 'config.json').read_text(encoding='utf8'))
CONTRACT = 'themis-th02-s9-490-v1'


def model_files():
    value = Path(SETTINGS['policy_path'])
    path = (HERE / value).resolve()
    if value.is_absolute() or not path.is_relative_to(HERE) or path.suffix != '.onnx':
        raise ValueError('policy_path must be an ONNX path relative to RL/')
    meta = json.loads(path.with_suffix('.json').read_text(encoding='utf8'))
    if meta.get('contract') != CONTRACT:
        raise ValueError('Model observation/action/actuator contract differs from this controller')
    return path, meta


def load_profile():
    _, metadata = model_files()
    prof = dict(SETTINGS)
    if prof['name'] != 'test':
        raise ValueError('This reviewed runtime uses the test profile')
    for key in ('gain_scale', 'stale_timeout_s', 'max_tilt_deg',
                'max_tracking_error_rad', 'max_ankle_pitch_error_rad',
                'max_target_rate_rad_s', 'command_timeout_s', 'gamepad_arming_timeout_s',
                'arm_prepare_rate_rad_s', 'takeover_target_blend_s', 'hold_torque_bridge_s',
                'ankle_motor_kp_A_per_rad', 'ankle_motor_kd_A_s_per_rad'):
        v = prof[key]
        if isinstance(v,bool) or not isinstance(v,(float,int)) or not math.isfinite(v) or v <= 0:
            raise ValueError(f'config.json: invalid positive number {key}')
    for key in ('max_command','command_accel_limits'):
        v = prof[key]
        if len(v) != 3 or any(isinstance(x,bool) or not isinstance(x,(float,int)) or not math.isfinite(x) or x <= 0 for x in v):
            raise ValueError(f'config.json: {key} needs three positive finite values')
    if prof['normal_stop'] not in ('hold','damp') or prof['fault_stop'] not in ('hold','damp'):
        raise ValueError('Invalid stop mode')
    if not 0 <= prof['knee_target_margin_rad'] <= .3:
        raise ValueError('Invalid knee target margin')
    prof['joint_speed_guard_rad_s'] = metadata['joint_speed_guard_rad_s']
    from datetime import datetime
    prof['log_dir'] = str(HERE / 'logs' / datetime.now().strftime('%Y-%m-%d'))
    return prof
