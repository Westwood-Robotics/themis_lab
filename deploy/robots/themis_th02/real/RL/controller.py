"""Ground takeover: read only until the operator confirms preparation.

After vendor initialization the legs stay in vendor position mode. Lower the robot until
the feet are flat and the rope is slack. ARMS moves only the arms to the policy default.
WALK hands all joints to the policy at zero velocity. Enable the stick after takeover.
To exit: rope holds the robot, press physical E-stop, then type e and Enter.
"""
import builtins
import fcntl
import os
import select
import shutil
import signal
import sys
import time
from pathlib import Path

import numpy as np

from .policy_math import ObservationBuilder, handoff_support, training_target
from .gains import motor_gains
from .joints import CHAIN_IDX, CONFIG, DEFAULT_Q, JOINTS, LOWER, UPPER, WALK_LOWER, WALK_UPPER, MODES, Telemetry, tilt_deg
from .shared_adapter import Robot
from .config import SETTINGS


ARM_CHAINS = (2, -2)
ARM_IDS = np.concatenate([CHAIN_IDX[c] for c in ARM_CHAINS])
ARM_RATE = SETTINGS['arm_prepare_rate_rad_s']
TAKEOVER_TARGET_BLEND_S = SETTINGS['takeover_target_blend_s']
TAKEOVER_REVISION = 'RL ground takeover'
MODEL_WEIGHT_N = 37.84 * 9.81  # MJCF total mass; CoP proxy only, not a measurement


def pitch_fix_matrix(deg):
    """Observation-only IMU pitch calibration: R_obs = R_reported @ Ry(deg). +deg reports more forward lean."""
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])


def pitch_deg(R):
    return float(np.degrees(np.arcsin(np.clip(-R[2, 0], -1., 1.))))
HOLD_BRIDGE_S = SETTINGS['hold_torque_bridge_s']
HOLD_BRIDGE_IDS = [JOINTS.index(f'{joint}_{side}') for joint in ('HIP_PITCH','KNEE_PITCH','ANKLE_PITCH') for side in 'LR']

def hold_bridge(holding_torque, elapsed_s):
    """Experimental offset, only for a stationary loaded start; no gain changes."""
    ff = np.zeros(len(JOINTS))
    holding_torque = np.asarray(holding_torque, dtype=float)
    if holding_torque.shape != ff.shape or not np.isfinite(holding_torque).all() or not np.isfinite(elapsed_s):
        raise ValueError('invalid captured HOLD effort')
    if 0. <= elapsed_s < HOLD_BRIDGE_S:
        u = elapsed_s / HOLD_BRIDGE_S
        ff[HOLD_BRIDGE_IDS] = (1.-u*u*(3.-2.*u)) * np.clip(holding_torque[HOLD_BRIDGE_IDS], -30., 30.)
    return ff


def takeover_target(action, previous, anchor, elapsed_s, rate):
    """Blend the sent target from the measured pose using unchanged force-mode gains."""
    _, goal = training_target(action, previous)
    alpha = min(max(elapsed_s / TAKEOVER_TARGET_BLEND_S, 0.), 1.)
    desired = anchor + alpha * (goal - anchor) if alpha < 1. else goal
    return previous + np.clip(desired - previous, -rate, rate), alpha

ANKLE_PITCH_IDS = [JOINTS.index('ANKLE_PITCH_L'), JOINTS.index('ANKLE_PITCH_R')]


_panel_height = 0


def print(*args, **kwargs):
    """Event messages stay in the scrollback; the status panel restarts below them."""
    global _panel_height
    _panel_height = 0
    builtins.print(*args, **kwargs)


def draw_panel(lines):
    """Redraw the status block in place. Lines are cut to the width so none wraps."""
    global _panel_height
    width = max(20, shutil.get_terminal_size().columns - 1)
    up = f'\033[{_panel_height}A' if _panel_height else ''
    sys.stdout.write(up + '\r\033[J' + ''.join(line[:width] + '\n' for line in lines))
    sys.stdout.flush()
    _panel_height = len(lines)


def ground_loaded(tau):
    return min(abs(tau[JOINTS.index('KNEE_PITCH_L')]), abs(tau[JOINTS.index('KNEE_PITCH_R')])) > 6.5


class Stop(Exception):
    pass


class Freshness:
    """run_bear / run_sense do not write timestamps, so detect a dead producer by frozen data: encoder and
    gyro noise change every sample. Checked per chain (5 BEAR chains) and the IMU, so one frozen chain is
    caught even while the others move. Frozen longer than `timeout` -> fault."""

    def __init__(self, timeout):
        from .joints import CHAIN_IDX
        self.timeout, self.last, self.changed, self.chains = timeout, None, {}, CHAIN_IDX

    def update(self, state, now):
        q, dq, tau, gyro, rot, _ = state
        if not all(np.isfinite(v).all() for v in (q, dq, tau, gyro, rot)):
            raise ValueError('Non-finite joint or IMU data')
        if not np.allclose(rot.T @ rot, np.eye(3), atol=.02):
            raise ValueError('Invalid IMU rotation matrix')
        current = {f'chain {c}': np.concatenate([q[i], dq[i]]) for c, i in self.chains.items()}
        current['imu'] = np.concatenate([gyro, rot.ravel()])
        for key, value in current.items():
            if self.last is None or not np.array_equal(value, self.last[key]):
                self.changed[key] = now
            elif now - self.changed[key] > self.timeout:
                raise ValueError(f'{key} data frozen for {now - self.changed[key]:.2f} s (run_bear / run_sense stopped?)')
        self.last = current


def joint_speed_guard_limits(prof, policy_version):
    """Per-policy fault thresholds; does not clamp dq or alter motor commands."""
    overrides = prof['joint_speed_guard_rad_s']
    if set(overrides) != set(JOINTS):
        raise ValueError('Per-joint speed guard must specify exactly all policy joints')
    if any(isinstance(overrides[n], bool) for n in JOINTS):
        raise ValueError('Invalid boolean joint speed guard')
    limits = np.array([float(overrides[n]) for n in JOINTS])
    if not np.isfinite(limits).all() or np.any(limits <= 0):
        raise ValueError('Joint speed guards must be positive finite rad/s')
    return limits


def run(policy, manifest, prof, control):
    if manifest.get('contract') != 'themis-th02-s9-490-v1' or prof.get('name') != 'test':
        raise PermissionError('This controller requires a reviewed TH02 policy contract and the test profile.')
    if prof.get('handoff_support_fraction') != 0.0:
        raise PermissionError('This reviewed controller requires the zero-assist test profile.')
    stand_only = prof.get('imu_zero_stand_only')
    if type(stand_only) is not bool:
        raise PermissionError('Explicit diagnostic command mode is required.')
    log_dir = Path(prof['log_dir']).expanduser()
    log_dir.mkdir(parents=True, exist_ok=True)
    owner = (log_dir.parent / 'controller.lock').open('a')
    fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)  # one RL controller at a time
    kp, kd, _, _ = motor_gains(prof['gain_scale'], prof.get('leg_gain_divisor'))
    imu_fix_deg = float(prof.get('imu_pitch_offset_deg', 0.0))
    if imu_fix_deg not in (0., .75):
        raise ValueError('Use the reviewed 0 or +0.75 deg profile only.')
    PITCH_FIX = pitch_fix_matrix(imu_fix_deg)
    SAG_IDS = [JOINTS.index(f'{j}_{s}') for s in 'LR' for j in ('HIP_PITCH', 'KNEE_PITCH', 'ANKLE_PITCH')]
    cop_hold = []
    dt = CONFIG['policy_dt']
    speed_guard_limits = joint_speed_guard_limits(prof, manifest['version'])
    print('Joint speed fault thresholds (rad/s): ' + ', '.join(
        f'{n}={v:g}' for n, v in zip(JOINTS, speed_guard_limits)), flush=True)
    upper, walk_upper = UPPER.copy(), WALK_UPPER.copy()
    if 'knee_upper_rad' in prof:  # 20261110: measured mechanical knee stop is about +0.014 rad
        for name in ('KNEE_PITCH_L', 'KNEE_PITCH_R'):
            upper[JOINTS.index(name)] = walk_upper[JOINTS.index(name)] = float(prof['knee_upper_rad'])
    for name in ('KNEE_PITCH_L', 'KNEE_PITCH_R'):
        upper[JOINTS.index(name)] -= prof['knee_target_margin_rad']
    accel = np.array(prof['command_accel_limits'])
    from .commands import MAX_COMMAND
    maximum = np.array(MAX_COMMAND)
    builder = ObservationBuilder()
    telemetry = Telemetry(CONFIG['controller'].get('scope_targets', ['127.0.0.1']))
    fresh = Freshness(prof['stale_timeout_s'])
    markers = []
    data = {k: [] for k in ('t', 'mode', 'q', 'dq', 'tau', 'gyro', 'R', 'command', 'action', 'raw_target', 'target',
                             'observation', 'imu_acceleration', 'imu_euler_angles')}
    from .process_conflicts import ConflictingControl, require_no_conflicts
    from .driver_handoff import snapshot as driver_snapshot, unchanged as verify_drivers
    robot, saved_terminal, wrote, normal, mode = None, None, False, False, 'OFF'
    diagnostics, next_log_warning, fault_context = None, 0.0, {}
    ownership_lost, next_process_check = False, 0.0
    goal, command = np.zeros(3), np.zeros(3)
    from .commands import GamepadWalk
    gamepad = GamepadWalk() if control == 'gamepad' and not stand_only else None
    first_write_pending = False
    word, arms_ready, walk_start = '', False, 0.
    arm_goal = np.clip(DEFAULT_Q, LOWER, upper)[ARM_IDS]
    arm_target, handover_tau = arm_goal.copy(), np.zeros(len(JOINTS))
    takeover_anchor = None

    def stop(signum, frame):
        raise Stop(signal.Signals(signum).name)

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    try:
        require_no_conflicts()
        if not sys.stdin.isatty():
            raise ValueError('Run in the screen window rl_controller: an operator terminal is required')
        robot = Robot(True, leg_diagnostics=True)
        robot.check_threads()
        drivers = driver_snapshot(robot.segments['THREAD_STATE'].get())
        state = robot.read()
        fresh.update(state, time.monotonic())
        q = state[0]
        target = q.copy()
        hold, ramp_from, ramp_start = q.copy(), q.copy(), 0.
        handoff_start = 0.
        ankle_roll_ids = np.array([JOINTS.index('ANKLE_ROLL_L'), JOINTS.index('ANKLE_ROLL_R')])
        from .diagnostic_log import DiagnosticLog
        from .policy import digest
        from Startup.calibration_log import session_snapshot
        source_dir = Path(__file__).resolve().parent
        source_names = ('controller.py', 'entry.py', 'config.py', 'config.json', 'policy.py', 'policy_math.py', 'commands.py', 'gains.py', 'shared_adapter.py', 'joints.py', 'diagnostic_log.py', 'assets/robot.json', 'assets/shared_schema.json')
        diagnostics = DiagnosticLog(log_dir, {
            'format_version': 2,
            'calibration_homing_offsets': session_snapshot(),
            'motor_feedback_note': 'Four BEAR chains, raw position/velocity/current/temperature/voltage/error; head current unavailable. Joint tau is separate; Kt times current is an estimate, not an independent torque sensor.', 'created_wall_time_ns': time.time_ns(),
            'created_monotonic_ns': time.monotonic_ns(), 'policy_sha256': manifest['sha256'],
            'policy_version': manifest['version'], 'policy_observation': manifest['observation'],
            'policy_action': manifest['action'], 'policy_hz': manifest['policy_hz'],
            'joint_speed_guard_rad_s': dict(zip(JOINTS, speed_guard_limits)),
            'ankle_motor_ids_in_leg_array_order': {'RIGHT_LEG': [5, 6], 'LEFT_LEG': [11, 12]},
            'ankle_motor_indices_zero_based': [4, 5],
            'gamepad_command_timeout_s': gamepad.timeout if gamepad else None,
            'gamepad_arming_timeout_s': gamepad.arming_timeout if gamepad else None,
            'profile': prof, 'control': control, 'joints': JOINTS, 'default_q': DEFAULT_Q,
            'takeover_revision': TAKEOVER_REVISION, 'takeover_target_blend_s': TAKEOVER_TARGET_BLEND_S,
            'imu_pitch_offset_deg': imu_fix_deg,
            'imu_pitch_offset_note': 'observation only: R_obs = R_reported @ Ry(offset); tilt guard and logs keep raw IMU',
            'hardware_variant': 'head present, five motor chains; robot mapping unverified',
            'kp_motor': kp, 'kd_motor': kd,
            'source_sha256': {name: digest(source_dir / name) for name in source_names},
            'sample_note': 'Source timestamps may be zero; segment reads are sequential, not synchronized. '
                           'None observation means policy not invoked. This log is not a safety monitor.'})
        print(f'Diagnostic JSONL: {diagnostics.path}', flush=True)
        require_no_conflicts()
        verify_drivers(drivers, robot.segments['THREAD_STATE'].get())
        state = robot.read()
        fresh.update(state, time.monotonic())
        q = state[0]
        target = q.copy()
        previous_target = robot.read_command_target()
        initial_state = {'q': state[0], 'dq': state[1], 'tau': state[2],
                         'leg_motor_feedback': robot.read_leg_motor_feedback(),
                         'previous_shared_target': previous_target,
                         'tracking_error': previous_target - state[0], 'note': 'pre-RAMP, sequential sensor reads'}
        diagnostics.emit({'type': 'ramp_transition_before', **initial_state})
        import termios
        import tty
        saved_terminal = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())
        t0 = next_step = time.monotonic()
        mode = 'OFF'
        first_write_pending = True
        builder.reset()
        print('READ ONLY. Feet flat, rope slack: press ENTER to prepare takeover.', flush=True)
        while True:
            now = time.monotonic()
            try:
                robot.check_threads()
            except RuntimeError as exc:
                raise ConflictingControl(f'vendor thread state changed: {exc}') from exc
            state = robot.read()
            q, dq, tau, gyro, rot, source_timestamps = state
            leg_motor_feedback = robot.read_leg_motor_feedback()
            if first_write_pending is False and wrote:
                diagnostics.emit({'type': 'ramp_transition_after', 'q': q, 'dq': dq, 'tau': tau,
                                  'leg_motor_feedback': leg_motor_feedback,
                'motor_feedback': getattr(robot, 'last_motor_feedback', {}),
                                  'tracking_error': target-q,
                                  'note': 'first subsequent sequential sensor read; not instantaneous motor response'})
                first_write_pending = None
            imu = robot.last_imu_state
            fault_context = {'mode': mode, 'host_monotonic_ns': time.monotonic_ns(),
                             'q': q, 'dq': dq, 'tau': tau, 'imu_acceleration': imu['imu_acceleration'],
                             'imu_angular_rate': gyro, 'imu_euler_angles': imu['imu_euler_angles'],
                             'imu_rotation_matrix': rot, 'source_timestamps': source_timestamps,
                             'leg_motor_feedback': leg_motor_feedback,
                'motor_feedback': getattr(robot, 'last_motor_feedback', {}),
                             'goal_command': goal, 'policy_command': command, 'observation': None}
            fresh.update(state, now)
            if tilt_deg(rot) > prof['max_tilt_deg']:
                raise ValueError(f'Tilt {tilt_deg(rot):.1f} deg > {prof["max_tilt_deg"]}')
            if mode != 'OFF':
                if not np.isfinite(dq).all():
                    raise ValueError('Non-finite joint velocity feedback')
                speed_ratio = np.abs(dq) / speed_guard_limits
                if speed_ratio.max() > 1.:
                    j = int(np.argmax(speed_ratio))
                    raise ValueError(f'{JOINTS[j]} speed {dq[j]:.1f} rad/s > {speed_guard_limits[j]:g}')
            keys = []
            while select.select([sys.stdin], [], [], 0)[0]:
                key = os.read(sys.stdin.fileno(), 1)
                if not key:
                    raise Stop('terminal closed')
                keys.append(key.decode(errors='ignore'))
            pad = None
            if gamepad is not None:
                takeover_complete = mode == 'WALK' and now - walk_start >= TAKEOVER_TARGET_BLEND_S
                pad, goal = gamepad.read(takeover_complete)
            # Operator words end with ENTER. ARMS moves arms only; WALK hands legs to the policy.
            for key in keys:
                if key not in ('\r', '\n'):
                    word += key
                    continue
                entered, word = word.strip(), ''
                # A bare ENTER advances to the next step: OFF -> ARMS, HOLD -> WALK (same checks as the words).
                if entered == '' and mode == 'OFF':
                    entered = 'ARMS'
                elif entered == '' and mode == 'HOLD':
                    entered = 'WALK'
                if entered == 'e':
                    raise Stop('C0_EXIT_CONFIRMED')
                if entered == 'ARMS' and mode == 'OFF':
                    arm_target = q[ARM_IDS].copy()
                    target = q.copy()
                    mode = 'HOLD'
                    print('Preparing takeover; legs remain under vendor position control.', flush=True)
                elif entered == 'WALK' and mode == 'HOLD':
                    if not arms_ready:
                        print('WALK refused: arms have not settled.', flush=True)
                    elif not ground_loaded(tau):
                        print('WALK refused: both knees must exceed 6.5 N*m; lower the robot further.', flush=True)
                    else:
                        require_no_conflicts()
                        verify_drivers(drivers, robot.segments['THREAD_STATE'].get())
                        if np.max(np.abs(dq[HOLD_BRIDGE_IDS])) > .05:
                            print('WALK refused: wait for stationary supported HOLD.', flush=True)
                            continue
                        target, handover_tau, walk_start = q.copy(), tau.copy(), now
                        takeover_anchor = target.copy()
                        goal[:] = 0.
                        command[:] = 0.
                        builder.reset()
                        mode = 'WALK'
                        diagnostics.emit({'type': 'walk_handoff', 't': now - t0, 'hold_tau_Nm': handover_tau,
                                          'hold_cop_proxy_cm': float(np.median(cop_hold[-50:])) if cop_hold else None,
                                          'imu_pitch_offset_deg': imu_fix_deg,
                                          'leg_motor_feedback': leg_motor_feedback,
                'motor_feedback': getattr(robot, 'last_motor_feedback', {}), 'takeover_anchor_rad': takeover_anchor,
                                          'takeover_target_blend_s': TAKEOVER_TARGET_BLEND_S})
                        print(f'{TAKEOVER_REVISION}: WALK zero velocity, {TAKEOVER_TARGET_BLEND_S:g} s target blend. ' +
                              ('Zero-speed diagnostic: joystick disabled.' if stand_only else
                               'Stick locked: after stable takeover, center inputs and press START+Y.'), flush=True)
                elif entered:
                    print(f'Ignored {entered!r} in {mode}.', flush=True)
            action, raw, observation, inference_s = np.zeros(len(JOINTS)), target.copy(), None, None
            feedforward = None
            takeover_alpha = None
            raw_before_clip = raw
            if mode == 'HOLD':
                arm_target += np.clip(arm_goal - arm_target, -ARM_RATE * dt, ARM_RATE * dt)
                target[ARM_IDS] = arm_target
                raw = target.copy()
                try:
                    robot.send_positions(ARM_CHAINS, target)
                except RuntimeError as exc:
                    raise ConflictingControl(f'arm write could not be verified: {exc}') from exc
                wrote = True
                settled = (np.array_equal(arm_target, arm_goal) and np.max(abs(q[ARM_IDS] - arm_goal)) < .15
                           and np.max(abs(dq[ARM_IDS])) < .2)
                if settled and not arms_ready:
                    print('READY. Feet flat, rope slack: press ENTER for RL zero-speed takeover.', flush=True)
                arms_ready = arms_ready or settled
            elif mode == 'WALK':
                knee_q = max(q[JOINTS.index('KNEE_PITCH_L')], q[JOINTS.index('KNEE_PITCH_R')])
                if knee_q > prof['knee_fault_position_rad']:
                    raise ValueError(f'Knee position {knee_q:.3f} rad > {prof["knee_fault_position_rad"]}: too close to hard stop')
                command += np.clip(goal - command, -accel * dt, accel * dt)
                started = time.monotonic()
                observation = builder(gyro, rot @ PITCH_FIX, command, q, dq)
                fault_context['observation'] = observation
                action = policy(observation)
                inference_s = time.monotonic() - started
                if inference_s > dt:
                    raise ValueError('Inference missed the 20 ms deadline')
                builder.action = action.copy()
                raw_before_clip = DEFAULT_Q + CONFIG['action_scale'] * action
                raw = np.clip(raw_before_clip, WALK_LOWER, walk_upper)
                limits = np.full(len(JOINTS), prof['max_tracking_error_rad'])
                limits[ANKLE_PITCH_IDS] = prof['max_ankle_pitch_error_rad']
                over = abs(q - target) / limits
                if over.max() > 1.:
                    j = int(np.argmax(over))
                    raise ValueError(f'{JOINTS[j]} tracking error {abs(q[j] - target[j]):.2f} rad > {limits[j]}')
                rate = prof['max_target_rate_rad_s'] * dt
                target, takeover_alpha = takeover_target(action, target, takeover_anchor, now - walk_start, rate)
                fault_context.update(takeover_alpha=takeover_alpha, sent_target=target)
                feedforward = hold_bridge(handover_tau, now - walk_start)
                try:
                    robot.send(target, kp, kd, feedforward)
                except RuntimeError as exc:
                    raise ConflictingControl(f'command write could not be verified: {exc}') from exc
                wrote = True
                if first_write_pending is True: first_write_pending = False
            telemetry.send(now - t0, mode, command, gyro, rot, q, dq, tau, target, action)
            accepted = diagnostics.emit({
                'type': 'sample', 'sample_seq': len(data['t']), 'dropped_before': diagnostics.dropped,
                'host_monotonic_ns': time.monotonic_ns(), 't': now-t0,
                'mode': mode, 'control': control, 'source_timestamps': source_timestamps,
                'read_intervals_monotonic_ns': robot.last_read_intervals_ns,
                'leg_motor_feedback': leg_motor_feedback,
                'motor_feedback': getattr(robot, 'last_motor_feedback', {}),
                'thread_states': getattr(robot, 'last_thread_states', {}),
                'imu_acceleration': imu['imu_acceleration'], 'imu_angular_rate': gyro,
                'imu_euler_angles': imu['imu_euler_angles'], 'imu_rotation_matrix': rot,
                'foot_contact_state': imu['foot_contact_state'], 'q': q, 'dq': dq, 'tau': tau,
                'key_events': keys, 'gamepad_state': pad,
                'gamepad_packet_age_s': gamepad.packet_age_s if gamepad else None,
                'gamepad_command_stale': gamepad.command_stale if gamepad else None, 'stick_enabled': gamepad is not None and gamepad.enabled,
                'goal_command': goal, 'policy_command': command, 'observation': observation,
                'action': action, 'raw_target_before_clip': raw_before_clip, 'raw_target': raw, 'target': target,
                'joint_feedforward_Nm': feedforward, 'takeover_alpha': takeover_alpha,
                'shared_memory_write_completed': mode != 'OFF',
                'write_completed_chains': getattr(robot, 'last_send_completed', []) if mode != 'OFF' else [],
                'command_publish_intervals_monotonic_ns': robot.last_send_intervals_ns if mode == 'WALK' else None,
                'inference_seconds': inference_s})
            if not accepted and now >= next_log_warning:
                print(f'WARNING: diagnostic record dropped; dropped={diagnostics.dropped} error={diagnostics.error}', flush=True)
                next_log_warning = now + 1.
            np_observation = observation if observation is not None else np.full(490, np.nan, dtype=np.float32)
            for key, value in zip(data, (now - t0, MODES.index(mode), q, dq, tau, gyro, rot, command, action, raw, target,
                                         np_observation, imu['imu_acceleration'], imu['imu_euler_angles'])):
                data[key].append(np.asarray(value).copy())
            if len(data['t']) % 10 == 0 or keys:
                pairs=[]
                for part in ('HIP_PITCH','KNEE_PITCH','ANKLE_PITCH'):
                    vals=[]
                    for side in 'LR':
                        j=JOINTS.index(part+'_'+side)
                        vals.append(f'{side}: tau={tau[j]:+6.1f} err={target[j]-q[j]:+.2f}')
                    pairs.append(f'{part:<12}'+ '  '.join(vals))
                stick_on = gamepad is not None and gamepad.enabled
                if mode == 'OFF':
                    hint = 'Feet flat, rope slack: ENTER to prepare takeover'
                elif mode == 'HOLD':
                    hint = 'READY: ENTER for RL takeover' if arms_ready else 'Preparing takeover; please wait'
                elif not stick_on:
                    hint = ('Zero-speed diagnostic only; joystick disabled' if stand_only else
                            'Center both inputs, release WALK, then press START+Y to enable stick')
                else:
                    hint = None
                if pad is None or pad['connection'] < .5:
                    pad_text = 'GAMEPAD: NO SIGNAL'
                else:
                    pad_text = f"GAMEPAD: connected LY={pad['LY']:+.2f} LX={pad['LX']:+.2f}"
                stick_text = 'STICK: ON' if stick_on else 'STICK: LOCKED'
                cop = -float(tau[ANKLE_PITCH_IDS].sum()) / MODEL_WEIGHT_N * 100.
                if mode == 'HOLD':
                    cop_hold.append(cop)
                sag = np.degrees(q[SAG_IDS])
                resid = [pitch_deg(rot) + imu_fix_deg - sag[0:3].sum(), pitch_deg(rot) + imu_fix_deg - sag[3:6].sum()]
                cop_line = (f'Ankle moment proxy {cop:+5.1f} cm (not measured CoP); '
                            f'IMU pitch raw {pitch_deg(rot):+.2f} deg (offset {imu_fix_deg:+.2f})  '
                            f'foot resid L/R {resid[0]:+.1f}/{resid[1]:+.1f} deg')
                panel = [f'{mode}  tilt={tilt_deg(rot):.1f} deg  cmd={np.round(command,2).tolist()}  {stick_text}', pad_text, cop_line] + pairs
                for side, ids in (('RIGHT_LEG', '5/6'), ('LEFT_LEG', '11/12')):
                    fb = leg_motor_feedback[side]
                    if fb is None:
                        panel.append(f'Ankle {ids}: no feedback this sample')
                    else:
                        temps = fb['temperature_C'][4:6]
                        currents = fb['current_A'][4:6]
                        panel.append(f'Ankle {ids}: BEAR reported {temps[0]:.1f}/{temps[1]:.1f} C, '
                                     f'{currents[0]:+.1f}/{currents[1]:+.1f} A')
                if hint:
                    panel.append('>>> ' + hint)
                if word:
                    panel.append('Typing: ' + word)
                draw_panel(panel)
            # The /proc scan takes ~15 ms: run it after this cycle's write, inside the idle time before the
            # next tick, so it no longer delays the next read/write (it caused a 35-43 ms period every 0.5 s).
            if time.monotonic() >= next_process_check:
                require_no_conflicts()
                verify_drivers(drivers, robot.segments['THREAD_STATE'].get())
                next_process_check = time.monotonic() + .5
            next_step += dt
            remaining = next_step - time.monotonic()
            if remaining < -dt:
                raise ValueError('Control loop missed its deadline')
            if remaining > 0:
                time.sleep(remaining)
    except ConflictingControl as exc:
        ownership_lost = True
        if diagnostics is not None:
            diagnostics.emit({'type': 'fault', 'kind': 'ownership', 'message': str(exc),
                              'host_monotonic_ns': time.monotonic_ns(), 'context': fault_context,
                              'write_current': getattr(robot, 'last_send_current', None),
                              'command_publish_intervals_monotonic_ns': getattr(robot, 'last_send_intervals_ns', None),
                              'write_completed_chains': getattr(robot, 'last_send_completed', [])})
        print(f'FAULT: control ownership uncertain: {exc}. No further RL command will be sent.', flush=True)
    except Stop as exc:
        normal = str(exc) == 'C0_EXIT_CONFIRMED'
        if diagnostics is not None:
            diagnostics.emit({'type': 'stop', 'message': str(exc), 'host_monotonic_ns': time.monotonic_ns()})
        print(f'Operator stop: {exc}', flush=True)
    except Exception as exc:
        if diagnostics is not None:
            diagnostics.emit({'type': 'fault', 'kind': type(exc).__name__, 'message': str(exc),
                              'host_monotonic_ns': time.monotonic_ns(), 'context': fault_context,
                              'write_current': getattr(robot, 'last_send_current', None),
                              'command_publish_intervals_monotonic_ns': getattr(robot, 'last_send_intervals_ns', None),
                              'write_completed_chains': getattr(robot, 'last_send_completed', [])})
        print(f'\033[31mFAULT: {exc}\033[0m', flush=True)
    finally:
        try:
            if robot is not None and (wrote or robot.write_attempted) and not ownership_lost and not normal:
                choice = prof['fault_stop']
                if choice == 'damp':
                    robot.damp()
                else:
                    robot.send(robot.read()[0], kp, kd)
                print(f'Stop action: {choice}. Keep rope supporting the robot and press physical E-stop; return to launcher prompt, then type e and Enter.', flush=True)
        finally:
            if saved_terminal is not None:
                import termios
                termios.tcsetattr(sys.stdin, termios.TCSADRAIN, saved_terminal)
            if robot is not None:
                robot.close()
            if diagnostics is not None:
                if not diagnostics.close():
                    print(f'WARNING: diagnostic writer did not finish: error={diagnostics.error}', flush=True)
                print(f'Diagnostic log: {diagnostics.path}; submitted={diagnostics.submitted}, '
                      f'written={diagnostics.written}, dropped={diagnostics.dropped}', flush=True)
            if data['t']:
                path = log_dir / time.strftime('rl_v31_%Y%m%d_%H%M%S.npz')
                np.savez_compressed(path, joints=JOINTS, default_q=DEFAULT_Q, kp_motor=kp, kd_motor=kd,
                                    policy_sha256=manifest['sha256'], profile=prof['name'],
                                    marker_t=np.asarray([m[0] for m in markers]),
                                    marker_label=np.asarray([m[1] for m in markers], dtype='<U16'),
                                    marker_monotonic_ns=np.asarray([m[2] for m in markers], dtype=np.int64),
                                    **{k: np.asarray(v) for k, v in data.items()})
                print('Log:', path, flush=True)
            owner.close()

    return normal
