"""Selected existing AOS segments only. Never create/reset/unlink memory or open serial.

Maps only the reviewed 0.4.0 segments using the verified shared_schema.json.
Writes the same command fields as the audited vendor wbc functions. Importing the
vendor memory_manager connects every segment and unconditionally releases its
semaphore, so this candidate intentionally does not import it.

Observe uses OS read-only mappings. Locks are acquired/released once per access,
without the vendor connect_segment() unconditional release. Vendor clients can
still invalidate semaphore exclusivity; this adapter cannot arbitrate those clients.
"""
import json
import mmap
import time
from pathlib import Path

import os

import numpy as np

from .joints import CHAIN_IDX, JOINTS

HERE = Path(__file__).resolve().parent
SCHEMA = json.loads((HERE / 'assets/shared_schema.json').read_text())['segments']
PREFIX = {1: 'RIGHT_LEG', -1: 'LEFT_LEG', 2: 'RIGHT_ARM', -2: 'LEFT_ARM', 0: 'HEAD'}
REQUIRED = ['bear_right_leg', 'bear_left_leg', 'bear_right_arm', 'bear_left_arm', 'bear_head', 'sense']
CONFLICTS = ['simulation', 'control', 'locomotion_manager', 'locomotion_planner', 'manipulation', 'command', 'posture', 'auxiliary']


class Segment:
    def __init__(self, name, writable=False, prefix='THEMIS'):
        import posix_ipc
        self.name, self.writable = name, writable
        self.fields, offset = {}, 0
        for field in SCHEMA[name]:
            count = int(np.prod(field['shape']))
            self.fields[field['name']] = (offset, count, tuple(field['shape']))
            offset += count
        self.size = offset * 8
        memory = posix_ipc.SharedMemory('/' + prefix + '_' + name + '_mem', read_only=not writable)
        try:
            if memory.size != self.size:
                raise ValueError(f'{name}: memory size differs from reviewed schema')
            self.mapping = mmap.mmap(memory.fd, self.size, access=mmap.ACCESS_WRITE if writable else mmap.ACCESS_READ)
        finally:
            memory.close_fd()
        try:
            self.lock = posix_ipc.Semaphore('/' + prefix + '_' + name + '_lock')
        except Exception:
            self.mapping.close()
            raise

    def get(self, timeout=.02):
        self.lock.acquire(timeout=timeout)
        try:
            array = np.frombuffer(self.mapping[:], dtype=np.float64)
            return {key: array[i:i+n].reshape(shape).copy() for key, (i, n, shape) in self.fields.items()}
        finally:
            self.lock.release()

    def set(self, changes):
        if not self.writable:
            raise PermissionError('Read-only segment')
        # Validate the entire update before touching shared memory.
        values = {}
        for key, value in changes.items():
            i, n, shape = self.fields[key]
            value = np.asarray(value, dtype=np.float64)
            if value.size != n or not np.isfinite(value).all():
                raise ValueError(f'Invalid {self.name}.{key}')
            values[key] = value.reshape(shape)
        self.lock.acquire(timeout=.02)
        try:
            raw = np.frombuffer(self.mapping[:], dtype=np.float64).copy()
            for key, value in values.items():
                i, n, _ = self.fields[key]
                raw[i:i+n] = value.ravel()
            self.mapping[:] = raw.tobytes()
        finally:
            self.lock.release()

    def close(self):
        self.mapping.close()
        self.lock.close()


def segment(name, writable=False):
    """Open one existing segment without importing the vendor memory manager."""
    if os.environ.get('THEMIS_RL_API', 'direct') != 'direct':
        raise ValueError('Only the reviewed direct shared-memory adapter is supported')
    return Segment(name, writable)


class Robot:
    def __init__(self, writable=False, gamepad=False, prefix='THEMIS', leg_diagnostics=False):
        self.segments, self.writable = {}, writable
        self.write_attempted = False
        self.api = os.environ.get('THEMIS_RL_API', 'direct')
        self.wbc = None
        names = ['THREAD_STATE', 'SENSE_STATE'] + [p + '_JOINT_STATE' for p in PREFIX.values()]
        if gamepad:
            names.append('GAMEPAD_STATE')
        if self.api != 'direct':
            raise ValueError(f'Only the reviewed direct adapter is supported, not {self.api}')
        if writable:
            names += [p + '_JOINT_COMMAND' for p in PREFIX.values()]
        if leg_diagnostics:
            names += [side + '_BEAR_STATE' for side in ('RIGHT_LEG', 'LEFT_LEG', 'RIGHT_ARM', 'LEFT_ARM')]
        try:
            for name in names:
                self.segments[name] = Segment(name, writable and name.endswith('_JOINT_COMMAND'), prefix)
        except Exception:
            self.close()
            raise

    def threads(self):
        state = {k: int(v[0]) for k, v in self.segments['THREAD_STATE'].get().items() if k != 'timestamp'}
        self.last_thread_states = state
        return state

    def check_threads(self, require_io=True):
        state = self.threads()
        conflicts = [k for k in CONFLICTS if k not in state or state[k] != 0]
        missing = [k for k in REQUIRED if state.get(k, 0) != 1] if require_io else []
        if conflicts or missing:
            raise RuntimeError(f'Conflicting threads {conflicts}; missing IO {missing}; '
                               f'states { {k: state.get(k) for k in conflicts + missing} }')

    def read(self):
        q, dq, tau = (np.zeros(28) for _ in range(3))
        timestamps, read_times = {}, {}
        for chain, prefix in PREFIX.items():
            start = time.monotonic_ns()
            state = self.segments[prefix + '_JOINT_STATE'].get()
            read_times[prefix] = [start, time.monotonic_ns()]
            q[CHAIN_IDX[chain]], dq[CHAIN_IDX[chain]], tau[CHAIN_IDX[chain]] = [state[k] for k in ('joint_positions', 'joint_velocities', 'joint_torques')]
            timestamps[prefix] = float(state['timestamp'][0])
        start = time.monotonic_ns()
        sense = self.segments['SENSE_STATE'].get()
        read_times['SENSE'] = [start, time.monotonic_ns()]
        timestamps['SENSE'] = float(sense['timestamp'][0])
        self.last_imu_state = sense
        self.last_read_intervals_ns = read_times
        return q, dq, tau, sense['imu_angular_rate'], sense['imu_rotation_matrix'], timestamps

    def read_leg_motor_feedback(self):
        """Read all four existing BEAR feedback segments without waiting; retain the legacy legs-only return. Head current has no segment in this schema."""
        from posix_ipc import BusyError

        feedback = {}
        for side in ('RIGHT_LEG', 'LEFT_LEG', 'RIGHT_ARM', 'LEFT_ARM'):
            segment = self.segments[side + '_BEAR_STATE']
            start = time.monotonic_ns()
            try:
                state = segment.get(timeout=0)
            except BusyError:
                feedback[side] = None
                continue
            feedback[side] = {
                'read_interval_monotonic_ns': [start, time.monotonic_ns()],
                'producer_timestamp': float(state['timestamp'][0]),
                'position_rad': state['bear_positions'],
                'velocity_rad_s': state['bear_velocities'],
                'current_A': state['bear_currents'],
                'temperature_C': state['bear_temperatures'],
                'voltage_V': state['bear_voltages'],
                'driver_errors': state['bear_errors'],
            }
        self.last_motor_feedback = feedback
        return {side: feedback[side] for side in ('RIGHT_LEG', 'LEFT_LEG')}

    def send_positions(self, chains, target):
        """Update goal positions only; leaves each chain's vendor mode and gains unchanged."""
        if not self.writable:
            raise PermissionError('Observe mode cannot issue commands')
        self.last_send_current = None
        self.last_send_completed = []
        self.check_threads()
        target = np.asarray(target)
        if target.shape != (len(JOINTS),) or not np.isfinite(target).all():
            raise ValueError('Invalid full-body target')
        for chain in chains:
            prefix = PREFIX[chain]
            self.write_attempted = True
            self.last_send_current = prefix
            self.segments[prefix + '_JOINT_COMMAND'].set({'goal_joint_positions': target[CHAIN_IDX[chain]]})
            self.last_send_completed.append(prefix)
        self.last_send_current = None

    def send(self, target, kp, kd, feedforward=None):
        if not self.writable:
            raise PermissionError('Observe mode cannot issue commands')
        self.last_send_current = None

        self.last_send_completed = []
        self.last_send_intervals_ns = {}
        self.check_threads()
        target = np.asarray(target)
        kp, kd = np.asarray(kp), np.asarray(kd)
        feedforward = np.zeros(len(JOINTS)) if feedforward is None else np.asarray(feedforward)
        if any(v.shape != (len(JOINTS),) or not np.isfinite(v).all() for v in (target, kp, kd, feedforward)) or np.any(kp < 0) or np.any(kd < 0):
            raise ValueError('Invalid full-body target or gains')
        for chain, prefix in PREFIX.items():
            idx = CHAIN_IDX[chain]
            n = len(idx)
            self.write_attempted = True
            self.last_send_current = prefix
            start = time.monotonic_ns()
            self.segments[prefix + '_JOINT_COMMAND'].set({
                'goal_joint_positions': target[idx],
                'goal_joint_velocities': np.zeros(n), 'goal_joint_torques': feedforward[idx],
                'bear_enable_statuses': np.ones(n), 'bear_operating_modes': np.full(n, 3.),
                'bear_proportional_gains': np.asarray(kp)[idx], 'bear_derivative_gains': np.asarray(kd)[idx]})
            self.last_send_intervals_ns[prefix] = [start, time.monotonic_ns()]
            self.last_send_completed.append(prefix)
        self.last_send_current = None

    def read_command_target(self):
        """Read currently shared targets before takeover, not actual motor gains."""
        target = np.zeros(len(JOINTS))
        for chain, prefix in PREFIX.items():
            target[CHAIN_IDX[chain]] = self.segments[prefix + '_JOINT_COMMAND'].get()['goal_joint_positions']
        if not np.isfinite(target).all():
            raise ValueError('Non-finite previous command target')
        return target

    def damp(self):
        if not self.writable:
            raise PermissionError('Observe mode cannot issue damping commands')
        for chain, prefix in PREFIX.items():
            n = len(self.segments[prefix + '_JOINT_COMMAND'].get()['bear_enable_statuses'])
            self.segments[prefix + '_JOINT_COMMAND'].set({'bear_enable_statuses': np.full(n, 3.)})

    def close(self):
        for segment in self.segments.values():
            if isinstance(segment, Segment):  # vendor MM objects stay owned by the vendor module
                segment.close()
        self.segments.clear()
