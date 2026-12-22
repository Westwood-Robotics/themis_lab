"""Finite, measured force pulses for MuJoCo. Velocity kicks remain a separate test."""
import numpy as np

DIRECTIONS = {'forward': (1., 0.), 'backward': (-1., 0.), 'left': (0., 1.), 'right': (0., -1.)}


class ForcePulse:
    def __init__(self):
        self.events = []
        self.current = None

    def start(self, time_s, force_n, duration_s, direction, yaw_rotation):
        if force_n <= 0 or duration_s <= 0 or not np.isfinite([time_s, force_n, duration_s]).all():
            raise ValueError('Force and duration must be finite and positive')
        if direction not in DIRECTIONS:
            raise ValueError('Unknown force direction')
        vector = np.array([*DIRECTIONS[direction], 0.]) * force_n
        event = dict(time_s=float(time_s), force_N=float(force_n), duration_s=float(duration_s),
                     direction=direction, frame='heading at pulse start; vector held fixed in world',
                     force_world_N=(np.asarray(yaw_rotation) @ vector).tolist(),
                     nominal_impulse_Ns=float(force_n*duration_s), applied_impulse_Ns=0., fell=False)
        self.events.append(event)
        self.current = event

    def force(self, time_s, dt):
        """Average force for this integration step, including the final fractional step."""
        if dt <= 0:
            raise ValueError('dt must be positive')
        if self.current is None:
            return np.zeros(3)
        end = self.current['time_s'] + self.current['duration_s']
        overlap = max(0., min(time_s + dt, end) - max(time_s, self.current['time_s']))
        value = np.array(self.current['force_world_N']) * min(overlap/dt, 1.)
        self.current['applied_impulse_Ns'] += float(np.linalg.norm(value)*dt)
        if time_s + dt >= end - 1e-10:
            self.current = None
        return value

    def cancel(self):
        if self.current is not None:
            self.current['cancelled'] = True
        self.current = None

    def describe(self, current_force):
        magnitude = np.linalg.norm(current_force)
        if not self.events:
            return f'External force at BASE_LINK: {magnitude:.1f} N | no pulse yet'
        event = self.events[-1]
        return (f'Applied external force: {magnitude:.1f} N\n'
                f'Last pulse: {event["direction"]} {event["force_N"]:.0f} N x '
                f'{event["duration_s"]:.2f} s | impulse {event["applied_impulse_Ns"]:.1f} N s')
