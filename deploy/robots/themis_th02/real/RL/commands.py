"""Joystick mapping, command limits, stale-command handling and authorization."""
STAND = 'STAND'
WALK = 'WALK'
from .config import SETTINGS
MAX_COMMAND = tuple(SETTINGS['max_command'])
FORWARD_DEADZONE = 0.2
LATERAL_DEADZONE = 0.4
COMMAND_TIMEOUT_S = SETTINGS['command_timeout_s']
FILTER_COEFFICIENT = None

# Authorization grace is separate from stale nonzero command expiry.
GAMEPAD_ARMING_TIMEOUT_S = SETTINGS['gamepad_arming_timeout_s']

"""Source-neutral command envelopes; no hardware or shared-memory access."""
import math
import numpy as np

def deadzone(value, width):
    x = float(value)
    if not math.isfinite(x): raise ValueError('non-finite axis')
    x = max(-1., min(1., x))
    return math.copysign(max(0., abs(x) - width) / (1. - width), x)

class RLCommandManager:
    def __init__(self):
        self.mode = STAND
        self.prev_walk = self.prev_stand = False
        self.seq = 0
        self.keyboard = np.zeros(3)
        self.last_key = None

    def update(self, source, data, timestamp):
        now = float(timestamp)
        if not math.isfinite(now): raise ValueError('invalid timestamp')
        vel = np.zeros(3)
        if source == 'gamepad':
            keys = ('connection', 'WALK', 'STAND', 'LY', 'LX', 'LSZ', 'RSZ')
            if any(k not in data or not math.isfinite(float(data[k])) for k in keys):
                raise ValueError('invalid gamepad state')
            if float(data['connection']) >= .5:
                walk, stand = float(data['WALK']) > .5, float(data['STAND']) > .5
                sw, ss = walk and not self.prev_walk, stand and not self.prev_stand
                self.prev_walk, self.prev_stand = walk, stand
                if ss: self.mode = STAND
                elif sw: self.mode = WALK
                if self.mode == WALK:
                    left = np.clip(float(data['LSZ']), 0, 1)
                    right = np.clip(float(data['RSZ']), 0, 1)
                    vel = np.array([deadzone(data['LY'], FORWARD_DEADZONE),
                                    deadzone(-data['LX'], LATERAL_DEADZONE),
                                    left if left > 0 else -right]) * MAX_COMMAND
            else:
                self.prev_walk = self.prev_stand = False
        elif source == 'keyboard':
            keys = data.get('keys', [])
            if 'x' in keys or ' ' in keys:
                self.mode = STAND; self.keyboard[:] = 0.
            elif '2' in keys:
                self.mode = WALK
            if self.mode == WALK:
                axes = {'w': (0,1), 's': (0,-1), 'a': (1,1), 'd': (1,-1), 'q': (2,1), 'e': (2,-1)}
                for key in keys:
                    if key in axes:
                        i, sign = axes[key]; self.keyboard[i] = sign * MAX_COMMAND[i]; self.last_key = now
                if self.last_key is None or now - self.last_key > COMMAND_TIMEOUT_S: self.keyboard[:] = 0.
                vel = self.keyboard.copy()
        else:
            raise ValueError('unsupported source')
        self.seq += 1
        return {'mode_request': self.mode, 'vx': float(vel[0]), 'vy': float(vel[1]), 'wz': float(vel[2]),
                'seq': self.seq, 'timestamp': now, 'source': source}

def consume(message, now):
    """Timeout detects producer envelopes, not freshness of vendor shared memory."""
    stamp = float(message['timestamp'])
    age = float(now) - stamp
    if not math.isfinite(age) or age < 0 or age > COMMAND_TIMEOUT_S:
        return np.zeros(3), True
    v = np.asarray([message['vx'], message['vy'], message['wz']], dtype=float)
    if not np.isfinite(v).all(): raise ValueError('invalid command')
    return np.clip(v, -np.asarray(MAX_COMMAND), np.asarray(MAX_COMMAND)), False
'''Keep gamepad authorization separate from the freshness of motion commands.'''
import math
import struct
import time

import numpy as np



class GamepadWalk:
    def __init__(self, provider='udpm://239.255.76.67:7667?ttl=1'):
        import lcm
        from Library.THEMIS_GAMEPAD.GamepadData import GamepadData

        self._decode = GamepadData.decode
        self._bus = lcm.LCM(provider)
        self._subscription = self._bus.subscribe('GAMEPAD_DATA', self._receive)
        self._subscription.set_queue_capacity(1)
        self._pad = None
        self._received = None
        self._manager = RLCommandManager()
        self._neutral_seen = False
        self.timeout = COMMAND_TIMEOUT_S
        self.arming_timeout = GAMEPAD_ARMING_TIMEOUT_S

    @property
    def enabled(self):
        return self._manager.mode == WALK

    @property
    def packet_age_s(self):
        return None if self._received is None else max(0., time.monotonic() - self._received)

    @property
    def command_stale(self):
        age = self.packet_age_s
        return age is None or age > self.timeout

    def _disarm(self):
        self._neutral_seen = False
        self._manager.mode = STAND

    def _receive(self, channel, payload):
        try:
            packet = self._decode(payload)
        except (ValueError, struct.error):
            return
        axes = {'LY': packet.LY, 'LX': packet.LX, 'LSZ': packet.L2, 'RSZ': packet.R2}
        if not all(math.isfinite(axis) for axis in axes.values()):
            return
        self._pad = {'connection': 1., 'WALK': packet.WALK, 'STAND': packet.STAND, **axes}
        self._received = time.monotonic()

    def read(self, takeover_complete):
        # A long disconnection still requires a fresh centered WALK request,
        # including when a read is delayed until after the link returns.
        age_before = self.packet_age_s
        if age_before is not None and age_before > self.arming_timeout:
            self._disarm()

        # Consume pending input before deciding whether its command is stale.
        # The bounded drain avoids using an older queued state this cycle.
        for _ in range(32):
            if not self._bus.handle_timeout(0):
                break
        age = self.packet_age_s
        if not takeover_complete:
            self._disarm()
            return None if self.command_stale else self._pad, np.zeros(3)
        if age is None or age > self.arming_timeout:
            self._disarm()
            return None, np.zeros(3)
        if age > self.timeout:
            # Stop stale motion promptly, but do not revoke authorization after
            # merely 0.5 s of centered/unchanging input. Fresh input can resume
            # control during the 20 s authorization grace period.
            return None, np.zeros(3)

        pad = self._pad
        if pad['STAND']:
            self._disarm()
            return pad, np.zeros(3)
        if not self.enabled:
            centered = (abs(pad['LX']) <= .10 and abs(pad['LY']) <= .10
                        and pad['LSZ'] <= .05 and pad['RSZ'] <= .05)
            if not centered:
                self._neutral_seen = False
            elif not pad['WALK']:
                self._neutral_seen = True
                self._manager.prev_walk = False
            elif self._neutral_seen:
                self._manager.update('gamepad', pad, self._received)

        if not self.enabled:
            return pad, np.zeros(3)
        message = self._manager.update('gamepad', pad, self._received)
        command, expired = consume(message, time.monotonic())
        return pad, np.zeros(3) if expired else command
