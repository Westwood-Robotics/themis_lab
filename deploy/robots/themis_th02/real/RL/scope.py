#!usr/bin/env python
'''
Live curves of the RL controller: what the robot measures vs what the policy commands.

Receives the UDP telemetry of Play/RL/rl_controller.py (robot) or of deploy/sim2sim_mujoco.py --scope
(MuJoCo); both send the same packets (rl_common.Telemetry). Needs numpy + matplotlib only.

    # on the robot screen (rl_controller sends to 127.0.0.1 by default)
    python3 -m RL.scope
    # on a laptop: add the laptop ip to controller.scope_targets in assets/robot.json, then
    python -m RL.scope --group legs

Views (per joint, chain order):
  angle   measured q (solid) + commanded target q* = default + 0.5 action (dashed)
  error   q* - q (tracking error the motor PD has to correct)
  vel     measured dq
  torque  reported joint tau (motor current based); not an independent torque sensor
  action  raw policy output
Groups: legs (12 joints), arms (14 + head), base (command / gyro / gravity / tilt / mode).
Mouse: the radio buttons on the left. Keys: 1-5 view, g group, p pause, s save the buffer to npz.
'''

import argparse
import socket
import signal
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from .joints import CHAIN_ORDER, DEFAULT_Q, KD, KP, MODES, SCOPE_PORT, TO_CHAIN_ORDER, unpack  # noqa: E402

GROUPS = {'legs': CHAIN_ORDER[:12], 'arms': CHAIN_ORDER[12:]}
VIEWS = ['angle', 'error', 'vel', 'torque', 'action']
UNITS = {'angle': 'rad', 'error': 'rad', 'vel': 'rad/s', 'torque': 'Nm', 'action': '-'}
BASE = ['vx cmd', 'vy cmd', 'wz cmd (solid) / gyro z (dashed)', 'gravity x (solid) / y (dashed)', 'tilt deg', 'mode']
KP_CHAIN, KD_CHAIN = KP[TO_CHAIN_ORDER], KD[TO_CHAIN_ORDER]


def series(buf, view, j):
    """(solid, dashed) curves of joint j (chain index) for a view."""
    q = np.array([p['q'][j] for p in buf])
    target = np.array([p['target'][j] for p in buf])
    if view == 'angle':
        return q, target
    if view == 'error':
        return target - q, None
    if view == 'vel':
        return np.array([p['dq'][j] for p in buf]), None
    if view == 'torque':
        # Parallel ankle torque cannot be estimated with an independent-joint PD.
        # Show reported feedback only; motor-current curves are in the JSONL log review.
        return np.array([p['tau'][j] for p in buf]), None
    return np.array([p['action'][j] for p in buf]), None


def base_series(buf, k):
    if k < 2:
        return [p['command'][k] for p in buf], None
    if k == 2:
        return [p['command'][2] for p in buf], [p['gyro'][2] for p in buf]
    if k == 3:
        return [p['gravity'][0] for p in buf], [p['gravity'][1] for p in buf]
    if k == 4:
        return [p['tilt'] for p in buf], None
    return [p['mode'] for p in buf], None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--port', type=int, default=SCOPE_PORT)
    parser.add_argument('--group', choices=['legs', 'arms', 'base'], default='legs')
    parser.add_argument('--view', choices=VIEWS, default='angle')
    parser.add_argument('--window', type=float, default=10.0, help='seconds shown')
    parser.add_argument('--save_dir', default='.', help='where the s key writes scope_*.npz')
    parser.add_argument('--console', action='store_true', help='print joint table instead of opening a figure')
    parser.add_argument('--seconds', type=float, default=0, help='console duration; 0 waits until Ctrl+C')
    args = parser.parse_args()
    def finish(signum, frame):
        raise SystemExit(0)
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, finish)

    if args.console:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind(('127.0.0.1', args.port))
        sock.settimeout(.2)
        start, printed = time.monotonic(), 0.
        try:
            while not args.seconds or time.monotonic()-start < args.seconds:
                try:
                    packet = unpack(sock.recvfrom(4096)[0])
                except socket.timeout:
                    continue
                if packet is None or time.monotonic()-printed < .5:
                    continue
                printed = time.monotonic()
                print(f'\nt={packet["t"]:.3f} s mode={MODES[packet["mode"]]}; angles rad; action dimensionless', flush=True)
                print('joint                 action    raw_q*   applied_q* measured_q error')
                raw = DEFAULT_Q[TO_CHAIN_ORDER] + .5*packet['action']
                for j,name in enumerate(CHAIN_ORDER):
                    print(f'{name:21} {packet["action"][j]:+8.4f} {raw[j]:+8.4f} {packet["target"][j]:+10.4f} '
                          f'{packet["q"][j]:+10.4f} {packet["target"][j]-packet["q"][j]:+8.4f}')
                print('raw_q* applies to WALK only; applied_q* includes clipping; no commands are sent.', flush=True)
        except KeyboardInterrupt:
            pass
        finally:
            sock.close()
        return

    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.widgets import RadioButtons

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(('0.0.0.0', args.port))
    sock.setblocking(False)
    buf = deque(maxlen=int(args.window * 60))
    state = {'group': args.group, 'view': args.view, 'pause': False, 'source': '-', 'rate': 0.0,
             'count': 0, 'rate_t': time.time(), 'note': ''}

    fig = plt.figure(figsize=(15, 9))
    fig.canvas.manager.set_window_title(f'RL scope udp:{args.port}')
    status = fig.text(0.01, 0.985, 'waiting for telemetry ...', fontsize=9, va='top', family='monospace')
    group_ax = fig.add_axes([0.005, 0.70, 0.075, 0.13])
    group_ax.set_title('group', fontsize=8)
    view_ax = fig.add_axes([0.005, 0.45, 0.075, 0.20])
    view_ax.set_title('view', fontsize=8)
    group_radio = RadioButtons(group_ax, ['legs', 'arms', 'base'], active=['legs', 'arms', 'base'].index(args.group))
    view_radio = RadioButtons(view_ax, VIEWS, active=VIEWS.index(args.view))
    fig.text(0.005, 0.40, 'keys\n1-5 view\ng group\np pause\ns save npz\n  (last window,\n   before s)', fontsize=8, va='top', family='monospace')
    save_note = fig.text(0.005, 0.25, '', fontsize=8, va='top', family='monospace', color='tab:red')
    panels = []

    def build():
        for ax, *_ in panels:
            fig.delaxes(ax)
        panels.clear()
        group, view = state['group'], state['view']
        if group == 'base':
            names, cols = BASE, 1
        else:
            names, cols = GROUPS[group], 2 if group == 'legs' else 3
        rows = int(np.ceil(len(names) / cols))
        grid = fig.add_gridspec(rows, cols, left=0.12, right=0.99, top=0.95, bottom=0.04, hspace=0.45, wspace=0.12)
        for k, name in enumerate(names):
            ax = fig.add_subplot(grid[k // cols, k % cols], sharex=panels[0][0] if panels else None)
            ax.set_title(name if group == 'base' else f'{name}  [{UNITS[view]}]', fontsize=8, loc='left', pad=2)
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.3)
            solid, = ax.plot([], [], lw=1.2, color='tab:blue')
            dashed, = ax.plot([], [], lw=1.0, ls='--', color='tab:orange')
            panels.append((ax, solid, dashed, CHAIN_ORDER.index(name) if group != 'base' else k))
        if group != 'base':
            labels = {'angle': ('measured q', 'target q*'), 'torque': ('measured tau', 'PD estimate')}
            solid_label, dashed_label = labels.get(view, (view, None))
            panels[0][1].set_label(solid_label)
            if dashed_label:
                panels[0][2].set_label(dashed_label)
            panels[0][0].legend(fontsize=7, loc='upper left')
        fig.canvas.draw_idle()

    def set_group(label):
        state['group'] = label
        build()

    def set_view(label):
        state['view'] = label
        build()

    group_radio.on_clicked(set_group)
    view_radio.on_clicked(set_view)

    def save():
        if not buf:
            return
        # Saves what is already buffered: the last `--window` seconds BEFORE the key press.
        packets = [p for p in buf if p['t'] >= buf[-1]['t'] - args.window]
        keys = packets[0].keys()
        out = (Path(args.save_dir).expanduser() / time.strftime('scope_%Y%m%d_%H%M%S.npz')).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, joint_names=np.array(CHAIN_ORDER), **{k: np.array([p[k] for p in packets]) for k in keys})
        span = f't={packets[0]["t"]:.1f}..{packets[-1]["t"]:.1f}s'
        save_note.set_text(f'SAVED {len(packets)} pkts\n{span}\n{out.name}\n(full path: terminal)')
        print(f'saved {len(packets)} packets ({span}, the {args.window:.0f} s before pressing s) to {out}', flush=True)

    def on_key(event):
        if event.key in ('1', '2', '3', '4', '5'):
            view_radio.set_active(int(event.key) - 1)
        elif event.key == 'g':
            options = ['legs', 'arms', 'base']
            group_radio.set_active((options.index(state['group']) + 1) % 3)
        elif event.key == 'p':
            state['pause'] = not state['pause']
        elif event.key == 's':
            save()
    fig.canvas.mpl_connect('key_press_event', on_key)
    build()

    def update(_):
        while True:
            try:
                data, address = sock.recvfrom(4096)
            except (BlockingIOError, OSError):
                break
            packet = unpack(data)
            if packet is None:
                continue
            state['count'] += 1
            state['source'] = address[0]
            if not state['pause']:
                if buf and packet['t'] < buf[-1]['t'] - 1.0:
                    buf.clear()  # sender restarted
                buf.append(packet)
        now = time.time()
        if now - state['rate_t'] > 1.0:
            state['rate'] = state['count'] / (now - state['rate_t'])
            state['count'], state['rate_t'] = 0, now
        if not buf:
            return []
        t = np.array([p['t'] for p in buf])
        last = buf[-1]
        for ax, solid, dashed, j in panels:
            if state['group'] == 'base':
                a, b = base_series(buf, j)
            else:
                a, b = series(buf, state['view'], j)
            solid.set_data(t, a)
            if b is None:
                dashed.set_data([], [])
            else:
                dashed.set_data(t, b)
            ax.relim()
            ax.autoscale_view()
            ax.set_xlim(max(t[0], t[-1] - args.window), t[-1] + 1e-3)
        err = np.abs(last['q'] - last['target'])
        j, k = int(np.argmax(err)), int(np.argmax(np.abs(last['tau'])))
        status.set_text(
            f'from {state["source"]} {state["rate"]:.0f} pkt/s | t={last["t"]:.1f}s mode {MODES[last["mode"]]} '
            f'cmd ({last["command"][0]:+.2f}, {last["command"][1]:+.2f}, {last["command"][2]:+.2f}) '
            f'tilt {last["tilt"]:.1f} deg | max|q*-q| {err[j]:.3f} {CHAIN_ORDER[j]} | '
            f'max|tau| {abs(last["tau"][k]):.1f} {CHAIN_ORDER[k]} | max|action| {np.abs(last["action"]).max():.2f}'
            f'{"  [PAUSED]" if state["pause"] else ""}{state["note"]}')
        return []

    animation = FuncAnimation(fig, update, interval=100, cache_frame_data=False)  # noqa: F841
    plt.show()


if __name__ == '__main__':
    main()
