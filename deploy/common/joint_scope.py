"""Live joint curves for the portable MuJoCo viewer, using local UDP."""
import argparse
import atexit
from collections import deque
import json
from pathlib import Path
import socket
import subprocess
import sys


class Telemetry:
    def __init__(self, names, default, scale, endpoints=None):
        self.names, self.default, self.scale = names, default, scale
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.process = None
        atexit.register(self.close)
        if endpoints is None:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
            self.process = subprocess.Popen([sys.executable, str(Path(__file__)), "--port", str(port)])
            self.endpoints = [("127.0.0.1", port)]
        else:
            self.endpoints = []
            for address in endpoints:
                host, separator, port = address.partition(":")
                self.endpoints.append((host, int(port) if separator else 64362))

    def send(self, time, mode, command, gyro, rotation, q, dq, torque, target, action):
        packet = dict(t=time, names=self.names, command=command.tolist(), q=q.tolist(),
                      dq=dq.tolist(), torque=torque.tolist(), target=target.tolist(),
                      raw=(self.default + self.scale * action).tolist(), action=action.tolist())
        payload = json.dumps(packet).encode()
        for endpoint in self.endpoints:
            self.socket.sendto(payload, endpoint)

    def close(self):
        self.socket.close()
        if self.process and self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=5)


def show(port):
    import matplotlib.pyplot as plt
    from matplotlib.widgets import RadioButtons
    receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    receiver.bind(("127.0.0.1", port))
    receiver.setblocking(False)
    samples = deque(maxlen=600)
    fig = plt.figure(figsize=(13, 8))
    fig.canvas.manager.set_window_title("THEMIS live joint curves")
    groups = RadioButtons(fig.add_axes([.01, .67, .10, .18]), ("ankles", "legs", "arms", "head"))
    views = RadioButtons(fig.add_axes([.01, .36, .10, .23]), ("angle", "error", "velocity", "torque", "action"))
    status = fig.text(.13, .98, "Waiting for MuJoCo...", va="top")
    axes, lines, selection = [], [], [None, None]
    plt.show(block=False)
    try:
        while plt.fignum_exists(fig.number):
            while True:
                try:
                    packet = json.loads(receiver.recv(65535))
                except BlockingIOError:
                    break
                if samples and packet["t"] < samples[-1]["t"]:
                    samples.clear()
                samples.append(packet)
            if samples:
                group, view = groups.value_selected, views.value_selected
                if selection != [group, view]:
                    for axis in axes:
                        axis.remove()
                    prefixes = {"ankles": ("ANKLE",), "legs": ("HIP", "KNEE", "ANKLE"),
                                "arms": ("SHOULDER", "ELBOW", "WRIST"), "head": ("HEAD",)}[group]
                    indices = [i for i, name in enumerate(samples[-1]["names"]) if name.startswith(prefixes)]
                    axes, lines = [], []
                    grid = fig.add_gridspec((len(indices)+1)//2, 2, left=.15, right=.98, bottom=.07, top=.92, hspace=.7)
                    for k, index in enumerate(indices):
                        axis = fig.add_subplot(grid[k//2, k%2])
                        axis.set_title(samples[-1]["names"][index], fontsize=9)
                        axis.grid(alpha=.25)
                        keys = ("q", "target", "raw") if view == "angle" else (view,)
                        labels = ("actual angle", "sent target", "policy target before limits")
                        curves = [axis.plot([], [], style, label=labels[j] if view == "angle" else view)[0]
                                  for j, style in enumerate(("b-", "--", ":")[:len(keys)])]
                        axes.append(axis)
                        lines.append((index, keys, curves))
                    axes[0].legend(fontsize=7)
                    selection[:] = [group, view]
                window = [s for s in samples if s["t"] >= samples[-1]["t"]-8]
                times = [s["t"] for s in window]
                for axis, (index, keys, curves) in zip(axes, lines):
                    for key, curve in zip(keys, curves):
                        field = {"velocity": "dq"}.get(key, key)
                        values = [(s["target"][index]-s["q"][index]) if key == "error" else s[field][index] for s in window]
                        curve.set_data(times, values)
                    axis.relim()
                    axis.autoscale_view()
                status.set_text(f't={times[-1]:.1f}s  command={samples[-1]["command"]}  angle rad | velocity rad/s | torque N m')
                fig.canvas.draw_idle()
            plt.pause(.1)
    finally:
        receiver.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    show(parser.parse_args().port)
