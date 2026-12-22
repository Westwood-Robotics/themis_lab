"""On-screen gamepad (tkinter) for deploy/sim2sim_mujoco.py --control virtual.

Left pad: drag up/down = forward/backward (vx), left/right = side step (vy).
Right pad: drag left/right = turn (yaw rate).
Pads spring back to the center on release unless "Hold" is ticked, so one stick can be held while
the mouse drives the other. Keys (with this window focused): W/S vx, A/D vy, Q/E yaw, Space stop;
keys give full deflection while held and can be combined.
The sliders set the command sent at full deflection (forward vx, backward vx, side vy, yaw rate),
capped at the trained range. Push the robot in the MuJoCo window: double-click the torso, then
Ctrl + right-drag.

The window is pumped from the simulation loop (``update``); no thread of its own.
"""
import tkinter as tk

PAD = 180      # pad size in pixels
KNOB = 22      # knob radius
KEY_AXES = {'w': (0, 1.0), 's': (0, -1.0), 'a': (1, 1.0), 'd': (1, -1.0), 'q': (2, 1.0), 'e': (2, -1.0)}


class _Pad:
    """Circular pad; ``value`` is (horizontal, vertical) in [-1, 1], right and up positive."""

    def __init__(self, parent, title, vertical, hold_var):
        frame = tk.Frame(parent)
        frame.pack(side=tk.LEFT, padx=12)
        tk.Label(frame, text=title, font=('Segoe UI', 10, 'bold')).pack()
        self.canvas = tk.Canvas(frame, width=PAD, height=PAD, bg='#20242c', highlightthickness=0)
        self.canvas.pack()
        c, r = PAD / 2, PAD / 2 - 6
        self.canvas.create_oval(c - r, c - r, c + r, c + r, outline='#5a6270', width=2)
        self.canvas.create_line(c - r, c, c + r, c, fill='#3a404c')
        if vertical:
            self.canvas.create_line(c, c - r, c, c + r, fill='#3a404c')
        self.knob = self.canvas.create_oval(c - KNOB, c - KNOB, c + KNOB, c + KNOB, fill='#4f8cff', outline='')
        self.vertical, self.hold = vertical, hold_var
        self.radius = r - KNOB
        self.value = [0.0, 0.0]
        self.canvas.bind('<Button-1>', self._drag)
        self.canvas.bind('<B1-Motion>', self._drag)
        self.canvas.bind('<ButtonRelease-1>', self._release)

    def _drag(self, event):
        dx, dy = event.x - PAD / 2, PAD / 2 - event.y
        if not self.vertical:
            dy = 0.0
        norm = max((dx * dx + dy * dy) ** 0.5 / self.radius, 1.0)
        self.set(dx / self.radius / norm, dy / self.radius / norm)

    def _release(self, _event):
        if not self.hold.get():
            self.set(0.0, 0.0)

    def set(self, x, y):
        self.value = [x, y]
        cx, cy = PAD / 2 + x * self.radius, PAD / 2 - y * self.radius
        self.canvas.coords(self.knob, cx - KNOB, cy - KNOB, cx + KNOB, cy + KNOB)


class VirtualGamepad:
    def __init__(self, low, high, initial=None, grf=None):
        """``low`` / ``high``: trained command range (vx, vy, yaw), the slider limits."""
        self.root = tk.Tk()
        self.root.title('THEMIS virtual gamepad')
        self.root.attributes('-topmost', True)
        self.root.protocol('WM_DELETE_WINDOW', self._close)
        self.closed = False
        self.hold = tk.BooleanVar(value=False)
        self.straight_lock = tk.BooleanVar(value=False)
        pads = tk.Frame(self.root)
        pads.pack(pady=6)
        self.left = _Pad(pads, 'Move: up/down vx, left/right vy', True, self.hold)
        self.right = _Pad(pads, 'Turn: left/right yaw', False, self.hold)
        # Keep the actual commanded and measured values visible even when the
        # lower part of the controller window falls below the screen.
        self.status = tk.Label(self.root, font=('Consolas', 10), justify=tk.LEFT, anchor='w')
        self.status.pack(fill=tk.X, padx=10, pady=3)

        row = tk.Frame(self.root)
        row.pack(pady=2)
        tk.Checkbutton(row, text='Hold sticks', variable=self.hold).pack(side=tk.LEFT, padx=6)
        tk.Checkbutton(row, text='Straight: lock side', variable=self.straight_lock).pack(side=tk.LEFT, padx=6)
        self.grf = tk.BooleanVar(value=bool(grf))
        if grf is not None:
            tk.Checkbutton(row, text='Foot GRF', variable=self.grf).pack(side=tk.LEFT, padx=6)
        tk.Button(row, text='STOP (Space)', width=12, command=self.stop).pack(side=tk.LEFT, padx=6)
        tk.Button(row, text='Reset robot', width=12, command=lambda: setattr(self, '_reset', True)).pack(side=tk.LEFT, padx=6)

        # The displayed maximum and initial stick amplitude are independent.
        limits = tk.LabelFrame(self.root, text='Full-deflection command')
        limits.pack(fill=tk.X, padx=10, pady=4)
        self.limit_vars = []
        start = [None]*3 if initial is None else initial
        for name, top, unit, preset in (('forward vx', high[0], 'm/s', start[0]), ('backward vx', -low[0], 'm/s', start[0]),
                                        ('side vy', high[1], 'm/s', start[1]), ('yaw', high[2], 'rad/s', start[2])):
            var = tk.DoubleVar(value=round(float(top if preset is None else min(top, preset)), 2))
            tk.Scale(limits, from_=0.0, to=float(top), resolution=0.05, orient=tk.HORIZONTAL, length=380,
                     variable=var, label=f'{name} ({unit})').pack(fill=tk.X, padx=6)
            self.limit_vars.append(var)

        push = tk.LabelFrame(self.root, text='Measured force pulse at BASE_LINK COM (not a velocity kick)')
        push.pack(fill=tk.X, padx=10, pady=4)
        self.push_force = tk.DoubleVar(value=100.)
        self.push_duration = tk.DoubleVar(value=.2)
        tk.Scale(push, from_=0., to=600., resolution=5., orient=tk.HORIZONTAL,
                 variable=self.push_force, label='Force (N)', length=380).pack(fill=tk.X, padx=6)
        tk.Scale(push, from_=.05, to=1., resolution=.05, orient=tk.HORIZONTAL,
                 variable=self.push_duration, label='Duration (s)', length=380).pack(fill=tk.X, padx=6)
        buttons = tk.Frame(push)
        buttons.pack(pady=4)
        for direction, label in [('forward','Forward +x'),('backward','Backward -x'),('left','Left +y'),('right','Right -y')]:
            tk.Button(buttons, text=label, command=lambda d=direction: self._queue_push(d)).pack(side=tk.LEFT,padx=3)
        self.push_status = tk.Label(push, text='External push: 0 N', justify=tk.LEFT, anchor='w')
        self.push_status.pack(fill=tk.X,padx=6,pady=4)
        self._push = None
        self._cancel_push = False

        tk.Label(self.root, fg='#777', text='Keys: W/S vx  A/D vy  Q/E yaw  Space stop   '
                                           'Push: double-click torso, Ctrl + right-drag (MuJoCo window)').pack(pady=(0, 6))

        self.keys = set()
        self.root.bind('<KeyPress>', lambda e: self._key(e, True))
        self.root.bind('<KeyRelease>', lambda e: self._key(e, False))
        self._reset = False

    def _key(self, event, pressed):
        key = event.keysym.lower()
        if key == 'space' and pressed:
            self.stop()
        elif key in KEY_AXES:
            (self.keys.add if pressed else self.keys.discard)(key)

    def _close(self):
        self.closed = True
        self.root.destroy()

    def stop(self):
        self.hold.set(False)
        self.keys.clear()
        self.left.set(0.0, 0.0)
        self.right.set(0.0, 0.0)
        self._push = None
        self._cancel_push = True

    def _queue_push(self, direction):
        force, duration = self.push_force.get(), self.push_duration.get()
        if force > 0:
            self._push = (direction, force, duration)

    def pop_push(self):
        event, self._push = self._push, None
        return event

    def pop_cancel_push(self):
        cancel, self._cancel_push = self._cancel_push, False
        return cancel

    def grf_visible(self):
        return not self.closed and bool(self.grf.get())

    def show_push(self, text):
        self.push_status.config(text=text)

    def sticks(self):
        """Deflection [vx, vy, yaw] in [-1, 1]; up / left / turn-left positive."""
        stick = [self.left.value[1], -self.left.value[0], -self.right.value[0]]
        for axis in range(3):
            held = [sign for key, (a, sign) in KEY_AXES.items() if a == axis and key in self.keys]
            if held:
                stick[axis] = max(-1.0, min(1.0, sum(held)))
        # Explicitly selected straight-line mode. Turning and pure side stepping
        # remain available; locking does not change the policy or robot physics.
        if self.straight_lock.get() and abs(stick[0]) >= 0.05:
            stick[1] = 0.0
        return stick

    def command_range(self):
        """(low, high) command at full deflection, from the sliders."""
        forward, backward, side, yaw = (v.get() for v in self.limit_vars)
        return (-backward, -side, -yaw), (forward, side, yaw)

    def pop_reset(self):
        reset, self._reset = self._reset, False
        return reset

    def show(self, sim_time, command, measured, falls):
        self.status.config(text=(f't = {sim_time:7.1f} s    falls: {falls}\n'
                                 f'command   vx {command[0]:+.2f}  vy {command[1]:+.2f}  yaw {command[2]:+.2f}\n'
                                 f'measured  vx {measured[0]:+.2f}  vy {measured[1]:+.2f}  yaw {measured[2]:+.2f}'))

    def update(self):
        if not self.closed:
            self.root.update()
