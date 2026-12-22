"""THEMIS MuJoCo policy viewer."""
import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import mujoco
import numpy as np
from deploy.common.force_push import ForcePulse

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]

# Isaac articulation order, from the dataset manifest field ``isaac_joint_names``.
ISAAC_JOINTS = [
    'HEAD_YAW', 'HIP_YAW_L', 'HIP_YAW_R', 'SHOULDER_PITCH_L', 'SHOULDER_PITCH_R', 'HEAD_PITCH',
    'HIP_ROLL_L', 'HIP_ROLL_R', 'SHOULDER_ROLL_L', 'SHOULDER_ROLL_R', 'HIP_PITCH_L', 'HIP_PITCH_R',
    'SHOULDER_YAW_L', 'SHOULDER_YAW_R', 'KNEE_PITCH_L', 'KNEE_PITCH_R', 'ELBOW_PITCH_L', 'ELBOW_PITCH_R',
    'ANKLE_PITCH_L', 'ANKLE_PITCH_R', 'ELBOW_YAW_L', 'ELBOW_YAW_R', 'ANKLE_ROLL_L', 'ANKLE_ROLL_R',
    'WRIST_PITCH_L', 'WRIST_PITCH_R', 'WRIST_YAW_L', 'WRIST_YAW_R',
]
UPPER_BODY_JOINTS = tuple(n for n in ISAAC_JOINTS
                          if n.startswith(('HEAD_', 'SHOULDER_', 'ELBOW_', 'WRIST_')))

# Keep in sync with legged_lab/assets/themis_motor.py:
# prefix -> (stiffness, damping, effort, armature)
MOTORS = {
    'HIP_PITCH': (60.0, 4.0, 128.7, 0.1153), 'KNEE_PITCH': (80.0, 5.0, 154.44, 0.1153),
    'HIP_YAW': (50.0, 4.0, 117.9, 0.0297), 'HIP_ROLL': (50.0, 4.0, 117.9, 0.0297),
    'ANKLE': (25.0, 3.0, 30.0, 0.009),
    'SHOULDER_PITCH': (15.0, 2.0, 30.24, 0.009), 'SHOULDER': (15.0, 2.0, 36.18, 0.009), 'ELBOW': (15.0, 2.0, 36.18, 0.009), 'WRIST': (15.0, 2.0, 36.18, 0.009),
    'HEAD': (10.0, 1.0, 3.15, 0.0182),
}
POLICY_DT = 0.02  # Isaac: sim.dt 0.005 x decimation 4
HISTORY = 5

# GLFW key codes used by the MuJoCo viewer.
KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT, KEY_PAGE_UP, KEY_PAGE_DOWN, KEY_END = 265, 264, 263, 262, 266, 267, 269
# Interactive test range: backward temporarily extended from the trained -0.4 to -0.8 m/s.
COMMAND_LOW, COMMAND_HIGH = np.array([-0.8, -0.3, -0.6]), np.array([0.8, 0.3, 0.6])
GAMEPAD_DEADZONE = 0.1
# Smallest single-axis command trained (ThemisModeVelocityCommandCfg.min_pure_command). Below it the
# policy tends to stand still, so a non-zero operator command is raised to at least this size.
MIN_COMMAND = np.array([0.1, 0.1, 0.15])


def raise_small_commands(command):
    nonzero = command != 0
    return np.where(nonzero, np.sign(command) * np.maximum(np.abs(command), MIN_COMMAND), 0.0)


def motor(name):
    return next(spec for prefix, spec in MOTORS.items() if name.startswith(prefix))


def quat_conjugate(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2])


def yaw_quat(q):
    w, x, y, z = q
    yaw = np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def rotation_matrix(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, q)
    return m.reshape(3, 3)


def root_local_rot_tan_norm(q):
    # Root rotation without its yaw; first and last columns of the rotation matrix.
    local = rotation_matrix(quat_mul(quat_conjugate(yaw_quat(q)), q))
    return np.concatenate([local[:, 0], local[:, 2]])


def duplicate_scene_floor(geom):
    """Recognize only the converted world's broad, level ground box at the existing z=0 floor."""
    if (geom.type != mujoco.mjtGeom.mjGEOM_BOX or not geom.name.startswith('ground_')
            or min(geom.size[:2]) < 10.0):
        return False
    normal = rotation_matrix(geom.quat)[:, 2]
    return (np.allclose(normal, [0., 0., 1.], atol=1e-8, rtol=0.)
            and abs(float(geom.pos[2]+geom.size[2])) < 1e-6)


def add_scene(spec, scene_xml):
    """Copy the static world geoms (and their meshes) of a scene MJCF, e.g. the converted Gazebo worlds in
    runtime/gazebo_model_world_20261021/mujoco_scenes, into the robot spec. Reuse the robot's z=0 ground
    for converted base floors, avoiding coplanar visuals and duplicate floor contacts."""
    scene = mujoco.MjSpec.from_file(str(scene_xml))
    for mesh in scene.meshes:
        copy = spec.add_mesh(name=mesh.name, file=str(Path(mesh.file) if Path(mesh.file).is_absolute()
                                                      else Path(scene_xml).parent / mesh.file))
        copy.scale = mesh.scale
    for g in scene.worldbody.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_PLANE or duplicate_scene_floor(g):
            continue
        geom = spec.worldbody.add_geom(name=f'scene_{g.name}' if g.name else '', type=g.type, size=g.size,
                                       pos=g.pos, quat=g.quat, rgba=g.rgba, contype=g.contype,
                                       conaffinity=g.conaffinity, group=g.group)
        if g.type == mujoco.mjtGeom.mjGEOM_MESH:
            geom.meshname = g.meshname


def scene_height(scene_xml, x, y):
    """Top of the scene geometry under (x, y), 0 on the bare floor (spawning on a platform)."""
    scene = mujoco.MjModel.from_xml_path(str(scene_xml))
    data = mujoco.MjData(scene)
    mujoco.mj_forward(scene, data)
    geom = np.zeros(1, np.int32)
    dist = mujoco.mj_ray(scene, data, np.array([x, y, 10.0]), np.array([0, 0, -1.0]), None, 1, -1, geom)
    return max(0.0, 10.0 - dist) if dist >= 0 else 0.0


def load_model(xml, locked_joint_positions=None, scene=None, thigh_pair_collision=False, leg_self_collisions=False):
    """Robot MJCF plus a checkered floor and a sky gradient (the MJCF ground is plain grey)."""
    spec = mujoco.MjSpec.from_file(str(xml))
    if scene is not None:
        add_scene(spec, scene)
    if leg_self_collisions:
        # Explicit pairs survive the historical ground-only collision masks below.
        # Opposite legs must collide; do not enable overlapping adjacent-link meshes.
        for left in ('FEMUR', 'TIBIA', 'ANKLE', 'FOOT'):
            for right in ('FEMUR', 'TIBIA', 'ANKLE', 'FOOT'):
                spec.add_pair(name=f'opposite_leg_{left}_{right}',
                              geomname1=f'TH02_A7_{left}_L_collisions_{left}_L_mesh',
                              geomname2=f'TH02_A7_{right}_R_collisions_{right}_R_mesh')
    elif thigh_pair_collision:
        spec.add_pair(name='test_opposite_thighs', geomname1='TH02_A7_FEMUR_L_collisions_FEMUR_L_mesh',
                      geomname2='TH02_A7_FEMUR_R_collisions_FEMUR_R_mesh')
    for name, angle in (locked_joint_positions or {}).items():
        joint = spec.joint(name)
        if joint is None or joint.type != mujoco.mjtJoint.mjJNT_HINGE:
            raise ValueError(f'Lock requires an existing hinge joint: {name}')
        equality = spec.add_equality()
        equality.name = f'test_lock_{name}'
        equality.type = mujoco.mjtEq.mjEQ_JOINT
        equality.name1 = name
        equality.active = True
        # Joint equality is q - qpos0 = a0 when the second joint is omitted.
        equality.data[:5] = [float(angle) - joint.ref, 0, 0, 0, 0]
        equality.solref[:] = [0.002, 1.0]
        equality.solimp[:] = [0.99, 0.999, 0.001, 0.5, 2.0]
    spec.add_texture(name='floor_grid', type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.2, 0.3, 0.4], rgb2=[0.1, 0.2, 0.3], width=512, height=512,
                     mark=mujoco.mjtMark.mjMARK_EDGE, markrgb=[0.8, 0.8, 0.8])
    spec.add_texture(name='sky', type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.3, 0.5, 0.7], rgb2=[0.0, 0.0, 0.0], width=512, height=3072)
    material = spec.add_material(name='floor_grid', texuniform=True, texrepeat=[1, 1], reflectance=0.2)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = 'floor_grid'
    ground = spec.geom('ground')
    ground.material, ground.rgba = 'floor_grid', [1, 1, 1, 1]
    return spec.compile()


def load_policy(path):
    if path.suffix == '.npz':
        # Actor MLP weights from tools/export_actor_npz.py: needs only numpy, no torch / onnxruntime.
        weights = np.load(path)
        layers = [(weights[f'weight{i}'], weights[f'bias{i}']) for i in range(len(weights.files) // 2)]

        def mlp(obs):
            x = obs.astype(np.float64)
            for i, (w, b) in enumerate(layers):
                x = w @ x + b
                if i < len(layers) - 1:
                    x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))  # ELU
            return x
        return mlp
    if path.suffix == '.onnx':
        import onnxruntime as ort
        session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
        if len(session.get_inputs()) != 1:
            raise ValueError('Depth traversal is not supported by the locomotion viewer')
        name = session.get_inputs()[0].name
        return lambda obs: session.run(None, {name: obs[None].astype(np.float32)})[0][0]
    import torch
    net = torch.jit.load(str(path), map_location='cpu').eval()

    def run(obs):
        with torch.no_grad():
            return net(torch.from_numpy(obs[None]).float()).numpy()[0]
    return run


class CommandSource:
    def __init__(self, args):
        self.velocity = np.array(args.velocity if args.velocity else [0.0, 0.0, 0.0])
        interactive = not args.headless and args.velocity is None and not args.command_sequence
        if interactive:
            # Viewer envelope, separate from training range and preset stick amplitude.
            cap = np.array(args.max_command if args.max_command is not None else [.8, .6, .6])
            COMMAND_LOW[:], COMMAND_HIGH[:] = -cap, cap
        else:
            COMMAND_LOW[1], COMMAND_HIGH[1] = -args.vy_max, args.vy_max
        if not interactive and args.max_command is not None:  # same meaning as rl_controller --max_command on the robot
            limit = np.array(args.max_command)
            COMMAND_LOW[:], COMMAND_HIGH[:] = np.maximum(COMMAND_LOW, -limit), np.minimum(COMMAND_HIGH, limit)
        self.segments = json.loads(args.command_sequence.read_text(encoding='utf-8')) if args.command_sequence else None
        self.control = None if (args.velocity is not None or self.segments) else args.control
        self.gamepad = self.virtual = None
        if self.control == 'virtual':
            from deploy.common.virtual_gamepad import VirtualGamepad
            self.virtual = VirtualGamepad(COMMAND_LOW.copy(), COMMAND_HIGH.copy(),
                                          initial=args.stick_defaults, grf=args.grf)
        if self.control == 'gamepad':
            import pygame
            pygame.init()
            pygame.joystick.init()
            if pygame.joystick.get_count() == 0:
                raise RuntimeError('No gamepad found')
            self.gamepad = pygame.joystick.Joystick(0)
            self.gamepad.init()
            self.pump = pygame.event.pump
            self.axes = args.gamepad_axes
            print(f'gamepad: {self.gamepad.get_name()}, axes (LX, LY, RX) = {self.axes}')
        self.keyboard = self.control == 'keyboard'

    @property
    def duration(self):
        return sum(s['duration_s'] for s in self.segments) if self.segments else None

    def at(self, t):
        if self.segments:
            for segment in self.segments:
                if t < segment['duration_s']:
                    return np.array(segment['velocity'], dtype=float), segment['label']
                t -= segment['duration_s']
            return np.zeros(3), 'end'
        if self.gamepad is not None:
            self.pump()
            lx, ly, rx = (self.gamepad.get_axis(a) for a in self.axes)
            stick = np.array([-ly, -lx, -rx])  # stick up / left = positive vx / vy / yaw
            stick = np.where(np.abs(stick) < GAMEPAD_DEADZONE, 0.0, stick)
            command = np.where(stick > 0, stick * COMMAND_HIGH, -stick * COMMAND_LOW)
            return raise_small_commands(command), 'gamepad'
        if self.virtual is not None:
            stick = np.array(self.virtual.sticks())
            stick = np.where(np.abs(stick) < 0.05, 0.0, stick)
            low, high = (np.array(x) for x in self.virtual.command_range())
            command = np.where(stick > 0, stick * high, -stick * low)
            command = raise_small_commands(command)
            return np.clip(command, low, high), 'virtual'
        if self.keyboard:
            return raise_small_commands(self.velocity), 'keyboard'
        return self.velocity, 'fixed'

    def key(self, keycode):
        if not self.keyboard:
            return
        steps = {KEY_UP: (0, .1), KEY_DOWN: (0, -.1), KEY_PAGE_UP: (1, .1), KEY_PAGE_DOWN: (1, -.1),
                 KEY_LEFT: (2, .1), KEY_RIGHT: (2, -.1)}
        if keycode == KEY_END:
            self.velocity[:] = 0
        elif keycode in steps:
            axis, delta = steps[keycode]
            self.velocity[axis] = round(float(np.clip(self.velocity[axis] + delta, COMMAND_LOW[axis], COMMAND_HIGH[axis])), 2)
        print(f'command vx={self.velocity[0]:+.2f} vy={self.velocity[1]:+.2f} wz={self.velocity[2]:+.2f}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--policy', type=Path, required=True, help='exported ONNX or TorchScript policy')
    parser.add_argument('--trace_npz', type=Path, help='save policy-rate state and target traces')
    parser.add_argument('--gait_trace', action='store_true',
                        help='augment --trace_npz with knee/foot geometry and physical contact samples')
    parser.add_argument('--thigh_pair_collision', action='store_true',
                        help='test only opposite thigh self-contact; all other robot self pairs stay off')
    parser.add_argument('--leg-self-collisions', action='store_true',
                        help='enable all 16 opposite-leg thigh/shin/ankle/foot collision pairs for diagnosis')
    parser.add_argument('--no-leg-self-collisions', action='store_false', dest='leg_self_collisions',
                        help='explicit historical ground-only comparison; overrides metadata auto-selection')
    parser.add_argument('--record_video', type=Path, help='record an offscreen MP4; requires --headless')
    parser.add_argument('--xml', type=Path, default=PROJECT / 'assets/themis_th02/mjcf/themis.xml')
    parser.add_argument('--profile', type=Path, default=HERE / 'initial_pose.json',
                        help='default joint pose and initial root pose used in training')
    parser.add_argument('--velocity', type=float, nargs=3, metavar=('VX', 'VY', 'WZ'))
    parser.add_argument('--command_sequence', type=Path, help='same JSON format as play.py, e.g. tools/play_flat_all_directions.json')
    parser.add_argument('--control', choices=['keyboard', 'virtual', 'gamepad'], default=None,
                        help='interactive driving when neither --velocity nor --command_sequence is given')
    parser.add_argument('--gamepad', action='store_true', help='same as --control gamepad')
    parser.add_argument('--vy_max', type=float, default=0.3,
                        help='side-step command limit for keyboard/gamepad')
    parser.add_argument('--gamepad_axes', type=int, nargs=3, default=[0, 1, 2], metavar=('LX', 'LY', 'RX'),
                        help='pygame axis indices of left stick x/y and right stick x')
    parser.add_argument('--accel_limits', type=float, nargs=3, default=[0.8, 0.6, 1.2], metavar=('AX', 'AY', 'AYAW'),
                        help='command rate limits, as COMMAND_ACCELERATION_LIMITS in themis_gait_v4_env_cfg; '
                             '0 0 0 disables (gait v3b and earlier were trained without them)')
    parser.add_argument('--push_velocity', type=float, default=0.0, help='m/s added to the base velocity per push')
    parser.add_argument('--push_interval', type=float, default=4.0, help='seconds between pushes (first one after one interval)')
    parser.add_argument('--push_force', type=float, default=0., help='automatic finite external force, N; separate from --push_velocity')
    parser.add_argument('--push_duration', type=float, default=.2, help='duration of each force pulse in simulation seconds')
    parser.add_argument('--push_direction', choices=['cycle','forward','backward','left','right'], default='cycle',
                        help='direction of force on robot, in heading frame at pulse start; backward means -x')
    parser.add_argument('--duration', type=float, default=None, help='seconds; default: sequence length or until closed')
    parser.add_argument('--contact', choices=['stiff', 'default'], default='stiff',
                        help='stiff (default): elliptic friction cone, impratio 10, 10 noslip iterations, so loaded feet do not creep as they do with MuJoCo defaults; default: MuJoCo defaults')
    parser.add_argument('--friction', type=float, default=1.0, help='sliding friction of all geoms')
    parser.add_argument('--action_scale', type=float, default=0.5)
    parser.add_argument('--sim_dt', type=float, default=0.005, help='physics step; PD runs every step')
    parser.add_argument('--sim_delay_substeps', type=int, default=0,
                        help='simulation-only previous-target hold in physics steps; default 0. '
                             'The training range is 0-4 at 5 ms per step; actual hardware delay is unmeasured.')
    parser.add_argument('--kp_scale', type=float, default=1.0, help='robustness test: scale all kp')
    parser.add_argument('--kd_scale', type=float, default=1.0,
                        help='scale all kd; the robot (rl_controller) uses sqrt(kp_scale)')
    parser.add_argument('--ankle_kp_scale', type=float, default=1.0,
                        help='extra kp factor on ankle joints, applied on top of kp_scale like rl_controller')
    parser.add_argument('--lock_upper_body', action='store_true',
                        help='MuJoCo test: constrain head and both arms to the profile default pose; '
                             'leave the floating base and legs free (not a motor position-hold test)')
    parser.add_argument('--max_command', type=float, nargs=3, metavar=('VX', 'VY', 'WZ'),
                        help='symmetric command limits, like rl_controller --max_command')
    parser.add_argument('--headless', action='store_true', help='no viewer, run as fast as possible')
    parser.add_argument('--scene', type=Path, help='static obstacle MJCF added to the world, e.g. '
                        'runtime/gazebo_model_world_20261021/mujoco_scenes/isolated_staircase.xml')
    parser.add_argument('--spawn', type=float, nargs=3, default=[0.0, 0.0, 0.0], metavar=('X', 'Y', 'YAW_DEG'),
                        help='start position on the floor and heading (also used after a fall / reset)')
    parser.add_argument('--scope', nargs='*', default=None, metavar='HOST[:PORT]',
                        help='send live telemetry to Play/RL/rl_scope.py (same packets as the real-robot rl_controller); '
                             'no value = 127.0.0.1')
    parser.add_argument('--no-scope', action='store_true', help='disable the default live joint curves')
    parser.add_argument('--reference-inertia', action='store_true', help='use the reference joint armatures')
    parser.add_argument('--ankle-joint-limit', type=float, default=None, help='common per-foot Pitch/Roll torque cap, N m')
    parser.add_argument('--peak-rated-limits', action='store_true',
                        help='match scratch evaluation: 35 Nm peak per ankle motor and other-arm joint; not a continuous thermal rating')
    parser.add_argument('--output_json', type=Path, help='save reset counts and directional tracking measurements')
    parser.add_argument('--stick-defaults', type=float, nargs=3, metavar=('VX','VY','WZ'),
                        default=(.6,.4,.5), help='initial full-deflection sliders; clipped to --max_command')
    parser.add_argument('--grf', action=argparse.BooleanOptionalAction, default=True,
                        help='show heel/toe contact-force arrows in the interactive viewer')
    parser.add_argument('--grf-m-per-bw', type=float, default=1.2,
                        help='arrow scale in meters per body weight of force')
    args = parser.parse_args()
    if args.control is None:
        args.control = 'keyboard' if args.headless else 'virtual'
    if (not np.isfinite([*args.stick_defaults,args.grf_m_per_bw]).all() or
        min(args.stick_defaults)<0 or not 0 < args.grf_m_per_bw <= 4 or
        (args.max_command is not None and
         (not np.isfinite(args.max_command).all() or min(args.max_command)<=0))):
        parser.error('Invalid command/slider range or GRF scale')
    if args.gait_trace and args.trace_npz is None:
        parser.error('--gait_trace requires --trace_npz')
    if args.action_scale != 0.5:
        parser.error('parallel-ankle viewer requires action_scale=0.5')
    if abs(args.sim_dt - 0.005) > 1e-9:
        parser.error('parallel-ankle preview uses the training physics step 0.005 seconds')
    if args.record_video and not args.headless:
        parser.error('--record_video requires --headless')
    if not np.isfinite([args.push_force,args.push_velocity,args.push_duration,args.push_interval]).all():
        parser.error('Push settings must be finite')
    if min(args.push_force,args.push_velocity)<0 or min(args.push_duration,args.push_interval)<=0:
        parser.error('Push amplitudes must be nonnegative, duration and interval positive')
    if args.push_force>0 and args.push_velocity>0:
        parser.error('Use either --push_force (N) or --push_velocity (m/s), never both')
    if args.push_force>0 and args.push_duration>=args.push_interval:
        parser.error('Force duration must be shorter than the push interval')
    if args.gamepad:
        args.control = 'gamepad'
    if args.velocity is not None and args.command_sequence is not None:
        parser.error('--velocity and --command_sequence are mutually exclusive')
    if args.headless and args.control != 'keyboard':
        parser.error('--control virtual / gamepad needs the viewer (drop --headless)')
    accel = np.array(args.accel_limits)

    profile = json.loads(args.profile.read_text(encoding='utf-8'))
    candidate_cfg=json.loads((PROJECT/'assets/themis_th02/actuation/joint_control.json').read_text(encoding='utf8'))
    profile['joint_angles_rad']=candidate_cfg['default_q']
    default_q = np.array([profile['joint_angles_rad'][n] for n in ISAAC_JOINTS])
    locked_positions = {n: profile['joint_angles_rad'][n] for n in UPPER_BODY_JOINTS} if args.lock_upper_body else {}
    locked = np.array([n in locked_positions for n in ISAAC_JOINTS])
    max_lock_error = 0.0
    model = load_model(args.xml, locked_positions, args.scene, thigh_pair_collision=args.thigh_pair_collision,
                       leg_self_collisions=args.leg_self_collisions)
    if args.leg_self_collisions:
        print('[self-contact] 16 opposite-leg collision pairs enabled; confirm this setting against the selected training run')
    if locked_positions:
        print(f'[lock_upper_body] {len(locked_positions)} joints constrained to {args.profile}; '
              'upper-body motor torques disabled; floating base and 12 leg joints remain free')
    model.opt.timestep = args.sim_dt
    # MuJoCo's soft pyramidal friction lets loaded feet creep slowly; PhysX has static friction.
    # An elliptic cone with a high impratio makes friction nearly hard (MuJoCo docs, 'slip').
    if args.contact == 'stiff':
        model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        model.opt.impratio = 10.0
        model.opt.noslip_iterations = 10
    model.geom_friction[:, 0] = args.friction
    decimation = int(round(POLICY_DT / args.sim_dt))
    if not 0 <= args.sim_delay_substeps <= decimation:
        parser.error('--sim_delay_substeps must be between 0 and the policy decimation')
    # Default masks are ground-only for historical policies. Explicit opposite-leg
    # pairs above remain active when the selected training run uses self-contact.
    for geom in range(model.ngeom):
        if model.geom_bodyid[geom] != 0:
            # Preserve visual-only geoms: enabling those changes the intended
            # collision model and can create duplicate ground contacts.
            collidable = bool(model.geom_contype[geom] or model.geom_conaffinity[geom])
            model.geom_contype[geom], model.geom_conaffinity[geom] = (1, 0) if collidable else (0, 0)
    data = mujoco.MjData(model)

    qpos_ids = np.array([model.joint(n).qposadr[0] for n in ISAAC_JOINTS])
    qvel_ids = np.array([model.joint(n).dofadr[0] for n in ISAAC_JOINTS])
    actuator_ids = np.array([model.actuator(n).id for n in ISAAC_JOINTS])
    for name, actuator in zip(ISAAC_JOINTS, actuator_ids):
        if model.actuator_trnid[actuator, 0] != model.joint(name).id:
            raise RuntimeError(f'Actuator {name} does not drive joint {name}')
    specs = np.array([motor(n) for n in ISAAC_JOINTS])
    ankles = np.array(['ANKLE' in n for n in ISAAC_JOINTS])
    kp = specs[:, 0] * args.kp_scale * np.where(ankles, args.ankle_kp_scale, 1.0)
    kd, effort = specs[:, 1] * args.kd_scale, specs[:, 2]
    if args.peak_rated_limits:
        for i, name in enumerate(ISAAC_JOINTS):
            if name.startswith(('SHOULDER_ROLL_', 'SHOULDER_YAW_', 'ELBOW_', 'WRIST_')):
                effort[i] = min(effort[i], 35.)
    print(f'kp_scale {args.kp_scale}  ankle_kp_scale {args.ankle_kp_scale}  kd_scale {args.kd_scale:.3f}  '
          f'max_command {args.max_command}')
    model.dof_armature[qvel_ids] = specs[:, 3]
    if args.reference_inertia:
        reference = json.loads((PROJECT / 'assets/themis_th02/actuation/joint_armature.json').read_text())
        armature = {n: v for n, v in reference['bear_motor_kg_m2'].items()
                    if n.startswith(('HEAD_', 'SHOULDER_', 'ELBOW_', 'WRIST_'))}
        for side, leg in reference['leg_projection'].items():
            matrix = np.asarray(leg['joint_inertia_kg_m2'])
            if not np.allclose(matrix, np.diag(np.diag(matrix)), atol=1e-10, rtol=0):
                raise ValueError('Coupled inertia cannot be represented as diagonal armature')
            armature.update({f'{name}_{side.upper()}': matrix[i, i]
                             for i, name in enumerate(reference['leg_joint_order'])})
        if set(armature) != set(ISAAC_JOINTS):
            raise ValueError('Reference inertia must cover all 28 joints')
        model.dof_armature[qvel_ids] = [armature[n] for n in ISAAC_JOINTS]
    model.actuator_ctrllimited[actuator_ids] = 1
    model.actuator_ctrlrange[actuator_ids] = np.stack([-effort, effort], axis=1)
    lower = model.jnt_range[[model.joint(n).id for n in ISAAC_JOINTS], 0]
    upper = model.jnt_range[[model.joint(n).id for n in ISAAC_JOINTS], 1]


    from .parallel_ankle import ParallelAnkleAdapter
    ankle_adapter = ParallelAnkleAdapter(ISAAC_JOINTS)
    from .phase_observation import ObservationBuilder
    phase_builder = ObservationBuilder(dt=POLICY_DT)
    for side in 'LR':
        model.actuator_ctrlrange[actuator_ids[ankle_adapter.ids[side]]] = [-100., 100.]
    print(f'[parallel-ankle] fitted ankle motor PD + sensor readback + target projection; '
          f'simulated target delay {args.sim_delay_substeps * args.sim_dt * 1000:.1f} ms; approximate sim2sim')

    spawn_z = scene_height(args.scene, *args.spawn[:2]) if args.scene is not None else 0.0
    if args.scene is not None:
        print(f'[scene] {args.scene.name}: spawn x={args.spawn[0]:+.2f} y={args.spawn[1]:+.2f} '
              f'yaw={args.spawn[2]:+.0f} deg on height {spawn_z:.3f} m')

    def reset():
        mujoco.mj_resetData(model, data)
        data.qpos[:3] = profile['root_pos_m']
        data.qpos[3:7] = profile['root_quat_wxyz']
        data.qpos[2] += spawn_z
        if args.spawn != [0.0, 0.0, 0.0]:
            yaw = np.radians(args.spawn[2])
            data.qpos[:2] += args.spawn[:2]
            data.qpos[3:7] = quat_mul(np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]), data.qpos[3:7])
        data.qpos[qpos_ids] = default_q
        mujoco.mj_forward(model, data)
        ankle_adapter.reset(data.qpos[qpos_ids])
        phase_builder.reset()

        if hasattr(policy, 'reset'):
            policy.reset()

    policy = load_policy(args.policy)
    if getattr(policy, 'is_depth', False):
        policy.bind(model, data)
        if '--accel_limits' not in sys.argv:
            accel = np.array([.4, .25, .5])
        if args.max_command is None:
            args.max_command = [.4, .15, .5]
        print(f'[depth] Real chest ray images + delayed history enabled; max_command={args.max_command}, accel={accel.tolist()}')
        print('[depth] This forward-traversal candidate has not passed high-stair or arbitrary joystick acceptance.')
    telemetry = None
    if not args.headless and not args.no_scope:
        from deploy.common.joint_scope import Telemetry
        telemetry = Telemetry(ISAAC_JOINTS, default_q, args.action_scale, args.scope or None)
    commands = CommandSource(args)
    duration = args.duration or commands.duration
    reset()

    action = np.zeros(len(ISAAC_JOINTS))
    target = default_q.copy()
    delayed_previous_target = target.copy()
    trace = []
    history = None
    smoothed_command = None
    last_command, last_measured = np.zeros(3), np.zeros(3)
    feet = [model.body('FOOT_L').id, model.body('FOOT_R').id]
    foot_width = []  # (time, lateral foot spacing in the heading frame)
    foot_geoms = [{g for g in range(model.ngeom) if model.geom_bodyid[g] == b} for b in feet]
    ground = model.geom('ground').id
    if args.gait_trace:
        knees = [model.body(f'TIBIA_{side}').id for side in 'LR']
        thighs = [model.geom(f'TH02_A7_FEMUR_{s}_collisions_FEMUR_{s}_mesh').id for s in 'LR']
        thigh_ids = set(thighs)
        side_geoms = []
        for side in 'LR':
            bodies = {model.body(f'{part}_{side}').id for part in ('HIP', 'HIP_ABAD', 'FEMUR', 'TIBIA', 'ANKLE', 'FOOT')}
            side_geoms.append({g for g in range(model.ngeom) if model.geom_bodyid[g] in bodies and model.geom_contype[g]})
        ground_geoms = {g for g in range(model.ngeom) if model.geom_bodyid[g] == 0 and model.geom_contype[g]}
        sole_collision = [next(g for g in group if model.geom_contype[g]) for group in foot_geoms]
        contact_force = np.zeros(6)
        gait_trace = []
        physics_trace = []
    foot_down = [False, False]
    touchdowns = {}  # label -> [left, right] touchdowns after the first 2 s of the segment
    sim_time, step, falls = 0.0, 0, 0
    push_directions = [('front', (1, 0)), ('back', (-1, 0)), ('left', (0, 1)), ('right', (0, -1))]
    pushes = []  # [direction, time, fell before the next push]
    next_push = args.push_interval
    force_pulse = ForcePulse()
    force_body = model.body('BASE_LINK').id
    own_force_qfrc = np.zeros(model.nv)
    applied_push_force = np.zeros(3)
    displayed_external_force = np.zeros(3)
    tracking = {}  # label -> list of (command, measured) after 2 s in the segment
    segment_label, segment_start = None, 0.0

    def observe(command):
        q = data.qpos[3:7].copy()
        observed_q, observed_dq = ankle_adapter.observe(data.qpos[qpos_ids], data.qvel[qvel_ids])
        return [data.qvel[3:6].copy(),  # free-joint angular velocity is already in the body frame
                root_local_rot_tan_norm(q), command.copy(),
                observed_q, observed_dq, action.copy()]

    def policy_step():
        nonlocal history, action, target, segment_label, segment_start, smoothed_command, last_command, last_measured
        goal, label = commands.at(sim_time)
        if smoothed_command is None or not np.all(accel > 0):
            # Traversal episodes initialize their command to zero, then ramp.
            smoothed_command = (np.zeros(3) if getattr(policy, 'is_depth', False)
                                and np.all(accel > 0) else goal.copy())
        else:
            smoothed_command = smoothed_command + np.clip(goal - smoothed_command, -accel * POLICY_DT, accel * POLICY_DT)
        command = smoothed_command
        if label != segment_label:
            segment_label, segment_start = label, sim_time
        terms = observe(command)
        if history is None:  # Isaac fills the whole history with the first observation after reset
            history = [deque([t] * HISTORY, maxlen=HISTORY) for t in terms]
        else:
            for buffer, term in zip(history, terms):
                buffer.append(term)
        phase_builder.action = action.copy()
        obs = phase_builder(terms[0], rotation_matrix(data.qpos[3:7]), command, terms[3], terms[4])
        action = np.asarray(policy(obs), dtype=np.float64)
        if action.shape != (len(ISAAC_JOINTS),):
            raise RuntimeError(f'Policy output {action.shape}; expected 28 actions (obs dim {obs.size})')
        target = ankle_adapter.target(action)
        target[locked] = default_q[locked]
        if sim_time == 0.0:
            for name in ('ELBOW_PITCH_L', 'ELBOW_PITCH_R', 'SHOULDER_YAW_L', 'SHOULDER_YAW_R'):
                idx = ISAAC_JOINTS.index(name)
                print(f'[parallel-ankle initial] {name}: q={terms[3][idx]:+.3f} action={action[idx]:+.3f} target={target[idx]:+.3f} rad')
        if telemetry is not None:
            telemetry.send(sim_time, 'WALK', command, data.qvel[3:6], rotation_matrix(data.qpos[3:7]),
                           data.qpos[qpos_ids], data.qvel[qvel_ids], data.actuator_force[actuator_ids], target, action)
        # Measured planar velocity in the yaw frame, compared with the command.
        yaw_rot = rotation_matrix(yaw_quat(data.qpos[3:7]))
        v = yaw_rot.T @ data.qvel[:3]
        last_command, last_measured = command.copy(), np.array([v[0], v[1], data.qvel[5]])
        if args.trace_npz:
            trace.append((sim_time, label, command.copy(), last_measured.copy(),
                          data.qpos[qpos_ids].copy(), data.qvel[qvel_ids].copy(),
                          action.copy(), target.copy(), data.xpos[feet[0]].copy(),
                          data.xpos[feet[1]].copy(), data.xpos[model.body('LOWERWRIST_L').id].copy(),
                          data.xpos[model.body('LOWERWRIST_R').id].copy(), falls))
        if args.gait_trace:
            toe = np.array([data.xmat[b].reshape(3, 3)[:, 2] for b in feet]) @ yaw_rot
            gait_trace.append((data.qpos[:7].copy(), data.xpos[knees].copy(),
                               np.arctan2(toe[:, 1], toe[:, 0]),
                               mujoco.mj_geomDistance(model, data, *sole_collision, 0.30, None),
                               mujoco.mj_geomDistance(model, data, *thighs, 0.30, None)))
        foot_width.append((sim_time, (yaw_rot.T @ (data.xpos[feet[0]] - data.xpos[feet[1]]))[1]))
        pairs = {(data.contact.geom1[c], data.contact.geom2[c]) for c in range(data.ncon)}
        for i in range(2):
            down = any((a == ground and b in foot_geoms[i]) or (b == ground and a in foot_geoms[i]) for a, b in pairs)
            if down and not foot_down[i] and sim_time - segment_start > 2.0:
                touchdowns.setdefault(label, [0, 0])[i] += 1
            foot_down[i] = down
        if sim_time - segment_start > 2.0:
            tracking.setdefault(label, []).append((command, np.array([v[0], v[1], data.qvel[5]])))
        if step % 50 == 0:
            print(f't={sim_time:6.2f}s [{label}] cmd=({command[0]:+.2f},{command[1]:+.2f},{command[2]:+.2f}) '
                  f'meas=({v[0]:+.2f},{v[1]:+.2f},{data.qvel[5]:+.2f}) base_z={data.qpos[2]:.3f}')

    def physics_step():
        nonlocal sim_time, step, history, action, target, falls, smoothed_command, next_push
        nonlocal delayed_previous_target
        nonlocal max_lock_error
        nonlocal applied_push_force, displayed_external_force
        # Keep our generalized force separate from the viewer's mouse xfrc_applied.
        data.qfrc_applied[:] -= own_force_qfrc
        own_force_qfrc[:] = 0.
        if step % decimation == 0:
            delayed_previous_target = target.copy()
            policy_step()
        if args.push_velocity > 0 and sim_time >= next_push:
            name, (fx, fy) = push_directions[len(pushes) % 4]
            yaw_rot = rotation_matrix(yaw_quat(data.qpos[3:7]))  # push direction in the robot heading frame
            data.qvel[:3] += yaw_rot @ np.array([fx, fy, 0.0]) * args.push_velocity
            pushes.append([name, sim_time, False])
            next_push += args.push_interval
            print(f'[push] t={sim_time:.2f}s {name} {args.push_velocity:.2f} m/s')
        if args.push_force>0 and sim_time>=next_push:
            direction = args.push_direction
            if direction=='cycle':
                direction = ('forward','backward','left','right')[len(force_pulse.events)%4]
            force_pulse.start(sim_time,args.push_force,args.push_duration,direction,
                              rotation_matrix(yaw_quat(data.qpos[3:7])))
            next_push += args.push_interval
            print(f'[force] t={sim_time:.2f}s toward {direction}: {args.push_force:.1f} N '
                  f'x {args.push_duration:.2f} s = {args.push_force*args.push_duration:.1f} N s')
        if commands.virtual is not None:
            if commands.virtual.pop_cancel_push():
                force_pulse.cancel()
            push = commands.virtual.pop_push()
            if push is not None and force_pulse.current is None:
                direction,force_n,duration_s = push
                force_pulse.start(sim_time,force_n,duration_s,direction,rotation_matrix(yaw_quat(data.qpos[3:7])))
                print(f'[force] t={sim_time:.2f}s toward {direction}: {force_n:.1f} N x {duration_s:.2f} s')
            if commands.virtual.pop_reset():
                force_pulse.cancel()
                reset()
                history, action, smoothed_command = None, np.zeros(len(ISAAC_JOINTS)), None
                target = default_q.copy()
                delayed_previous_target = target.copy()
        applied_push_force = force_pulse.force(sim_time,args.sim_dt)
        mujoco.mj_applyFT(model,data,applied_push_force,np.zeros(3),data.xipos[force_body],force_body,own_force_qfrc)
        data.qfrc_applied[:] += own_force_qfrc
        displayed_external_force = applied_push_force+data.xfrc_applied[force_body,:3]
        q, dq = data.qpos[qpos_ids], data.qvel[qvel_ids]
        applied_target = delayed_previous_target if step % decimation < args.sim_delay_substeps else target
        data.ctrl[actuator_ids] = np.clip(kp * (applied_target - q) - kd * dq, -effort, effort)
        motor_currents = {} if args.peak_rated_limits else None
        for side, torque in ankle_adapter.ankle_torques(q,dq,applied_target, motor_currents=motor_currents).items():
            if motor_currents is not None:
                peak = np.max(np.abs(motor_currents[side][1])) * ankle_adapter.gain['Kt_Nm_per_A']
                torque = torque * min(1., 35. / max(peak, 1e-12))
            if args.ankle_joint_limit is not None:
                if args.ankle_joint_limit <= 0:
                    raise ValueError('Ankle joint torque cap must be positive')
                torque = torque * min(1., args.ankle_joint_limit / max(np.abs(torque).max(), 1e-12))
            data.ctrl[actuator_ids[ankle_adapter.ids[side]]] = torque
        data.ctrl[actuator_ids[locked]] = 0.0  # Lock reaction comes from the equality constraint.
        mujoco.mj_step(model, data)
        if args.gait_trace:
            ground_force = np.zeros(2)
            cross_leg_force = 0.
            thigh_pair_force = 0.
            for i, c in enumerate(data.contact):
                a, b = c.geom1, c.geom2
                if ((a in side_geoms[0] and b in side_geoms[1]) or
                        (b in side_geoms[0] and a in side_geoms[1])):
                    mujoco.mj_contactForce(model, data, i, contact_force)
                    cross_leg_force = max(cross_leg_force, float(contact_force[0]))
                    if a in thigh_ids and b in thigh_ids:
                        thigh_pair_force = max(thigh_pair_force, float(contact_force[0]))
                elif a in ground_geoms or b in ground_geoms:
                    for j, group in enumerate(foot_geoms):
                        if (a in group and b in ground_geoms) or (b in group and a in ground_geoms):
                            mujoco.mj_contactForce(model, data, i, contact_force)
                            ground_force[j] += contact_force[0]
            physics_trace.append((sim_time, ground_force, cross_leg_force, thigh_pair_force))
        if force_pulse.events and sim_time-force_pulse.events[-1]['time_s']<args.push_interval:
            event = force_pulse.events[-1]
            tilt = float(np.degrees(np.arccos(np.clip(rotation_matrix(data.qpos[3:7])[2,2],-1.,1.))))
            event['max_tilt_deg'] = max(event.get('max_tilt_deg',0.),tilt)
            event['min_base_height_m'] = min(event.get('min_base_height_m',float('inf')),float(data.qpos[2]))
            event['tilt_over_60deg'] = event.get('tilt_over_60deg',False) or tilt>60.
        if locked_positions:
            max_lock_error = max(max_lock_error, float(np.max(np.abs(data.qpos[qpos_ids[locked]] - default_q[locked]))))
        sim_time += args.sim_dt
        step += 1
        # On a scene the base can be high above the floor, so a fall is also a tilt beyond 60 deg.
        if data.qpos[2] < 0.6 or (args.scene is not None and rotation_matrix(data.qpos[3:7])[2, 2] < 0.5):
            falls += 1
            if pushes and sim_time - pushes[-1][1] < args.push_interval:
                pushes[-1][2] = True
            if force_pulse.events and sim_time-force_pulse.events[-1]['time_s']<args.push_interval:
                force_pulse.events[-1]['fell'] = True
            force_pulse.cancel()
            own_force_qfrc[:] = 0.
            print(f'[fall] t={sim_time:.2f}s base height {data.qpos[2]:.3f} m; resetting')
            reset()
            history, action, smoothed_command = None, np.zeros(len(ISAAC_JOINTS)), None
            target = default_q.copy()
            delayed_previous_target = target.copy()

    def draw_arrows(scene):
        # Commanded (green) and measured (blue) planar velocity, drawn on the ground under the base.
        yaw_rot = rotation_matrix(yaw_quat(data.qpos[3:7]))
        start = np.array([data.qpos[0], data.qpos[1], 0.02])
        scene.ngeom = 0
        for velocity, rgba in ((last_command, (0.2, 0.9, 0.3, 0.9)), (last_measured, (0.2, 0.5, 1.0, 0.9))):
            planar = yaw_rot @ np.array([velocity[0], velocity[1], 0.0])
            if np.linalg.norm(planar) < 0.02 or scene.ngeom >= scene.maxgeom:
                continue
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9),
                                np.array(rgba, dtype=np.float32))
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, 0.03, start, start + planar)
            scene.ngeom += 1

        if np.linalg.norm(displayed_external_force)>.1 and scene.ngeom<scene.maxgeom:
            geom = scene.geoms[scene.ngeom]
            start = data.xipos[force_body].copy()
            mujoco.mjv_initGeom(geom,mujoco.mjtGeom.mjGEOM_ARROW,np.zeros(3),np.zeros(3),np.zeros(9),
                                np.array([1.,.45,.08,1.],dtype=np.float32))
            mujoco.mjv_connector(geom,mujoco.mjtGeom.mjGEOM_ARROW,.045,start,start+displayed_external_force/200.)
            scene.ngeom += 1

    if args.headless:
        renderer = writer = None
        if args.record_video:
            import cv2
            args.record_video.parent.mkdir(parents=True,exist_ok=True)
            renderer=mujoco.Renderer(model,height=480,width=640)
            writer=cv2.VideoWriter(str(args.record_video),cv2.VideoWriter_fourcc(*'mp4v'),25.,(640,480))
            if not writer.isOpened():
                raise RuntimeError('Could not open MP4 video writer')
            camera=mujoco.MjvCamera()
            camera.type=mujoco.mjtCamera.mjCAMERA_TRACKING
            camera.trackbodyid=model.body('BASE_LINK').id
            camera.distance,camera.elevation,camera.azimuth=3.,-15.,135.
        try:
            next_frame=0.
            while duration is None or sim_time < duration:
                physics_step()
                if renderer is not None and sim_time+1e-9 >= next_frame:
                    renderer.update_scene(data,camera)
                    frame=cv2.cvtColor(renderer.render(),cv2.COLOR_RGB2BGR)
                    cv2.putText(frame,f't={sim_time:.1f}s  cmd={last_command[0]:+.2f},{last_command[1]:+.2f},{last_command[2]:+.2f}  falls={falls}',
                                (10,25),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA)
                    writer.write(frame)
                    next_frame += .04
                if duration is None and sim_time > 60:
                    break
        finally:
            if writer is not None:
                writer.release()
                renderer.close()
    else:
        import mujoco.viewer as mj_viewer
        from deploy.robots.themis_th02.sim2sim.grf_overlay import FootGRF
        overlay = FootGRF(mujoco, model, data, args.grf_m_per_bw) if args.grf or commands.virtual else None
        with mj_viewer.launch_passive(model, data, key_callback=commands.key) as viewer:
            if getattr(policy, 'is_depth', False):
                # Static ray surfaces live in their own group; keep the floor
                # and obstacles visible in the normal interactive viewer.
                viewer.opt.geomgroup[policy.world_group] = 1
            # Tracking camera: follows the base; mouse rotate / zoom / pan still work around it.
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = model.body('BASE_LINK').id
            viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 3.0, -15, 135
            wall_start = time.perf_counter()
            while viewer.is_running() and (duration is None or sim_time < duration):
                for _ in range(decimation):
                    physics_step()
                with viewer.lock():
                    draw_arrows(viewer.user_scn)
                    if overlay is not None and (commands.virtual.grf_visible() if commands.virtual is not None else args.grf):
                        overlay.draw(viewer.user_scn, data)
                text = force_pulse.describe(displayed_external_force)
                if args.push_velocity>0:
                    text += f'\nVelocity kick: {args.push_velocity:.2f} m/s (not a force in N)'
                if hasattr(viewer,'set_texts'):
                    viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150,mujoco.mjtGridPos.mjGRID_TOPRIGHT,
                                      'Push force\nOrange arrow: 1 m = 200 N',text))
                viewer.sync()
                if commands.virtual is not None:
                    if commands.virtual.closed:
                        break
                    commands.virtual.show(sim_time, last_command, last_measured, falls)
                    commands.virtual.show_push(text)
                    commands.virtual.update()
                lag = sim_time - (time.perf_counter() - wall_start)
                if lag > 0:
                    time.sleep(lag)

    if telemetry is not None:
        telemetry.close()
    if args.trace_npz:
        args.trace_npz.parent.mkdir(parents=True,exist_ok=True)
        names=('time','label','command','measured_velocity','joint_pos','joint_vel',
               'action','target','left_foot','right_foot','left_wrist','right_wrist','falls')
        arrays = {n: np.asarray([row[i] for row in trace]) for i, n in enumerate(names)}
        if args.gait_trace:
            for i, key in enumerate(('root_pose', 'knees', 'toe_heading_rad', 'foot_pair_dist_m', 'thigh_pair_dist_m')):
                arrays[key] = np.asarray([row[i] for row in gait_trace])
            for i, key in enumerate(('physics_time', 'foot_normal_force_N', 'cross_leg_normal_force_N',
                                     'thigh_pair_normal_force_N')):
                arrays[key] = np.asarray([row[i] for row in physics_trace])
        np.savez_compressed(args.trace_npz, **arrays, joint_names=np.asarray(ISAAC_JOINTS))
    print(f'\nfalls: {falls}')
    print(f'parallel-ankle feedback fallbacks: {ankle_adapter.invalid_observations}; ankle PD fallbacks: {ankle_adapter.invalid_motor}')
    if locked_positions:
        print(f'upper-body maximum lock error: {np.rad2deg(max_lock_error):.4f} deg '
              '(MuJoCo equality constraints have finite compliance)')
    if foot_width:
        w = np.array(foot_width)
        print(f'foot spacing: start {w[0, 1]:.3f} m, end {w[-1, 1]:.3f} m, '
              f'min {w[:, 1].min():.3f}, max {w[:, 1].max():.3f}')
    if pushes:
        summary = {name: [sum(p[2] for p in pushes if p[0] == name), sum(p[0] == name for p in pushes)]
                   for name, _ in push_directions}
        print(f'pushes {args.push_velocity:.2f} m/s, falls/pushes by direction: ' +
              ', '.join(f'{k} {v[0]}/{v[1]}' for k, v in summary.items()))
    print('mean measured velocity after the first 2 s of each segment (vx, vy, wz):')
    for label, samples in tracking.items():
        command = samples[0][0]
        measured = np.mean([m for _, m in samples], axis=0)
        print(f'  {label:22s} cmd=({command[0]:+.2f},{command[1]:+.2f},{command[2]:+.2f}) '
              f'meas=({measured[0]:+.3f},{measured[1]:+.3f},{measured[2]:+.3f})  '
              f'touchdowns L/R {touchdowns.get(label, [0, 0])}')
    if args.output_json:
        measurements = {
            label: {'command': samples[0][0].tolist(),
                    'mean_measured': np.mean([m for _, m in samples], axis=0).tolist(),
                    'sample_count': len(samples)} for label, samples in tracking.items()
        }
        result = {'policy': str(args.policy.resolve()), 'xml': str(args.xml.resolve()),
                  'duration_s': sim_time, 'falls': falls, 'automatic_resets': falls,
                  'tracking': measurements, 'physics_dt': args.sim_dt, 'policy_dt': POLICY_DT,
                  'joint_names': ISAAC_JOINTS, 'action_scale': args.action_scale,
                  'reference_inertia': args.reference_inertia, 'ankle_joint_limit_Nm': args.ankle_joint_limit,
                  'peak_rated_limits': args.peak_rated_limits,
                  'kp_scale': args.kp_scale, 'physics_engine': 'MuJoCo',
                  'upper_body_lock': {'enabled': args.lock_upper_body,
                                      'reference_angles_rad': locked_positions,
                                      'max_error_deg': float(np.rad2deg(max_lock_error)),
                                      'method': 'joint equality constraints; locked motor torque zero'},
                  'push_velocity': args.push_velocity, 'push_interval': args.push_interval,
                  'pushes': [{'direction': n, 'time_s': t, 'fell': f} for n, t, f in pushes],
                  'force_pushes': force_pulse.events,
                  'force_application': 'BASE_LINK COM; Newton force over finite simulation duration; heading fixed at onset',
                  'contact': args.contact,'friction': args.friction,
                  'scope': ('Approximate parallel-ankle sim2sim: fitted ankle and target transform; zero delay, '
                            'nominal gains, MuJoCo contacts, no PhysX velocity-limit constraints.'),
                  'ankle_feedback_fallbacks': ankle_adapter.invalid_observations,
                  'ankle_pd_fallbacks': ankle_adapter.invalid_motor,
                  'thigh_pair_collision': args.thigh_pair_collision,
                  'leg_self_collisions': args.leg_self_collisions}
        if getattr(policy, 'is_depth', False):
            result['depth_policy'] = policy.diagnostics()
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        if getattr(policy, 'is_depth', False):
            np.savez_compressed(args.output_json.with_suffix('.depth.npz'), depth_m=policy.last_frame)
        args.output_json.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
