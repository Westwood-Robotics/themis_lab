"""Export saved training settings without loading Isaac or contacting hardware."""
import hashlib
import json
from pathlib import Path
import re


def export_training_contract(checkpoint, output):
    import yaml
    root = Path(__file__).resolve().parents[3]
    saved = checkpoint.parent / 'params/env.yaml'
    if not saved.is_file():
        print('Legacy export: no saved env.yaml; no training contract was invented.')
        return
    cfg = yaml.load(saved.read_text(encoding='utf-8'), Loader=yaml.BaseLoader)
    action = cfg['actions']['joint_pos']
    reference = json.loads((root / 'assets/themis_th02/actuation/joint_control.json').read_text())
    names = reference['isaac_joints']
    if set(action['offset']) != set(names) or action['joint_names'] != ['.*']:
        raise ValueError('TH02 exporter needs the audited complete 28-joint action layout')
    policy = cfg['observations']['policy']
    terms = ['base_ang_vel', 'root_local_rot_tan_norm', 'velocity_commands',
             'joint_pos', 'joint_vel', 'actions', 'gait_phase']
    actual = [k for k, v in policy.items() if isinstance(v, dict) and 'func' in v]
    if actual != terms or int(policy['history_length']) != 5:
        raise ValueError('Unrecognized observation layout; do not label it as the 490 contract')
    drives = cfg['scene']['robot']['actuators']
    kp, kd, limits = {}, {}, {}
    for name in names:
        matched = [d for d in drives.values() if any(re.fullmatch(p, name) for p in d['joint_names_expr'])]
        if len(matched) != 1:
            raise ValueError(f'Ambiguous actuator for {name}')
        drive = matched[0]
        def value(key):
            v = drive.get(key)
            if isinstance(v, dict):
                found = [x for p, x in v.items() if re.fullmatch(p, name)]
                if len(found) != 1:
                    raise ValueError(f'Ambiguous {key} for {name}')
                v = found[0]
            return None if v in (None, 'null') else float(v)
        kp[name], kd[name] = value('stiffness'), value('damping')
        limits[name] = {k: value(k) for k in ('effort_limit_sim', 'velocity_limit_sim', 'armature')}
        limits[name]['effort_unit'] = 'joint_Nm' if not name.startswith('ANKLE') else 'joint_envelope_Nm_NOT_motor_rating'
    metadata = dict(schema='themis-training-contract-v1', sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        source_env_sha256=hashlib.sha256(saved.read_bytes()).hexdigest(), joint_order=names,
        joint_order_basis='audited_TH02_articulation_contract',
        policy_dt=float(cfg['sim']['dt'])*int(cfg['decimation']), history=5,
        observation_terms=terms, observation_size=490, action_size=28, previous_action='raw_actor_output',
        history_order='oldest_first_per_term', default_q={n: float(action['offset'][n]) for n in names},
        action_scale=float(action['scale']), kp=kp, kd=kd,
        gain_units='non_ankle:Nm/rad,Nm*s/rad;ankle:per_motor_A/rad,A*s/rad',
        target_clip={n: [float(x) for x in action['clip'][n]] for n in names},
        action_delay_substeps=[int(action['min_delay_substeps']), int(action['max_delay_substeps'])],
        nominal_actuator_limits=limits,
        actuator_cfg=drives, commands=cfg['commands'],
        note='Training nominal settings, not speed FAULT guards or a hardware thermal certificate; never auto-write motor settings.')
    destination = output.with_suffix('.training.json')
    destination.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Training contract: {destination}')
