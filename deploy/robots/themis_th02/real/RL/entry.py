"""--check is read only; --run is restricted to the owned ground launcher."""
import argparse
import ast
import os
from pathlib import Path
import sys
from .config import HERE,load_profile
from .policy import load


def check(root,detailed=False):
    from .vendor_check import verify
    verify(root)
    tree = ast.parse((root/'Play/config.py').read_text())
    assignments = [n for n in tree.body if isinstance(n,ast.Assign)
                   and any(getattr(t,'id','') == 'SIMULATION' for t in n.targets)]
    if len(assignments) != 1 or ast.literal_eval(assignments[0].value) is not False:
        raise ValueError('Play/config.py must explicitly set SIMULATION=False')
    policy,manifest = load()
    prof = load_profile()
    from .controller import joint_speed_guard_limits
    from .gains import motor_gains,table
    limits = joint_speed_guard_limits(prof,manifest['version'])
    motor_gains(prof['gain_scale'],prof.get('leg_gain_divisor'))
    print(f"Policy: {manifest['path']} | SHA256 {manifest['sha256'][:16]}... | 490 -> 28, 50 Hz")
    print(f"Command cap vx/vy/wz: {prof['max_command']} | config: RL/config.json")
    if detailed:
        from .joints import JOINTS
        print('Speed FAULT guards [rad/s]: '+', '.join(f'{n}={v:g}' for n,v in zip(JOINTS,limits)))
        print(table(prof['gain_scale'],prof.get('leg_gain_divisor')))
    print('CHECK PASSED')
    return policy,manifest,prof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--check',action='store_true')
    choice.add_argument('--run',action='store_true')
    parser.add_argument('--details',action='store_true',help='Print all 28 gains and speed guards')
    parser.add_argument('--c0',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--profile',choices=['test'],default='test')
    parser.add_argument('--control',choices=['gamepad'],default='gamepad')
    parser.add_argument('--root',type=Path,default=HERE.parent)
    args = parser.parse_args()
    if args.run:
        from .owned_process import read,live,ancestor
        owner,controller = read('launcher'),read('controller')
        if (not args.c0 or owner.get('script') != 'bootup_rl_ground.sh' or not live(owner)
            or not ancestor(owner['pid']) or controller['pid'] != os.getpid() or not live(controller)):
            raise PermissionError('Run through bash RL/bootup_rl_ground.sh')
    policy,manifest,prof = check(args.root.resolve(),args.details)
    if args.run:
        from .controller import run
        return 0 if run(policy,manifest,prof,args.control) else 3
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError,PermissionError,RuntimeError,OSError) as exc:
        print(f'REFUSED: {exc}',file=sys.stderr,flush=True)
        sys.exit(2)
