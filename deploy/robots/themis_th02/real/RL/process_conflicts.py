"""Conservative known-writer check; does not prove exclusive access to shared memory."""
import os
from pathlib import Path

MODULES = frozenset({'RL.entry', 'RL.controller', 'RL.initialize', 
    'Play.Control.control_manager', 'Play.Locomotion.locomotion_manager',
    'Play.Locomotion.locomotion_planner', 'Play.Navigation.command_manager',
    'Play.Navigation.navigation_manager', 'Play.Command.command_manager',
    'Play.Manipulation.manipulation_manager', 'Startup.run_estimation',
    'Play.Others.initialize', 'Play.Others.initialize_from_chair',
    'Startup.reset_memory',
})
EXECUTABLES = frozenset(x.rsplit('.', 1)[-1] for x in MODULES) | {'initialize_no_fingers'}


def is_rl_writer_module(token):
    parts = token.split('.')
    return (len(parts) >= 2 and (parts[0] == 'RL' or parts[0].startswith('RL_'))
            and parts[-1] in {'entry', 'controller', 'initialize', 'initialize_no_fingers'})


class ConflictingControl(RuntimeError):
    pass


def scan(proc=Path('/proc')):
    found = []
    for item in proc.iterdir():
        if not item.name.isdigit() or int(item.name) == os.getpid():
            continue
        try:
            raw = (item / 'cmdline').read_bytes()
        except FileNotFoundError:
            continue  # process exited while inspecting /proc
        except OSError as exc:
            raise ConflictingControl(f'cannot inspect PID {item.name}: {exc}') from exc
        args = [v.decode('utf-8', 'replace') for v in raw.split(b'\0') if v]
        if not args:
            continue
        # Check exact module tokens and executable/script basenames; never substring-match.
        if any(a in MODULES or is_rl_writer_module(a) or Path(a).name.removesuffix('.py') in EXECUTABLES for a in args):
            found.append((int(item.name), args))
    return found


def require_no_conflicts():
    found = scan()
    if found:
        raise ConflictingControl('Possible MPC/initialization writer processes: ' + repr(found))
