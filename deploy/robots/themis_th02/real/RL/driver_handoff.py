"""Experimental read-only IO ownership check, not a hardware interlock."""
import os
from pathlib import Path
from .process_conflicts import ConflictingControl, scan as scan_conflicts

REQUIRED_IO = ('bear_right_leg', 'bear_left_leg', 'bear_right_arm',
               'bear_left_arm', 'bear_head', 'sense')
FORBIDDEN_FLAGS = ('simulation', 'estimation', 'control', 'locomotion_manager',
                   'locomotion_planner', 'manipulation', 'command', 'posture', 'auxiliary')


def snapshot(states, proc=Path('/proc')):
    conflicts = scan_conflicts(proc)
    if conflicts:
        raise ConflictingControl(f'other known controllers are running: {conflicts}')
    missing = [k for k in REQUIRED_IO if k not in states or float(states[k][0]) != 1]
    active = [k for k in FORBIDDEN_FLAGS if k not in states or float(states[k][0]) != 0]
    if missing or active:
        raise ConflictingControl(f'invalid vendor thread states: missing={missing}, conflicts_or_unknown={active}')
    found = {'Startup.run_bear': [], 'Startup.run_sense': []}
    for item in proc.iterdir():
        if not item.name.isdigit() or int(item.name) == os.getpid():
            continue
        try:
            args = (item / 'cmdline').read_bytes().split(b'\0')
            for module in found:
                if module.encode() in args:
                    stat = (item / 'stat').read_text()
                    fields = stat[stat.rfind(')') + 2:].split()
                    if fields[0] != 'Z':
                        found[module].append((int(item.name), fields[19]))
        except (FileNotFoundError, ProcessLookupError):
            continue
        except (OSError, IndexError, ValueError) as exc:
            raise ConflictingControl(f'cannot inspect process {item.name}: {exc}') from exc
    if len(found['Startup.run_bear']) != 5 or len(found['Startup.run_sense']) != 1:
        raise ConflictingControl(f'expected 5 BEAR drivers and 1 IMU driver: {found}')
    return {key: tuple(sorted(value)) for key, value in found.items()}


def unchanged(expected, states, proc=Path('/proc')):
    current = snapshot(states, proc)
    if current != expected:
        raise ConflictingControl(f'driver identities changed: expected={expected}, actual={current}')
    return current
