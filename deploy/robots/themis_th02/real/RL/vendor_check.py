"""Fail closed unless this reviewed candidate is used on the requested branch."""
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent


def verify(root):
    root = Path(root).resolve()
    review_path = HERE / 'deployment_review.json'
    if not review_path.is_file():
        raise PermissionError('Missing local reviewed hardware integration configuration')
    review = json.loads(review_path.read_text(encoding='utf8'))
    reviewed_branch = review.get('branch')
    reviewed_base = review.get('base_commit')
    if (not isinstance(reviewed_branch, str) or not reviewed_branch.strip()
            or not isinstance(reviewed_base, str) or len(reviewed_base) != 40
            or any(ch not in '0123456789abcdef' for ch in reviewed_base)):
        raise PermissionError('Invalid reviewed branch or base commit')
    try:
        branch = subprocess.run(['git', '-C', str(root), 'symbolic-ref', '--quiet', '--short', 'HEAD'],
                                check=True, capture_output=True, text=True).stdout.strip()
        if branch != reviewed_branch:
            raise PermissionError(f'Expected branch {reviewed_branch}, got {branch!r}')
        subprocess.run(['git', '-C', str(root), 'merge-base', '--is-ancestor', reviewed_base, 'HEAD'],
                       check=True, capture_output=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise PermissionError('Cannot confirm requested branch and reviewed base commit') from exc
    expected = json.loads((HERE / 'assets/vendor_reference.json').read_text(encoding='utf8'))
    changed = []
    for name, digest in expected.items():
        path = root / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            changed.append(name)
    if changed:
        raise PermissionError('Vendor files differ from reviewed snapshot: ' + ', '.join(changed))
    schema = json.loads((HERE / 'assets/shared_schema.json').read_text(encoding='utf8'))
    if schema['source_sha256'] != expected['Startup/memory_manager.py']:
        raise PermissionError('Direct adapter schema does not match reviewed vendor source')
