"""Read-only preflight. No simulator, hardware interface, or network access."""
import argparse, hashlib, importlib.util, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--mode", choices=["files","train","sim"], default="files")
a = p.parse_args()
missing = []
for name in ("assets/themis_th02/usd/TH02-A7.usd", "assets/themis_th02/mjcf/themis.xml",
             "data/motions/themis_28dof/amp/manifest.yaml",
             "vendor/rsl_rl/runners/amp_runner.py","vendor/legged_lab/envs/manager_based_amp_env.py"):
    if not (ROOT/name).is_file(): missing.append(name)
for line in (ROOT/"SHA256SUMS").read_text(encoding="utf-8").splitlines():
    digest, rel = line.split("  ",1)
    f = ROOT/rel
    if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != digest: missing.append(rel+" (missing or hash mismatch)")
mods = {"files":[], "train":["isaacsim","isaaclab","isaaclab_rl","torch","tensordict","numpy","yaml","tensorboard"],
        "sim":["torch","numpy","onnxruntime","mujoco","matplotlib","yaml"]}[a.mode]
for m in mods:
    if importlib.util.find_spec(m) is None: missing.append("Python package "+m)
if missing:
    print("FAIL:", *missing, sep="\n"); sys.exit(1)
print("PASS: repository files and requested dependency discovery; no simulator launched.")
