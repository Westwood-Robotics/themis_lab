"""Portable THEMIS ONNX viewer; assets and imports are relative to this checkout."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "source")]

def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("model", nargs="?", help="ONNX path, relative to the repository or current directory")
    p.add_argument("--policy", help="ONNX path (alternative to positional model)")
    p.add_argument("--legacy-physics", action="store_true", help="Allow legacy models without saved nominal training contract")
    p.add_argument("--viewer-help", action="store_true", help="Show all lower-level viewer options")
    a, extra = p.parse_known_args()
    if a.viewer_help:
        from deploy.robots.themis_th02.sim2sim import run
        sys.argv = [sys.argv[0], "--help"]
        return run.main()
    if bool(a.model) == bool(a.policy):
        p.error("Provide exactly one ONNX policy path")
    model = Path(a.model or a.policy)
    if not model.is_absolute() and not model.is_file():
        model = ROOT / model
    model = model.resolve()
    if model.suffix.lower() != ".onnx" or not model.is_file():
        p.error("ONNX policy does not exist: " + str(model))
    contract = model.with_suffix(".training.json")
    if contract.exists():
        c = json.loads(contract.read_text(encoding="utf-8"))
        if c.get("schema") != "themis-training-contract-v1" or c.get("sha256") != hashlib.sha256(model.read_bytes()).hexdigest():
            p.error("Training contract schema or policy hash mismatch")
        if (c.get("observation_size"), c.get("action_size"), c.get("policy_dt"), c.get("history")) != (490,28,.02,5):
            p.error("Unsupported policy contract")
    elif not a.legacy_physics:
        p.error("Missing .training.json; export it with scripts/export.py, or explicitly use --legacy-physics")
    else:
        c = None
    from deploy.robots.themis_th02.sim2sim import run
    if c is not None:
        if c["joint_order"] != run.ISAAC_JOINTS or c["action_scale"] != .5:
            p.error("Joint order or action scale mismatch")
        reference = json.loads((ROOT / "assets/themis_th02/actuation/joint_control.json").read_text(encoding="utf-8"))
        if c["default_q"] != reference["default_q"]:
            p.error("Policy neutral pose differs from this observation builder")
        # Use the nominal non-ankle gains/effort from the exported training configuration.
        # Ankle control stays in motor coordinates (adapter kinematics, not joint torque PD).
        ag = json.loads((ROOT / "assets/themis_th02/actuation/ankle_motor_gains.json").read_text(encoding="utf-8"))["ankle_current_gain"]
        overrides = {}
        for n in run.ISAAC_JOINTS:
            if n.startswith("ANKLE_"):
                if c["kp"][n] != ag["kp_A_per_rad"] or c["kd"][n] != ag["kd_A_per_rad_s"]:
                    p.error("Ankle motor gains differ from this adapter; review before playing")
            else:
                lim = c["nominal_actuator_limits"][n]
                overrides[n] = (c["kp"][n], c["kd"][n], lim["effort_limit_sim"], lim["armature"])
        run.MOTORS = {**overrides, **run.MOTORS}
        print("Nominal non-ankle gains/limits loaded from training contract; parallel ankle adapter and fixed nominal delay are a sim-to-sim approximation.", flush=True)
    def present(key):
        return any(x == key or x.startswith(key+"=") for x in extra)
    for flag in ["--reference-inertia","--peak-rated-limits"]:
        if not present(flag): extra.append(flag)
    if not any(present(k) for k in ("--leg-self-collisions","--no-leg-self-collisions","--thigh_pair_collision")):
        extra.append("--leg-self-collisions")
    if not present("--sim_delay_substeps"):
        extra += ["--sim_delay_substeps","2"]
    sys.argv = [sys.argv[0],"--policy",str(model),*extra]
    run.main()

if __name__ == "__main__":
    main()
