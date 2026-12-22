# Real robot deployment

The `deploy/robots/themis_th02/real/RL/` directory is a reference interface for the existing THEMIS vendor runtime, not standalone firmware or a complete hardware SDK.

## Requirements

A compatible vendor installation must supply its motor drivers, shared-memory ABI, IMU, gamepad, calibration, initialization and physical E-stop. Install the Python packages required by that reviewed vendor runtime (NumPy, ONNX Runtime, posix_ipc, LCM, matplotlib for plotting) and screen if required by the launcher.

Do not copy calibration constants or assume that another robot has identical encoder offsets. The included software does not establish hardware compatibility or safety.

## Configure

1. Stage the RL package in the vendor project root only after the hardware integrator reviews the shared-memory layout, actuator units and joint order, limits, gains, initial pose, initialization and driver compatibility.
2. The maintainer must provide a local `RL/deployment_review.json` based on the reviewed vendor branch and reviewed ancestor commit. The example file is a schema, not authorization. Vendor source fingerprints in `RL/assets/vendor_reference.json` and the shared-memory schema must be independently verified against the compatible installation. Do not regenerate fingerprints simply to suppress a failed check.
3. Place a separately reviewed ONNX policy and matching real-deployment `.json` sidecar into `RL/policies/`. In `RL/config.json`, set `policy_path` to the relative filename:

```json
"policy_path": "policies/policy.onnx"
```

The real-deployment sidecar is separate from the sim-to-sim `.training.json`: it must contain the reviewed policy SHA-256, the corresponding contract marker and independently determined speed fault guards for all 28 joints. Do not infer them from a training hyperparameter.

The literal contract marker in RL/config.py is part of the compatibility protocol; keep it unchanged. A freshly exported policy must not be tagged as compatible until the hardware integrator has reviewed its layout and limits.

## Preflight and operation

From the vendor project root run the read-only check:

```bash
python3 -m RL.entry --check --details
```

Any integrity, process conflict, calibration or readiness failure must be resolved before proceeding. Qualified operators may use the launcher after the complete hardware and safety review, with a load-rated gantry, clear operating area and physical emergency stop:

```bash
bash RL/bootup_rl_ground.sh
```

Follow the actual launcher prompts and operator safety procedures. Never bypass a refusal, change safety limits for an unverified model, or run competing controllers. Local logs are under `RL/logs/` and should not be distributed with source code.
