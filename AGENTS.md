# Agent guide

This project trains command-conditioned THEMIS humanoid locomotion with Isaac Lab, PPO and AMP.

## Reproduce and troubleshoot

- Read README.md first. Use Linux for training and Linux or Windows for MuJoCo. Run commands from the repository root. Keep all paths portable; never rely on a developer's absolute paths or private server credentials.
- Check Git LFS assets are present; if a model or asset is only an LFS pointer, ask the user to authenticate if required, then run git lfs pull. Do not create or reuse a token without permission.
- Follow the pinned installation commands. Detect installed CUDA, driver, Python and Isaac versions before changing an existing environment. Ask the user to accept licenses or initiate any action that may consume paid compute; do not auto-accept.
- Default command: python scripts/train.py. Task themis_rl, 4096 environments, 14000 updates, checkpoint interval 50. Use --num-envs to fit available VRAM. Preserve observation/action order, actuator mapping, control timestep and reward/curriculum values unless explicitly requested to change them. New runs must use a new output directory. Never overwrite another run.
- From scratch is the default. Resume only using --checkpoint with a trusted checkpoint and retain its params directory. Training logs and checkpoints are under outputs/ and must not be automatically published.
- To adapt reference motions, read docs/data.md, verify the 28-DoF ordering, quaternion convention, frame rate, key-body ordering and manifest entries. Retargeted motions are in data/motions/themis_28dof/amp/. Do not load arbitrary untrusted pickle files.
- Export using scripts/export.py with --checkpoint and --output. Keep the generated .training.json beside the ONNX, verify its SHA and numerical parity, and use python scripts/play.py PATH/TO/policy.onnx for MuJoCo. Use headless playback for remote evaluation. Compare actual speed, falls, drift, stopping, foot separation and contact forces; do not equate simulated metrics with real-robot measurements.
- For offline sanity checks, use python scripts/train.py -h, python scripts/export.py -h and python scripts/check_install.py --mode files. A short native simulator check is optional when explicitly authorized; do not assume expensive training is approved.
- Real robot: read docs/real_robot.md. Only a compatible reviewed vendor SDK and independently approved deployment metadata may be used. The .training.json is not real deployment authorization. Do not automatically run drivers, calibration, initialization, policy control or any motor operation. Do not weaken safety checks, generate guessed fault guards or rehash vendor files to silence a refusal. Qualified operators retain control of all hardware actuation and emergency procedures.
- Do not publish robot data, calibration, driver code, model checkpoints, logs, or secrets without rights-holder approval. Keep third-party notices and licenses intact.
- Report commands actually executed, observed results and unverified steps. Do not claim fresh-machine or hardware validation based only on static checks.
