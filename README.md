# THEMIS Lab

Reinforcement learning locomotion for the 28-DoF THEMIS humanoid robot, using Isaac Lab, PPO and Adversarial Motion Priors (AMP). Supports velocity tracking, standing, omnidirectional walking, parallel-ankle actuation, ONNX export and MuJoCo sim-to-sim visualization.

[中文说明](README_CN.md)

## Installation

Clone this repository, install Git LFS and download the robot assets and motion data.

```bash
git lfs install
git lfs pull
```

### Training (Linux)

Ubuntu 22.04+, an NVIDIA CUDA GPU (24 GB recommended), Python 3.11, Isaac Sim 5.1.0 and Isaac Lab v2.3.1. See the [Isaac Lab installation guide](https://isaac-sim.github.io/IsaacLab/v2.3.1/source/setup/installation/pip_installation.html) for driver and system requirements.

Run the commands from the repository root:

```bash
conda create -n themis_rl python=3.11 -y
conda activate themis_rl
python -m pip install --upgrade pip
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
git clone --branch v2.3.1 https://github.com/isaac-sim/IsaacLab.git ../IsaacLab
(cd ../IsaacLab && ./isaaclab.sh --install none)
python -m pip install -r requirements-train.txt
python -m pip install -e .
```

Complete NVIDIA's license and first-start prompts yourself. The first training launch also needs access to the official Isaac Sim 5.1 assets (including the default ground plane). Do not replace the bundled AMP implementation with an incompatible version of RSL-RL.

### MuJoCo (Linux or Windows)

```bash
conda create -n themis_sim python=3.11 -y
conda activate themis_sim
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-mujoco.txt
python -m pip install -e .
```

Isaac Sim is not required for MuJoCo inference. An OpenGL display is required for the interactive viewer. For optional headless video recording, install opencv-python==4.11.0.86 in the MuJoCo environment; ordinary playback does not require OpenCV.

## Motion data

AMP uses retargeted reference motions in `data/motions/themis_28dof/amp/`. The dataset contains robot joint trajectories and their sampling weights in `manifest.yaml`.

To use your own human-motion data, retarget it to THEMIS, export the compatible motion files into this directory and update the manifest. See [Motion data format](docs/data.md) for the required fields, coordinate conventions and dataset attribution.

## Train

```bash
python scripts/train.py
```

The default task is `themis_rl`, with 4096 parallel environments, 14000 PPO iterations and a checkpoint every 50 iterations. Training is headless and starts from random weights unless a checkpoint is supplied. Results are saved in a timestamped run directory under `outputs/`.

To change training settings:

```bash
python scripts/train.py --num-envs 2048 --iterations 14000 --output outputs/themis_rl
```

Reduce the number of environments to fit your GPU. The standard checkpoint interval of 50 requires around 5.4 GB for 14000 updates, excluding logs and caches.

To resume from your own saved model (change the path to match your run):

```bash
python scripts/train.py --checkpoint outputs/themis_rl/model_4999.pt
```

For all available arguments:

```bash
python scripts/train.py -h
```

## Export

Export a trained checkpoint to ONNX. Replace the example checkpoint path with your own.

```bash
python scripts/export.py --checkpoint outputs/themis_rl/model_4999.pt --output outputs/themis_rl/policy.onnx
```

Keep the generated `policy.training.json` next to the ONNX file. It records the observation and actuator configuration used by the sim-to-sim viewer.

## Play (Sim-to-Sim)

```bash
python scripts/play.py outputs/themis_rl/policy.onnx
```

The virtual joystick and ground-reaction-force (GRF) visualization are enabled by default. Use the control panel to adjust the command or toggle the force arrows. The default command limits are 0.8 m/s forward/backward, 0.6 m/s lateral and 0.6 rad/s yaw; the initial joystick sliders are 0.6, 0.4 and 0.5 respectively.

MuJoCo playback uses a nominal actuator model and is not a certification of real-robot safety.

## Real robot (Sim-to-Real)

The reference deployment interface is in `deploy/robots/themis_th02/real/RL/`. It requires the compatible THEMIS hardware SDK, motor/IMU interfaces and a separately reviewed model and hardware configuration. Follow the [deployment guide](docs/real_robot.md).

To select a different approved model, put its ONNX and reviewed deployment metadata in the robot's `RL/policies/` directory and update `policy_path` in `RL/config.json`.

Run the read-only preflight from the vendor project root before any hardware operation:

```bash
python3 -m RL.entry --check --details
```

Only qualified operators with the required physical safety equipment and verified hardware configuration should use the real-robot launcher.

## Acknowledgements

This project builds on [Isaac Lab](https://github.com/isaac-sim/IsaacLab), [LeggedLab](https://github.com/Roboparty/legged_lab), [RSL-RL](https://github.com/leggedrobotics/rsl_rl) and [MuJoCo](https://github.com/google-deepmind/mujoco). See the individual third-party licenses in `vendor/`. Public redistribution of robot assets, trained policies and retargeted data requires the respective rights holders' approval.

## License

The original THEMIS Lab software and documentation are licensed under the [MIT License](LICENSE). Third-party code retains its original licenses (see [vendor/README.md](vendor/README.md)). Robot assets, motion data, model weights and external SDK components are governed by their respective rights holders' terms and are not relicensed by this notice.
