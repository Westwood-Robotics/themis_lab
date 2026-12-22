# Motion data format

The AMP dataset is stored in `data/motions/themis_28dof/amp/`. Each motion is a trusted joblib/pickle dictionary and the manifest maps the stem of each filename to its sampling weight. The loader normalizes positive weights.

## Retargeting your own data

1. Obtain motion data with appropriate usage and redistribution rights.
2. Retarget the motion to the THEMIS robot geometry and joint ordering. Review contact consistency, joint limits and motion quality.
3. Export each retargeted trajectory as `clip_name.pkl` using the schema below.
4. Add an entry in `manifest.yaml`. Remove entries for files you no longer intend to use. Train with the updated manifest.

| Field | Meaning |
| --- | --- |
| `fps` | Frames per second (positive) |
| `loop_mode` | Loop behavior used by the animation manager (match the supplied examples) |
| `root_pos` | Base world position, shape (frames, 3), metres |
| `root_rot` | Base quaternion, shape (frames, 4), wxyz |
| `dof_pos` | Robot joint angles, shape (frames, 28), radians, training joint order |
| `key_body_pos` | Key body positions in world coordinates, shape (frames, key bodies, 3), metres |

Each array must be finite; all frame counts must agree and there must be at least two frames. The loader computes velocities from the trajectory. Match joint and key-body order to `source/themis_lab/tasks/locomotion/robots/themis_th02/robot.py`, the observation definitions and the supplied clips. See `vendor/legged_lab/managers/motion_data_manager.py` for the exact load and interpolation conventions. Do not substitute a human skeleton trajectory directly for a robot joint trajectory.

Example manifest entry:

```yaml
clips:
  clip_name:
    weight: 1.0
    source: custom
```

Only load pickle files from trusted sources.

## Data attribution

Reference motion sources: [CMU Motion Capture](http://mocap.cs.cmu.edu/) and [LaFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset), alongside a synthetic standing motion. The source names are retained in the manifest. Observe the applicable source and derivative-data terms.

The SHA256SUMS file describes the shipped repository. If you intentionally replace motions, the original data checksums no longer describe your modified dataset; verify your own dataset and record its hashes separately.
