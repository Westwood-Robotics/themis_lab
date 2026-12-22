# Third-party source

The bundled LeggedLab and RSL-RL implementations supply the AMP environment, motion-data loader, policy/discriminator networks and PPO training loop. Use these exact snapshots with the pinned dependencies in the main README.

| Source | Upstream project | Bundled snapshot SHA-256 |
| --- | --- | --- |
| legged_lab | [legged_lab](https://github.com/Roboparty/legged_lab) | 27cdbe2a2742fa07fc94412ae8b60043fe010b579deabcd6457c70cd89f23974 |
| rsl_rl | [rsl_rl](https://github.com/leggedrobotics/rsl_rl) | 140db7095a42fe42105b43a799b2ca75ec61efeb0249690f7424ac34b6431eb2 |

The snapshot digest is computed over a sorted list of relative paths and each file's SHA-256. The root SHA256SUMS records each shipped file. The exact upstream Git revisions of these copied and adapted sources were not preserved, so no upstream commit is claimed. Do not substitute an arbitrary upstream installation.

Keep the individual LICENSE files and RSL-RL dependency notices when redistributing.
