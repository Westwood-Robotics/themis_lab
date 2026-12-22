# THEMIS RL deployment

See the [real-robot deployment guide](../../../../../docs/real_robot.md).

This directory is a reference integration for a compatible vendor SDK. The integrator must review and supply the local `deployment_review.json`, compatible vendor files, calibration and model metadata before use. No policy is included or selected.

To switch between separately approved policies, place the ONNX and its corresponding deployment sidecar under `RL/policies/` and set `policy_path` in `RL/config.json`, for example:

```json
"policy_path": "policies/policy.onnx"
```

From the vendor project root, check the entire configuration before starting any driver:

```bash
python3 -m RL.entry --check --details
```

After independent hardware review, a qualified operator with physical support and emergency stop may follow the controlled launcher:

```bash
bash RL/bootup_rl_ground.sh
```

Do not bypass an unsuccessful check, run concurrent controllers or substitute unreviewed hardware parameters. Logs stay in `RL/logs/`.
