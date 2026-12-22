"""Export a feed-forward locomotion ActorCritic to a verified CPU ONNX policy."""
import argparse
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "source"), str(ROOT / "vendor")]


def agent_config(checkpoint, override):
    import yaml
    from themis_lab.tasks.locomotion.agents.ppo_amp_cfg import get_agent_cfg

    if override is None:
        for path in (checkpoint.parent / "params/agent.yaml", checkpoint.parent / "agent.yaml"):
            if path.is_file():
                override = path
                break
    if override is None:
        print("Using the project agent configuration (ppo_amp_cfg.py)")
        return get_agent_cfg()
    print(f"Using agent configuration {override}")
    return yaml.safe_load(override.read_text(encoding="utf-8"))


def export(checkpoint, output, config_path):
    import numpy as np
    import onnxruntime as ort
    import torch
    from rsl_rl.modules import ActorCritic
    from tensordict import TensorDict

    cfg = agent_config(checkpoint, config_path)
    policy_cfg = dict(cfg["policy"])
    groups = cfg["obs_groups"]
    if policy_cfg.pop("class_name") != "ActorCritic" or any(len(groups[g]) != 1 for g in ("policy", "critic")):
        raise ValueError("Exporter expects a feed-forward ActorCritic and one observation group per network")
    actor_key, critic_key = groups["policy"][0], groups["critic"][0]
    for key in ("actor_obs_normalization", "critic_obs_normalization"):
        if policy_cfg.get(key) is None:
            policy_cfg[key] = bool(cfg.get("empirical_normalization"))
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state_dict"]
    obs_size = state["actor.0.weight"].shape[1]
    critic_size = state["critic.0.weight"].shape[1]
    last_linear = 2 * len(policy_cfg["actor_hidden_dims"])
    action_size = state[f"actor.{last_linear}.weight"].shape[0]
    if policy_cfg.get("state_dependent_std"):
        action_size //= 2
    obs = TensorDict(
        {actor_key: torch.zeros(1, obs_size), critic_key: torch.zeros(1, critic_size)},
        batch_size=[1],
    )
    model = ActorCritic(obs, groups, action_size, **policy_cfg).eval()
    model.load_state_dict(state, strict=True)

    class InferencePolicy(torch.nn.Module):
        def __init__(self, policy):
            super().__init__()
            self.policy = policy

        def forward(self, obs):
            return self.policy.act_inference({actor_key: obs})

    actor = InferencePolicy(model).eval()
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".onnx", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with torch.inference_mode():
            torch.onnx.export(
                actor, (obs[actor_key],), str(temporary), opset_version=17, dynamo=False,
                input_names=["obs"], output_names=["actions"],
                dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
            )
            session = ort.InferenceSession(temporary.read_bytes(), providers=["CPUExecutionProvider"])
            sample = torch.randn(64, obs_size, generator=torch.Generator().manual_seed(42))
            max_error = 0.0
            for batch in (obs[actor_key], sample):
                actions = session.run(["actions"], {"obs": batch.numpy()})[0]
                expected = actor(batch).numpy()
                error = float(np.abs(actions - expected).max())
                if actions.shape != (len(batch), action_size) or not np.isfinite(error) or error > 1e-4:
                    raise ValueError(f"ONNX parity check failed: shape={actions.shape}, max_abs_error={error}")
                max_error = max(max_error, error)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"{output} | obs[batch,{obs_size}] -> actions[batch,{action_size}] | max_abs_error={max_error:.8g}")
    if (obs_size, action_size) == (490, 28):
        from deploy.robots.themis_th02.policy_contract import export_training_contract
        export_training_contract(checkpoint, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="RSL-RL .pt checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="Output .onnx file")
    parser.add_argument("--agent-config", type=Path, help="Override automatic lookup of the checkpoint's agent.yaml")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".onnx":
        parser.error("--output must be an .onnx file")
    export(args.checkpoint, args.output, args.agent_config)
