"""Train a locomotion policy in an Isaac Lab Python environment."""

import argparse
import hashlib
import json
import math
import os
import sys
from datetime import datetime
from importlib import import_module
from pathlib import Path
from pkgutil import iter_modules

_PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_PROJECT / "source"), str(_PROJECT / "vendor")]
from themis_lab.paths import ROOT
from themis_lab.tasks.locomotion import robots


def robot_package(name):
    return import_module(f"{robots.__name__}.{name}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    robot_names = sorted(info.name for info in iter_modules(robots.__path__) if info.ispkg)
    parser.add_argument("--list-robots", action="store_true", help="Show installed robots and variants and exit")
    parser.add_argument("--robot", choices=robot_names, default="themis_th02")
    parser.add_argument("--task", "--variant", dest="variant", help="Training task (default: themis_rl)")
    parents = parser.add_mutually_exclusive_group()
    parents.add_argument("--checkpoint", type=Path, help="Override this robot's default PPO/AMP checkpoint")
    parents.add_argument(
        "--from-scratch", action="store_true", help="Use fresh weights and optimizer states"
    )
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--iterations", type=int, help="Additional PPO updates (default set by variant)")
    parser.add_argument(
        "--save-interval", type=int, help="Updates between checkpoints (default set by variant)"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--ppo-lr", type=float, help="Set the PPO learning rate, including after restoring Adam"
    )
    parser.add_argument(
        "--disc-lr",
        type=float,
        help="Set only the discriminator learning rate, including after restoring Adam",
    )
    parser.add_argument(
        "--disc-update-interval", type=int, help="PPO minibatches per discriminator update"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=Path, help="New run directory; defaults to outputs/<timestamp>_themis_rl"
    )
    args = parser.parse_args(argv)
    if args.list_robots:
        for name in robot_names:
            robot = robot_package(name)
            print(f"{name}: {', '.join(robot.VARIANTS)} (default: {robot.DEFAULT_VARIANT})")
        parser.exit()
    robot = robot_package(args.robot)
    if args.variant is None:
        args.variant = robot.DEFAULT_VARIANT
    if args.variant not in robot.VARIANTS:
        parser.error(f"{args.robot} has no variant {args.variant!r}; choose from {', '.join(robot.VARIANTS)}")
    iterations, save_interval = robot.VARIANTS[args.variant]
    if args.iterations is None:
        args.iterations = iterations
    if args.save_interval is None:
        args.save_interval = save_interval
    if min(args.num_envs, args.iterations, args.save_interval) < 1:
        parser.error("Environment count, iterations and save interval must be positive")
    if args.disc_update_interval is not None and args.disc_update_interval < 1:
        parser.error("Discriminator update interval must be positive")
    for rate in (args.ppo_lr, args.disc_lr):
        if rate is not None and (not math.isfinite(rate) or rate <= 0):
            parser.error("Learning rates must be finite and positive")
    default_parent = robot.DEFAULT_CHECKPOINTS.get(args.variant)
    parent = None if args.from_scratch else (args.checkpoint or default_parent)
    args.checkpoint = Path(parent).resolve() if parent is not None else None
    if args.variant in getattr(robot, 'REQUIRES_CHECKPOINT', ()) and args.checkpoint is None:
        parser.error(f'{args.variant} requires --checkpoint from the existing run; it is not a from-scratch recipe')
    if args.checkpoint is not None and not args.checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {args.checkpoint}")
    return args


def train(args):
    import numpy as np
    import torch
    from isaaclab.utils.io import dump_yaml
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from legged_lab.envs import ManagerBasedAmpEnv
    from rsl_rl.runners import AMPRunner
    robot = robot_package(args.robot)

    # The archived demonstrations include NumPy 2 pickle paths. Isaac images
    # using NumPy 1 expose the same arrays and reconstructors under numpy.core.
    if np.lib.NumpyVersion(np.__version__) < "2.0.0":
        for name in ("core", "core.numeric", "core.multiarray"):
            sys.modules.setdefault(f"numpy._{name}", import_module(f"numpy.{name}"))

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False
    os.environ["THEMIS_TRIAL_EXACT_CHECKPOINTS"] = "1"
    run_name = f"{datetime.now():%Y-%m-%d_%H-%M-%S-%f}_{args.variant}"
    run = (args.output or ROOT / "outputs" / run_name).resolve()
    run.mkdir(parents=True, exist_ok=False)
    env_cfg = robot.get_env_cfg(args.variant)
    env_cfg.seed = args.seed
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.sim.device = args.device
    env_cfg.log_dir = str(run)
    cfg = robot.get_agent_cfg(args.variant)
    if args.disc_update_interval is not None:
        cfg["algorithm"]["amp_cfg"]["disc_update_interval"] = args.disc_update_interval
    if args.ppo_lr is not None:
        cfg["algorithm"]["learning_rate"] = args.ppo_lr
    if args.disc_lr is not None:
        cfg["algorithm"]["amp_cfg"]["disc_learning_rate"] = args.disc_lr
    cfg.update(
        seed=args.seed,
        device=args.device,
        max_iterations=args.iterations,
        save_interval=args.save_interval,
        run_name=run.name,
        resume=bool(args.checkpoint),
        load_run=str(args.checkpoint.parent) if args.checkpoint else "",
        load_checkpoint=args.checkpoint.name if args.checkpoint else "",
    )
    (run / "params").mkdir()
    dump_yaml(str(run / "params" / "env.yaml"), env_cfg)
    dump_yaml(str(run / "params" / "agent.yaml"), cfg)
    print(f"{args.robot} {args.variant} | parent={args.checkpoint} | output={run}", flush=True)
    env = ManagerBasedAmpEnv(cfg=env_cfg)
    try:
        vec = RslRlVecEnvWrapper(env, clip_actions=cfg["clip_actions"])
        runner = AMPRunner(vec, cfg, log_dir=str(run), device=args.device)
        if args.checkpoint:
            runner.load(str(args.checkpoint), load_optimizer=True, map_location=args.device)
            runner.current_learning_iteration += 1
            env.common_step_counter = runner.current_learning_iteration * cfg["num_steps_per_env"]
        # Adam restores its saved parameter groups. Apply an explicit override after load
        # without discarding optimizer moments or changing the other optimizer.
        if args.ppo_lr is not None:
            runner.alg.learning_rate = args.ppo_lr
            for group in runner.alg.optimizer.param_groups:
                group["lr"] = args.ppo_lr
        if args.disc_lr is not None:
            for group in runner.alg.disc_optimizer.param_groups:
                group["lr"] = args.disc_lr
        run_start = {
            "robot": args.robot,
            "variant": args.variant,
            "checkpoint": str(args.checkpoint) if args.checkpoint else None,
            "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() if args.checkpoint else None,
            "next_iteration": runner.current_learning_iteration,
            "common_step_counter": int(env.common_step_counter),
            "ppo_optimizer_state_entries": len(runner.alg.optimizer.state),
            "disc_optimizer_state_entries": len(runner.alg.disc_optimizer.state),
            "disc_update_interval": cfg["algorithm"]["amp_cfg"]["disc_update_interval"],
            "ppo_lr": [g["lr"] for g in runner.alg.optimizer.param_groups],
            "disc_lr": [g["lr"] for g in runner.alg.disc_optimizer.param_groups],
        }
        (run / "params" / "start.json").write_text(json.dumps(run_start, indent=2), encoding="utf-8")
        if hasattr(robot, "configure_runner"):
            robot.configure_runner(runner, env, args, run)
        runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=True)
        if runner.logger.writer:
            runner.logger.writer.flush()
    finally:
        env.close()


if __name__ == "__main__":
    args = parse_args()
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, device=args.device).app
    try:
        train(args)
    except Exception:
        # Kit shutdown may terminate the interpreter before Python prints a
        # pending exception. Emit the real training failure before app.close().
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        raise
    finally:
        app.close()
