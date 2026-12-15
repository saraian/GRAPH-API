"""Record simulator positions while an OVON baseline evaluates its policy."""

import argparse
from functools import wraps
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import threading


def adapt_ovon_navmesh():
    from habitat_sim import NavMeshSettings
    from ovon.task.simulator import OVONSim

    if not hasattr(NavMeshSettings, "include_static_objects"):
        return

    recompute = OVONSim.recompute_navmesh

    def recompute_navmesh(sim, pathfinder, settings, *, include_static_objects=False):
        # Habitat-Sim 0.3.3 takes this option in NavMeshSettings.
        settings.include_static_objects = include_static_objects
        return recompute(sim, pathfinder, settings)

    OVONSim.recompute_navmesh = recompute_navmesh


def verify_checkpoint_and_inference():
    import torch
    from ovon.algos.dagger import DAgger

    load = DAgger.load_state_dict

    def load_state_dict(agent, state_dict, *args, **kwargs):
        load(agent, state_dict, *args, **kwargs)
        policy = agent.actor_critic.eval()
        encoder = policy.net.state_encoder
        device = encoder.feats_proj.weight.device
        hidden = torch.zeros((1, encoder.n_layers, encoder.n_hidden), device=device)
        actions = torch.zeros((1, 1), dtype=torch.long, device=device)
        observations = {
            "rgb": torch.zeros((1, 224, 224, 3), dtype=torch.uint8, device=device),
            "clip_objectgoal": torch.zeros((1, policy.net.visual_encoder.output_size), device=device),
        }
        with torch.inference_mode():
            for step, continuing in enumerate((False, True)):
                observations["step_id"] = torch.tensor([[step]], device=device)
                masks = torch.tensor([[continuing]], device=device)
                _, actions, _, hidden = policy.act(observations, hidden, actions, masks, deterministic=True)
                if not torch.isfinite(hidden).all():
                    raise RuntimeError("DAgger policy produced non-finite recurrent state")
        raise CheckpointVerified

    DAgger.load_state_dict = load_state_dict


class CheckpointVerified(Exception):
    """Stop the startup check after loading the policy and before resetting the environment."""


def record_trajectories(env_type, output, split, object_detector=False):
    """Instrument the evaluation environment without adding policy observations."""
    original_reset, original_step = env_type.reset, env_type.step

    def append_position(env):
        hx, hy, hz = env.sim.get_agent_state().position
        point = [-float(hz), -float(hx), float(hy)]
        if not env._ovon_trajectory or env._ovon_trajectory[-1] != point:
            env._ovon_trajectory.append(point)

    @wraps(original_reset)
    def reset(env, *args, **kwargs):
        observation = original_reset(env, *args, **kwargs)
        env._ovon_trajectory = []
        append_position(env)
        return observation

    @wraps(original_step)
    def step(env, *args, **kwargs):
        observation = original_step(env, *args, **kwargs)
        append_position(env)
        if env.episode_over:
            episode = env.current_episode
            scene = Path(episode.scene_id).parent.name
            episode_id = str(episode.episode_id)
            if not scene or not episode_id.isdecimal():
                raise ValueError(f"invalid OVON episode identity: {scene}/{episode_id}")
            directory = output / scene
            directory.mkdir(parents=True, exist_ok=True)
            metrics = env.get_metrics()
            record = {"split": split, "scene_id": episode.scene_id, "episode_id": episode_id,
                      "target": episode.object_category, "trajectory_ros": env._ovon_trajectory,
                      "success": float(metrics["success"]), "spl": float(metrics["spl"])}
            if object_detector:
                distance = float(metrics["distance_to_goal"])
                record["diagnostics"] = dict(
                    env._ovon_od_diagnostics,
                    final_distance_to_goal_m=distance if math.isfinite(distance) else None,
                    stop_called=bool(env.task.is_stop_called),
                )
            with tempfile.NamedTemporaryFile("w", dir=directory, encoding="utf-8", delete=False) as stream:
                pending = Path(stream.name)
                try:
                    json.dump(record, stream, allow_nan=False)
                    stream.close()
                    pending.replace(directory / f"{episode_id}.json")
                finally:
                    pending.unlink(missing_ok=True)
        return observation

    env_type.reset = reset
    env_type.step = step


def fail_on_habitat_worker_error():
    report = threading.excepthook

    def handle(args):
        report(args)
        if args.thread and "(_worker_env)" in args.thread.name:
            # The threaded VectorEnv waits on a queue the failed worker cannot answer.
            sys.stderr.flush()
            os._exit(1)

    threading.excepthook = handle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--frames", type=Path, help="save first detection and PointNav handoff images")
    parser.add_argument("--detector-socket", help="use the DAgRL+OD model service during evaluation")
    parser.add_argument("--check", action="store_true", help="verify the environment and checkpoint without evaluating episodes")
    parser.add_argument("module", choices=("ovon.run",))
    parser.add_argument("overrides", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    # Habitat's threaded VectorEnv shares these wrappers with the evaluation worker.
    os.environ["HABITAT_ENV_DEBUG"] = "1"
    sys.path.insert(0, str(Path.cwd()))
    from habitat import Env, make_dataset
    from habitat.config import read_write
    from ovon import run
    if args.detector_socket:
        from ovon.algos.dagger import DAggerPolicyMixin
        from ovon_object_detector import configure_sensors, switch_actions, wait_for_service
        wait_for_service(args.detector_socket, verify=args.check)

    edit_config = run.edit_config
    execute_exp = run.execute_exp

    def edit_eval_config(config, options):
        edit_config(config, options)
        if options.run_type == "eval" and not config.habitat_baselines.eval.video_option:
            # OVON removes the teacher sensor in this mode. Its map is only for visualization.
            config.habitat.task.measurements.pop("frontier_exploration_map", None)
        if args.detector_socket:
            camera = configure_sensors(config)
            switch_actions(Env, DAggerPolicyMixin, args.detector_socket, camera, args.frames)
        if not args.check:
            record_trajectories(Env, args.output, args.split, object_detector=bool(args.detector_socket))

    def check_startup(config, run_type):
        dataset_config = config.habitat.dataset
        dataset = make_dataset(dataset_config.type, config=dataset_config)
        expected = config.habitat_baselines.test_episode_count
        if dataset_config.split != args.split or len(dataset.episodes) != expected:
            raise RuntimeError(f"Expected {expected} {args.split} episodes, got {len(dataset.episodes)} in {dataset_config.split}")
        with tempfile.TemporaryDirectory(prefix="ovon-check-") as temporary:
            with read_write(config):
                config.habitat_baselines.checkpoint_folder = temporary
                config.habitat_baselines.tensorboard_dir = temporary
                config.habitat_baselines.log_file = str(Path(temporary) / "eval.log")
            try:
                execute_exp(config, run_type)
            except CheckpointVerified:
                print(f"OVON simulator, ObjectNav, strict DAgger checkpoint load and policy inference verified for {expected} episodes")
                return
        raise RuntimeError("OVON did not load the DAgger checkpoint during the startup check")

    adapt_ovon_navmesh()
    fail_on_habitat_worker_error()
    run.edit_config = edit_eval_config
    if args.check:
        verify_checkpoint_and_inference()
        run.execute_exp = check_startup
    sys.argv = [args.module, *args.overrides]
    run.main()


if __name__ == "__main__":
    main()
