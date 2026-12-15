"""Launch OVON PPO training with the Habitat-Sim compatibility adapter."""

import sys

from ovon import run

from tools.baselines.ovon_record import adapt_ovon_navmesh


# VER imports this entry point in its forkserver workers.
adapt_ovon_navmesh()


def check_environment(config, run_type):
    from habitat import Env
    from habitat.config import read_write

    if run_type != "train" or config.habitat.dataset.split != "train":
        raise ValueError("The training startup check requires the OVON train split")
    with read_write(config):
        config.habitat.dataset.content_scenes = ["1UnKg1rAb8A"]
    with Env(config=config.habitat) as env:
        if not env.episodes or not env.sim.pathfinder.is_loaded:
            raise RuntimeError("The training scene failed to load")
        print(f"Verified the training dataset, RGB and navmesh using {env.episodes[0].scene_id}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--check"]:
        del sys.argv[1]
        run.execute_exp = check_environment
    run.main()
