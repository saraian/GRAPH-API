"""Run RTNav's synchronous OWLv2/VLFM reproduction on prepared OVON episodes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import fcntl
import hashlib
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import tempfile

from tools.baselines.ovon_compare import ROOT, episode_key, metrics, read_json, write_json


REVISION = "03848155ca5f393e3ae8ed3c54a46d2052f266ad"
REPOSITORY = "https://github.com/generalroboticslab/RTNav.git"
ASSETS = ROOT / "results/ovon-vlfm-runtime"
ENV_IMAGE = "graphapi-ovon-vlfm-env"
AGENT_IMAGE = "graphapi-ovon-vlfm-agent:cu128"
BERT_REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"


def run(*command, **kwargs):
    subprocess.run(command, check=True, **kwargs)


def run_with_log(command, path):
    with path.open("w", encoding="utf-8", buffering=1) as log:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace") as process:
            for line in process.stdout:
                log.write(line)
                print(line, end="", flush=True)
            status = process.wait()
    if status:
        raise ValueError(f"VLFM Compose exited with status {status}. See {path}")


def checkout():
    ASSETS.mkdir(parents=True, exist_ok=True)
    upstream = ASSETS / "upstream"
    if not upstream.exists():
        with tempfile.TemporaryDirectory(dir=ASSETS) as temporary:
            source = Path(temporary) / "rtnav"
            run("git", "init", "-q", source)
            run("git", "-C", source, "fetch", "--depth", "1", REPOSITORY, REVISION)
            run("git", "-C", source, "checkout", "-q", "--detach", "FETCH_HEAD")
            source.rename(upstream)
    revision = subprocess.check_output(("git", "-C", upstream, "rev-parse", "HEAD"), text=True).strip()
    if revision != REVISION:
        raise ValueError(f"Expected RTNav revision {REVISION} in {upstream}, got {revision}")
    return upstream


def download(url, destination):
    if destination.is_file() and destination.stat().st_size:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        pending = Path(temporary) / "download"
        run("curl", "--fail", "--location", "--retry", "2", "--silent", "--show-error", "--output", pending, url)
        pending.replace(destination)


def model_files(data):
    yield "https://raw.githubusercontent.com/rai-opensource/vlfm/main/data/pointnav_weights.pth", data / "pointnav_weights.pth"
    yield "https://raw.githubusercontent.com/ChaoningZhang/MobileSAM/master/weights/mobile_sam.pt", data / "mobile_sam.pt"
    model = "google/owlv2-base-patch16-ensemble"
    for name in ("config.json", "model.safetensors", "preprocessor_config.json", "tokenizer_config.json",
                 "special_tokens_map.json", "vocab.json", "merges.txt"):
        yield f"https://huggingface.co/{model}/resolve/main/{name}", data / "owlv2" / Path(model).name / name
    bert = data / "hf-cache/models--bert-base-uncased/snapshots" / BERT_REVISION
    for name in ("config.json", "model.safetensors", "tokenizer_config.json", "vocab.txt"):
        yield f"https://huggingface.co/bert-base-uncased/resolve/{BERT_REVISION}/{name}", bert / name
    for name in ("eva_vit_g.pth", "blip2_pretrained.pth"):
        yield f"https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/{name}", data / "blip2" / name


def compose_cli():
    status = subprocess.run(("docker", "compose", "version"), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if status.returncode == 0:
        return ("docker", "compose")
    binary = ASSETS / "docker-compose"
    if not binary.is_file() or not os.access(binary, os.X_OK):
        asset = f"https://github.com/docker/compose/releases/download/v2.40.3/docker-compose-linux-{platform.machine()}"
        with tempfile.TemporaryDirectory(dir=ASSETS) as temporary:
            download(asset, Path(temporary) / "compose")
            download(f"{asset}.sha256", Path(temporary) / "sha256")
            payload = Path(temporary) / "compose"
            digest = hashlib.sha256()
            with payload.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != (Path(temporary) / "sha256").read_text().split()[0]:
                raise ValueError("Docker Compose download failed SHA-256 verification")
            payload.chmod(0o755)
            payload.replace(binary)
    return (str(binary),)


def prepare_models(data):
    with ThreadPoolExecutor(max_workers=3) as pool:
        downloads = [pool.submit(download, url, path) for url, path in model_files(data)]
        for task in downloads:
            task.result()
    reference = data / "hf-cache/models--bert-base-uncased/refs/main"
    reference.parent.mkdir(parents=True, exist_ok=True)
    reference.write_text(BERT_REVISION)


def setup(upstream, data):
    prepare_models(data)
    env_dockerfile = (upstream / "docker/Dockerfile.env").read_text()
    # The cache mounts are optional and the classic Docker builder cannot parse them.
    env_dockerfile = env_dockerfile.replace(
        "RUN --mount=type=cache,target=/opt/conda/pkgs \\\n    --mount=type=cache,target=/root/.cache \\\n    ",
        "RUN ",
    )
    run("docker", "build", "-f", "-", "-t", ENV_IMAGE, ".", input=env_dockerfile, text=True, cwd=upstream)
    build_agent(upstream)


def build_agent(upstream):
    run("docker", "build", "-f", "docker/Dockerfile.agent", "-t", "graphapi-ovon-vlfm-agent-base", "agents", cwd=upstream)
    dockerfile = (upstream / "agents/baseline_vlfm/Dockerfile").read_text()
    dockerfile = dockerfile.replace(
        "torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121",
        "torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128",
    )
    site_packages = "/opt/conda/lib/python3.9/site-packages"
    # Both images use the same Python ABI. Reuse the simulator from the environment image.
    habitat_files = ("habitat_sim.pth", "habitat_sim-0.2.4-py3.9-linux-x86_64.egg/",
                     "magnum/", "_magnum.cpython-39-x86_64-linux-gnu.so")
    copy_habitat = "".join(f"COPY --from={ENV_IMAGE} {site_packages}/{name} {site_packages}/{name}\n"
                           for name in habitat_files)
    dockerfile = dockerfile.replace('RUN pip install -e "/opt/vlfm[habitat]"', copy_habitat +
        "RUN sed -i -e 's/torch == 2.1.0/torch == 2.7.1/' "
        "-e 's/torchvision == 0.16.0/torchvision == 0.22.1/' "
        "-e '/habitat-sim @ git+/d' /opt/vlfm/pyproject.toml\n"
        'RUN pip install -e "/opt/vlfm[habitat]"')
    # Keep model files in a host cache so failed downloads can be retried without rebuilding.
    dockerfile = re.sub(r'^RUN mkdir -p "\$\{HF_HOME\}".*?(?=^COPY agents/baseline_vlfm/agent_node\.py)',
                        "", dockerfile, flags=re.MULTILINE | re.DOTALL)
    dockerfile += "".join(f"COPY --from={ENV_IMAGE} {site_packages}/{name} {site_packages}/{name}\n"
                          for name in ("corrade/", "_corrade.cpython-39-x86_64-linux-gnu.so"))
    run("docker", "build", "-f", "-", "--build-arg", "BASE_IMAGE=graphapi-ovon-vlfm-agent-base",
        "-t", AGENT_IMAGE, ".", input=dockerfile, text=True, cwd=upstream)


def configure(upstream, directory, split, count, data, runtime, gpu):
    dataset = directory / "dataset/hm3d" / split
    scenes = directory / "scenes/hm3d/val"
    comparison = directory.parent if directory.name == "matched" else directory
    cache = directory / "dagger/siglip.pkl"
    if not cache.is_file():
        cache = comparison / "dagger/siglip.pkl"
    if not cache.is_file() and (comparison / "dagrl/siglip.pkl").is_file():
        cache = comparison / "dagrl/siglip.pkl"
    if not cache.is_file():
        raise ValueError(f"Missing OVON SigLIP cache {cache}")
    if not (dataset / f"{split}.json.gz").is_file() or not scenes.is_dir():
        raise ValueError(f"Missing prepared OVON dataset or scenes in {directory}")
    config = (upstream / "envs/config/ovon.yaml").read_text()
    config = config.replace("/opt/rt_ovn/data/datasets/ovon/hm3d/{split}/{split}_hard.json.gz",
                            "/opt/graphapi-inputs/dataset/{split}.json.gz")
    config = config.replace("/opt/rt_ovn/data/versioned_data/hm3d-0.2", "/opt/graphapi-inputs/scenes")
    config = config.replace("/opt/rt_ovn/data/hm3d_ovon/text_embeddings/siglip.pkl", "/opt/graphapi-inputs/siglip.pkl")
    config = config.replace("hm3d_annotated_basis.scene_dataset_config.json", "val/hm3d_annotated_val_basis.scene_dataset_config.json")
    config = config.replace("allow_sliding: false", "allow_sliding: true")
    config = config.replace("      - failure_modes\n      - top_down_map\n", "")
    config = config.replace("  - /habitat/task/measurements:\n  - _self_", "  - _self_")
    config = config.replace("      top_down_map:\n        draw_goal_aabbs: false\n", "")
    config_path = runtime / "ovon.yaml"
    config_path.write_text(config)

    # Keep RTNav's existing trace format and append the real simulator height.
    env_source = (upstream / "envs/env_node.py").read_text()
    # RTNav overrides the YAML value for OVON. Match the DAgRL evaluator's setting.
    env_source = env_source.replace('"allow_sliding": False', '"allow_sliding": True', 1)
    env_source = env_source.replace("lx, lz = self._traj[-1][0], self._traj[-1][1]", "lx, lz, _, _, _, ly = self._traj[-1]")
    env_source = env_source.replace("(x - lx) ** 2 + (z - lz) ** 2 < self._traj_min_step_m2", "(x, z, float(p[1])) == (lx, lz, ly)")
    env_source = env_source.replace("int(self._step_id)])", "int(self._step_id), float(p[1])])")
    env_source = env_source.replace("self._step_id = 0\n        self._ep_reward", "self._step_id = 0\n        self._record_traj_point()\n        self._ep_reward")
    env_source = env_source.replace("        rclpy.spin(node)",
        "        if os.environ.get('GRAPHAPI_VLFM_CHECK') == '1':\n"
        "            env = node._env.habitat_env\n"
        "            assert len(env.episodes) == int(os.environ['EPISODE_COUNT'])\n"
        "            assert env.sim.pathfinder.is_loaded, 'Navigation mesh did not load'\n"
        "            assert cfg.habitat.simulator.habitat_sim_v0.allow_sliding\n"
        "            return\n"
        "        rclpy.spin(node)")
    env_node = runtime / "env_node.py"
    env_node.write_text(env_source)

    agent_node = runtime / "agent_node.py"
    agent_source = (upstream / "agents/baseline_vlfm/agent_node.py").read_text()
    agent_node.write_text(agent_source.replace(
        'if __name__ == "__main__":\n    run_agent(VLFMAgentNode, env_prefix="VLFM_")',
        '''class VLFMRunnerAgent(VLFMAgentNode):
    def _check_policy_action(self):
        import numpy as np
        from ros_helpers import build_step_result_msg, pack_obs_fields, step_result_to_obs_dict
        from vlfm.vlm.sam import MobileSAMClient

        self._episode_info = {"target": "chair"}
        observation = {
            "rgb": np.zeros((640, 360, 3), dtype=np.uint8),
            "depth": np.full((640, 360, 1), 0.3, dtype=np.float32),
            "gps": np.zeros(2, dtype=np.float32),
            "gps_3d": np.zeros(3, dtype=np.float32),
            "compass": np.zeros(1, dtype=np.float32),
            "heading": np.zeros(1, dtype=np.float32),
        }
        fields = pack_obs_fields(observation, step_id=0, ep_hash=0)
        frame = build_step_result_msg(fields, reward=0.0, done=False, info={})
        action, _ = self._compute_action(step_result_to_obs_dict(frame), 0)
        sam = MobileSAMClient(port=int(os.environ["SAM_PORT"]))
        for value in (0, 127):
            rgb = np.full((640, 360, 3), value, dtype=np.uint8)
            mask = sam.segment_bbox(rgb, [90, 160, 270, 480])
            if mask.shape != rgb.shape[:2]:
                raise RuntimeError(f"Unexpected MobileSAM mask shape: {mask.shape}")
        print("MobileSAM returned two 360x640 masks through the production HTTP server", flush=True)
        print(f"VLFM policy returned action {action} for the synthetic observation", flush=True)


if __name__ == "__main__":
    import pyarrow

    if pyarrow.default_memory_pool().backend_name != "system":
        raise RuntimeError("VLFM requires the Apache Arrow system allocator")
    run_agent(VLFMRunnerAgent, env_prefix="VLFM_")''',
    ))
    base_agent = runtime / "base_agent.py"
    base_source = (upstream / "agents/utils/base_agent.py").read_text()
    base_agent.write_text(base_source.replace(
        "        ep_idx = 0\n        remaining = True",
        "        if os.environ.get('GRAPHAPI_VLFM_CHECK') == '1':\n"
        "            self._check_policy_action()\n"
        "            return\n\n"
        "        ep_idx = 0\n        remaining = True",
        1,
    ))

    run("bash", upstream / "agents/launch_parallel.sh", "--baseline", "vlfm", "--benchmark", "ovon",
        "--vlfm-detector-mode", "owlv2", "--mode", "sync", "--episodes", str(count), "--workers", "1",
        "--start-episode", "0", "--video", "none", "--gpus", gpu, "--no-launch",
        env=dict(os.environ, DATA_DIR=str(data), LOG_DIR=str(runtime), TRACE_DIR="", EVAL_SPLIT=split),
        stdout=subprocess.DEVNULL)
    base = runtime / "compose.yaml"
    compose_source = (upstream / "agents/baseline_vlfm/docker-compose.parallel.yml").read_text()
    sam_command = "python -m vlfm.vlm.sam"
    if compose_source.count(sam_command) != 1:
        raise ValueError("Could not identify the MobileSAM service in the RTNav launcher")
    # Keep the detector and navigation models on CUDA, with MobileSAM on the CPU.
    base.write_text(compose_source.replace(sam_command,
        f"CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 {sam_command}"))
    override = runtime / "compose.override.json"
    write_json(override, {"services": {
        "env_0": {"image": ENV_IMAGE, "environment": {
            "EPISODE_KEYS": "", "HYDRA_CONFIG_NAME": "ovon", "PYTHONFAULTHANDLER": "1",
        }, "volumes": [
            f"{dataset}:/opt/graphapi-inputs/dataset:ro",
            f"{scenes.resolve()}:/opt/graphapi-inputs/scenes/hm3d/val:ro",
            f"{cache}:/opt/graphapi-inputs/siglip.pkl:ro",
            f"{config_path}:/opt/rt_ovn/env_config/ovon.yaml:ro",
            f"{env_node}:/opt/rt_ovn/env_node.py:ro",
        ]},
        "agent_0": {
            "image": AGENT_IMAGE,
            "environment": {
                "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1", "HF_HUB_OFFLINE": "1",
                "ARROW_DEFAULT_MEMORY_POOL": "system", "PYTHONFAULTHANDLER": "1",
            },
            "volumes": [f"{data / 'hf-cache'}:/opt/.cache/huggingface:ro",
                        f"{data / 'blip2'}:/opt/.cache/torch/hub/checkpoints:ro",
                        f"{agent_node}:/opt/rt_ovn/agent_node.py:ro",
                        f"{base_agent}:/opt/rt_ovn/utils/base_agent.py:ro"],
        },
    }})
    return (*compose_cli(), "-p", "graphapi-ovon-vlfm", "-f", base, "-f", override)


def import_results(manifest, logs, output):
    stats_path = logs / "stats_0.json"
    stats = read_json(stats_path)["per_episode"]
    cohort = {episode_key(row): row for row in manifest["episodes"]}
    rows = {}
    for episode, row in stats.items():
        scene_id, episode_id = episode.rsplit("|", 1)
        result = {"scene_id": scene_id, "episode_id": episode_id, "target": row["target"],
                  "success": row["success"], "spl": row["spl"]}
        key = episode_key(result)
        if key not in cohort or key in rows:
            raise ValueError(f"Unexpected or duplicate RTNav episode {episode}")
        metrics(result, cohort[key])
        trace = read_json(logs / "trajectories" / f"{Path(scene_id).name.split('.')[0]}_{episode_id}.json")
        if episode_key({"scene_id": trace["scene"], "episode_id": trace["episode_id"]}) != key:
            raise ValueError(f"Trajectory identity mismatch for {episode}")
        points = [[-z, -x, y] for x, z, _, _, _, y in trace["traj"]]
        if not points or not all(math.isfinite(value) for point in points for value in point):
            raise ValueError(f"Invalid trajectory for {episode}")
        rows[key] = dict(result, split=manifest["split"], trajectory_ros=points)
    if rows.keys() != cohort.keys():
        raise ValueError(f"Expected {len(cohort)} completed VLFM episodes, found {len(rows)}")
    for (scene, episode_id), row in rows.items():
        write_json(output / "trajectories" / scene / f"{episode_id}.json", row)
    write_json(output / "episodes.json", list(rows.values()))


def check_pair(compose, runtime):
    override = runtime / "compose.check.json"
    write_json(override, {"services": {"agent_0": {"environment": {"GRAPHAPI_VLFM_CHECK": "1"}}}})
    command = (*compose, "-f", override)
    log = runtime / "pair-check.log"
    try:
        run_with_log((*command, "up", "--abort-on-container-exit", "--exit-code-from", "agent_0"), log)
        if "VLFM policy returned action" not in log.read_text():
            raise ValueError(f"VLFM check exited before the policy produced an action. See {log}")
    finally:
        subprocess.run((*command, "down"), check=False)
    print("Verified paired Habitat and ROS agent startup and policy inference on a synthetic observation")


def check_runtime(compose, runtime):
    checks = (
        (ENV_IMAGE, ("-e", "GRAPHAPI_VLFM_CHECK=1", "env_0"), "Habitat task and navigation mesh"),
        (AGENT_IMAGE, ("agent_0", "python", "-c",
                       "import numpy as np; from vlfm.policy.habitat_policies import HabitatITMPolicyV2; "
                       "from vlfm.vlm.owlv2 import OWLv2; "
                       "from vlfm.vlm.sam import MobileSAM; "
                       "from vlfm.policy.utils.pointnav_policy import WrappedPointNavResNetPolicy; "
                       "rgb=np.zeros((64, 64, 3), dtype=np.uint8); "
                       "OWLv2().predict(rgb, caption='chair .'); "
                       "MobileSAM('data/mobile_sam.pt', device='cpu').segment_bbox(rgb, [8, 8, 56, 56]); "
                       "WrappedPointNavResNetPolicy('data/pointnav_weights.pth')"),
         "VLFM agent imports, OWLv2 and MobileSAM inference, and PointNav weights"),
        (AGENT_IMAGE, ("agent_0", "python", "-c", "import numpy as np; from vlfm.vlm.blip2itm import BLIP2ITM; "
                       "BLIP2ITM().cosine(np.zeros((64, 64, 3), dtype=np.uint8), 'a chair')"),
         "BLIP-2 image-text matching on CUDA"),
    )
    for image, args, label in checks:
        status = subprocess.run(("docker", "image", "inspect", image),
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if status.returncode:
            print(f"Runtime validation for {label} requires {image} from --setup")
            continue
        run(*compose, "run", "--rm", "--no-deps", *args)
        print(f"Verified {label}")
    run("docker", "image", "inspect", ENV_IMAGE, AGENT_IMAGE, stdout=subprocess.DEVNULL)
    check_pair(compose, runtime)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "results/ovon-comparison/val_unseen/matched")
    parser.add_argument("--gpu", default="0")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--setup", action="store_true", help="Download model weights and build the RTNav images")
    mode.add_argument("--check", action="store_true", help="Validate the Compose configuration without evaluating episodes")
    args = parser.parse_args()
    try:
        directory = args.directory.resolve()
        upstream = checkout()
        data = ASSETS / "data"
        if args.setup:
            setup(upstream, data)
            return
        manifest = read_json(directory / "manifest.json")
        output = directory / "vlfm"
        output.mkdir(parents=True, exist_ok=True)
        with (ASSETS / "run.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError("A VLFM evaluation or startup check is already running") from error
            evaluate(args, upstream, directory, manifest, data, output)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(2, f"ovon-vlfm: {error}\n")


def evaluate(args, upstream, directory, manifest, data, output):
    if (output / "episodes.json").exists() and not args.check:
        raise ValueError(f"{output / 'episodes.json'} already exists")
    work_directory = (tempfile.TemporaryDirectory(prefix="check-", dir=output) if args.check
                      else nullcontext(tempfile.mkdtemp(prefix="run-", dir=output)))
    with work_directory as temporary:
        runtime = Path(temporary)
        compose = configure(upstream, directory, manifest["split"], len(manifest["episodes"]), data, runtime, args.gpu)
        if args.check:
            run(*compose, "config", "--quiet")
            print(f"VLFM Compose configuration verified for {len(manifest['episodes'])} episodes")
            check_runtime(compose, runtime)
            return
        for _, path in model_files(data):
            if not path.is_file():
                raise ValueError(f"Missing model {path}. Run this command with --setup first.")
        run("docker", "image", "inspect", ENV_IMAGE, AGENT_IMAGE, stdout=subprocess.DEVNULL)
        try:
            run_with_log((*compose, "up", "--abort-on-container-exit", "--exit-code-from", "agent_0"),
                         runtime / "compose.log")
            import_results(manifest, runtime / "subset_0", output)
        finally:
            subprocess.run((*compose, "down"), check=False)


if __name__ == "__main__":
    main()
