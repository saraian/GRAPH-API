#!/usr/bin/env bash
# Fine-tune the public OVON checkpoint on the HM3D-OVON training split.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
assets="$root/results/ovon-dagrl-pilot"
runtime="$root/results/ovon-comparison/val_unseen/runtime"
output="$root/results/ovon-ppo-training"
dataset="$root/habitat/datasets/ovon/hm3d/train/train.json.gz"
scenes="$output/scenes/versioned_data/hm3d-0.2"
scene_config="$scenes/hm3d/train/hm3d_annotated_train_basis.scene_dataset_config.json"
config="$assets/upstream/config/experiments/transformer_rl_finetune.yaml"
check=()
if [[ "${1:-}" == --check ]]; then
  check+=(--check)
  shift
fi

for input in "$dataset" "$scene_config" "$config" "$output/siglip.pkl" "$assets/DAgRL.pth" \
             "$runtime/transformers-4.31/.installed" "$runtime/python/.ovon-dependencies"; do
  if [[ ! -f "$input" ]]; then
    echo "Missing PPO input: $input" >&2
    exit 2
  fi
done

docker run --rm --gpus all --shm-size=4g --user "$(id -u):$(id -g)" \
  -v "$root:$root:ro" -v "$output:$output" -w "$assets/upstream" \
  -e PYTHONPATH="$runtime/transformers-4.31:$runtime/python:$assets/upstream:$assets/habitat-lab/habitat-lab:$assets/habitat-lab/habitat-baselines:$assets/upstream/frontier_exploration:$root" \
  -e HF_HOME="$runtime/huggingface" -e HF_HUB_OFFLINE=1 -e TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
  -e MPLCONFIGDIR=/tmp/matplotlib --entrypoint python3 "${GRAPHAPI_SIM_IMAGE:-graphapi-sim:latest}" \
  "$root/tools/baselines/ovon_train.py" "${check[@]}" --run-type train --exp-config "$config" \
  "habitat.dataset.split=train" "habitat.dataset.data_path=$dataset" \
  "habitat.dataset.scenes_dir=$scenes" "habitat.simulator.scene_dataset=$scene_config" \
  "habitat.task.lab_sensors.clip_objectgoal_sensor.cache=$output/siglip.pkl" \
  habitat_baselines.rl.ddppo.pretrained=True \
  "habitat_baselines.rl.ddppo.pretrained_weights=$assets/DAgRL.pth" \
  "habitat_baselines.checkpoint_folder=$output/checkpoints" \
  "habitat_baselines.tensorboard_dir=$output/tb" "habitat_baselines.log_file=$output/train.log" \
  "$@"
