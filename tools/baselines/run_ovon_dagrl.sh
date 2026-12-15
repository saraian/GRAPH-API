#!/usr/bin/env bash
# Evaluate the public OVON DAgRL checkpoint on the prepared comparison split.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
assets="$root/results/ovon-dagrl-pilot"
comparison="$root/results/ovon-comparison/val_unseen"
selection="$comparison"
runtime="$comparison/runtime"
mode=run
object_detector=0
diagnostics=0
while (( $# )); do
  case "$1" in
    --check) mode=--check ;;
    --cache-only) mode=--cache-only ;;
    --object-detector) object_detector=1 ;;
    --diagnostics) diagnostics=1 ;;
    --matched-graphapi) selection="$comparison/matched" ;;
    --directory)
      [[ $# -ge 2 ]] || { echo "--directory requires a prepared directory" >&2; exit 2; }
      selection="$(realpath -e "$2")"
      shift ;;
    run) ;;
    *) echo "Usage: $0 [--matched-graphapi | --directory DIR] [--object-detector] [--diagnostics] [--check | --cache-only]" >&2; exit 2 ;;
  esac
  shift
done
if (( diagnostics && ! object_detector )); then
  echo "--diagnostics requires --object-detector" >&2
  exit 2
fi
if [[ "$selection" == "$comparison/matched" && ! -f "$selection/manifest.json" ]]; then
  (cd "$root" && python3 -m tools.baselines.ovon_compare prepare --matched-graphapi)
fi
for input in "$assets/DAgRL.pth" "$assets/upstream/ovon/run.py" "$selection/manifest.json"; do
  if [[ ! -f "$input" ]]; then
    echo "Missing DAgger input: $input" >&2
    exit 2
  fi
done
mkdir -p "$runtime" "$selection/dagger"
if [[ "$selection" == "$comparison/matched" && ! -e "$selection/dagger/siglip.pkl" ]]; then
  for cache in "$selection/dagrl/siglip.pkl" "$comparison/dagger/siglip.pkl" "$comparison/dagrl/siglip.pkl"; do
    if [[ -f "$cache" ]]; then
      cp "$cache" "$selection/dagger/siglip.pkl"
      break
    fi
  done
fi

detector_mount=()
detector_socket=""
if (( object_detector )); then
  vlfm="$root/results/ovon-vlfm-runtime"
  for model in pointnav_weights.pth mobile_sam.pt owlv2/owlv2-base-patch16-ensemble/model.safetensors; do
    if [[ ! -s "$vlfm/data/$model" ]]; then
      echo "Missing $model. Prepare the VLFM runtime with python3 -m tools.baselines.run_ovon_vlfm --setup." >&2
      exit 2
    fi
  done
  ipc="$(mktemp -d /tmp/ovon-od.XXXXXXXX)"
  detector_container=""
  cleanup_detector() {
    local status=$?
    if [[ -n "$detector_container" ]]; then
      if (( status != 0 )); then docker logs --tail 100 "$detector_container" >&2; fi
      docker rm -f "$detector_container" >/dev/null
    fi
    if [[ -S "$ipc/models.sock" ]]; then unlink "$ipc/models.sock"; fi
    rmdir "$ipc"
    return "$status"
  }
  trap cleanup_detector EXIT
  detector_socket="/graphapi-od/models.sock"
  detector_mount=(-v "$ipc:/graphapi-od")
  detector_container="$(docker run --detach --gpus all --network none \
    --user "$(id -u):$(id -g)" -e HF_HUB_OFFLINE=1 -e PYTHONUNBUFFERED=1 \
    -e TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e MPLCONFIGDIR=/tmp/matplotlib \
    -v "$vlfm/data:/opt/vlfm/data:ro" \
    -v "$root/tools/baselines/ovon_object_detector.py:/opt/graphapi_ovon_od.py:ro" \
    "${detector_mount[@]}" --workdir /opt/vlfm --entrypoint /opt/conda/bin/python \
    graphapi-ovon-vlfm-agent:cu128 /opt/graphapi_ovon_od.py "$detector_socket")"
fi

selection_mount=()
if [[ "$selection" != "$comparison" && "$selection" != "$comparison/"* ]]; then
  selection_mount=(-v "$selection:$selection")
fi
scene_assets="$(realpath -e "$selection/scenes/hm3d/val")"
docker run --rm -i --gpus all --user "$(id -u):$(id -g)" \
  -v "$root:$root:ro" -v "$comparison:$comparison" -w "$root" \
  "${selection_mount[@]}" -v "$scene_assets:$scene_assets:ro" "${detector_mount[@]}" \
  -e PYTHONPATH="$runtime/transformers-4.31:$runtime/python:$assets/upstream:$assets/habitat-lab/habitat-lab:$assets/habitat-lab/habitat-baselines:$assets/upstream/frontier_exploration:$root" \
  -e HF_HOME="$runtime/huggingface" -e HF_HUB_DISABLE_XET=1 -e TORCH_HOME="$runtime/torch" \
  --entrypoint bash "${GRAPHAPI_SIM_IMAGE:-graphapi-sim:latest}" -s -- "$assets" "$selection" "$runtime" "$mode" "$detector_socket" "$diagnostics" <<'CONTAINER'
set -euo pipefail
assets=$1
selection=$2
runtime=$3
mode=$4
detector_socket=$5
diagnostics=$6

if [ ! -f "$runtime/python/.ovon-dependencies" ]; then
  python3 -m pip --disable-pip-version-check --cache-dir "$runtime/pip-cache" \
    install --no-deps --target "$runtime/python" \
    'gym==0.23.0' gym-notices 'hydra-core==1.3.2' 'omegaconf==2.3.0' \
    'antlr4-python3-runtime==4.9.3' 'moviepy==1.0.3' proglog decorator ifcfg \
    'tensorboard==2.8.0' 'protobuf==3.20.1' absl-py tensorboard-data-server tensorboard-plugin-wit \
    faster-fifo threadpoolctl lmdb 'webdataset==0.1.40' braceexpand \
    ftfy einops sentencepiece wcwidth 'open_clip_torch==2.29.0'
  touch "$runtime/python/.ovon-dependencies"
fi

# OVON patches Llama's legacy attention API and its checkpoint saves legacy RoPE buffers.
if [ ! -f "$runtime/transformers-4.31/.installed" ]; then
  python3 -m pip --disable-pip-version-check --cache-dir "$runtime/pip-cache" \
    install --no-deps --upgrade --target "$runtime/transformers-4.31" \
    'transformers==4.31.0' 'tokenizers==0.13.3'
  touch "$runtime/transformers-4.31/.installed"
fi

mapfile -t missing < <(python3 - <<'PY'
from importlib.util import find_spec

for module, package in (("simplejson", "simplejson"), ("msgpack", "msgpack"),
                        ("markdown", "markdown"), ("grpc", "grpcio")):
    if find_spec(module) is None:
        print(package)
PY
)
if (( ${#missing[@]} )); then
  python3 -m pip --disable-pip-version-check --cache-dir "$runtime/pip-cache" \
    install --no-deps --target "$runtime/python" "${missing[@]}"
fi

if [ ! -f "$runtime/python/clip/.ovon-source" ]; then
  python3 - "$runtime/python/clip" <<'PY'
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from urllib.request import urlopen

destination = Path(sys.argv[1])
destination.mkdir(parents=True, exist_ok=True)
revision = "a1d071733d7111c9c014f024669f959182114e33"
base = f"https://raw.githubusercontent.com/openai/CLIP/{revision}/clip"
files = ("__init__.py", "clip.py", "model.py", "simple_tokenizer.py", "bpe_simple_vocab_16e6.txt.gz")

def fetch(name):
    with urlopen(f"{base}/{name}", timeout=40) as response:
        (destination / name).write_bytes(response.read())

with ThreadPoolExecutor() as pool:
    list(pool.map(fetch, files))
(destination / ".ovon-source").write_text(revision)
PY
fi

python3 -c 'import torch; assert torch.cuda.is_available(), "DAgger requires an available CUDA GPU"'
mode_args=()
if [[ "$mode" != run ]]; then
  mode_args+=("$mode")
fi
if [[ -n "$detector_socket" ]]; then
  mode_args+=(--detector-socket "$detector_socket")
fi
if (( diagnostics )); then
  mode_args+=(--diagnostics)
fi
python3 -m tools.baselines.ovon_compare --directory "$selection" dagrl \
  --upstream "$assets/upstream" --checkpoint "$assets/DAgRL.pth" "${mode_args[@]}"
CONTAINER
