"""ObjectNav-only fast local OWLv2 frontend for Task-Driven 3DSG.

Used ONLY when ``task.mode == "ObjectNav"`` and ``task.objectnav.task_driven_3dsg.enabled`` is True.
Building and Exploration modes never import or initialize this detector.

Loads the offline ``owlv2-base-patch16-ensemble.pt`` checkpoint directly via pure PyTorch
(importing ``owlv2_model.py`` and ``clip_tokenizer.py`` by file path so Boxer's ``utils`` package
never collides with ``perception_module/utils.py``).
"""
from __future__ import annotations

import importlib.util
import io
import json
import os
import threading
import time
from pathlib import Path

import numpy as np

from scene_analysis import SceneObject, clip_pixel_bbox, is_excluded_label


DEFAULT_BASE_FURNITURE = (
    "bed",
    "sofa",
    "couch",
    "chair",
    "table",
    "desk",
    "cabinet",
    "counter",
    "refrigerator",
    "toilet",
    "sink",
    "bathtub",
    "television",
    "wardrobe",
    "bookshelf",
    "dresser",
    "nightstand",
    "lamp",
    "rug",
    "mirror",
)

# Background / structural prompts that compete in OWLv2 argmax to absorb common
# false positives (e.g. door panels, blinds, clocks, dark screens, doormats),
# then are discarded before VitSAM / 3DSG unless they are the target or a carrier.
DEFAULT_DISTRACTORS = (
    "door",
    "door panel",
    "cabinet door",
    "glass door",
    "window",
    "blinds",
    "curtain",
    "picture",
    "painting",
    "clock",
    "monitor",
    "tv screen",
    "microwave",
    "wall",
    "floor",
    "doormat",
    "bath mat",
    "pillow",
    "towel",
    "railing",
)


def _clean_term(value) -> str:
    return " ".join(str(value or "").replace("_", " ").strip().lower().split())


def _target_variants(target: str) -> list[str]:
    term = _clean_term(target)
    if not term:
        return []
    out = [term]
    # Help OWLv2 on common singular/plural target names (e.g. "stair" -> "stairs", "staircase").
    if term == "stair":
        out.extend(["stairs", "staircase"])
    elif term == "stairs":
        out.extend(["stair", "staircase"])
    elif " " not in term and len(term) > 3:
        if term.endswith("s") and not term.endswith("ss"):
            out.append(term[:-1])
        elif not term.endswith("s"):
            out.append(term + "s")
    dedup = []
    for item in out:
        if item and item not in dedup:
            dedup.append(item)
    return dedup


def extract_template_terms(template: dict | None, max_carriers: int = 12) -> tuple[list[str], list[str]]:
    """Extract (aliases, top_carriers) from a HyLR anchor template dict."""
    if not isinstance(template, dict):
        return [], []
    aliases = []
    for raw in ((template.get("key") or {}).get("aliases") or []):
        t = _clean_term(raw)
        if t and t not in aliases:
            aliases.append(t)

    carrier_scores: dict[str, float] = {}
    anchors = template.get("anchors") or {}
    if isinstance(anchors, dict):
        for room_block in anchors.values():
            items = (room_block or {}).get("items") or []
            for item in items:
                if not isinstance(item, dict):
                    continue
                c = _clean_term(item.get("carrier"))
                if not c:
                    continue
                try:
                    p = float(item.get("p") or 0.0)
                except (TypeError, ValueError):
                    p = 0.0
                if p > carrier_scores.get(c, -1.0):
                    carrier_scores[c] = p
    carriers = [c for c, _ in sorted(carrier_scores.items(), key=lambda kv: -kv[1])[:max(0, int(max_carriers))]]
    return aliases, carriers


def extract_template_confusables(template: dict | None) -> list[str]:
    """Extract confusable negative class names from template['confirmation']['confusables']."""
    if not isinstance(template, dict):
        return []
    raw_list = ((template.get("confirmation") or {}).get("confusables") or [])
    out: list[str] = []
    for item in raw_list:
        name = item.get("class") if isinstance(item, dict) else item
        clean = _clean_term(name)
        if clean and clean not in out:
            out.append(clean)
    return out


def lookup_cached_template(target: str, cfg: dict | None = None) -> dict | None:
    """Best-effort offline/online JSON lookup for frame-1 aliases & carriers (zero LLM calls)."""
    want = _clean_term(target)
    if not want:
        return None
    anchor_cfg = (((cfg or {}).get("task") or {}).get("objectnav") or {}).get("anchor") or {}
    here = Path(__file__).resolve().parent
    offline_path = Path(anchor_cfg.get("cache_path") or (here / "data/anchor_cache/v1/templates.json"))
    mem_dir = os.environ.get("GRAPH_API_MEMORY_DIR") or (
        (((cfg or {}).get("task") or {}).get("objectnav") or {}).get("lifecycle") or {}
    ).get("memory_dir") or "/ws/anchor_cache"
    online_path = Path(anchor_cfg.get("online_cache_path") or (Path(mem_dir) / "online.json"))

    templates = {}
    for path in (offline_path, online_path):
        try:
            if path.is_file():
                data = json.loads(path.read_text(encoding="utf-8"))
                tmap = data.get("templates") if isinstance(data, dict) else None
                if isinstance(tmap, dict):
                    templates.update(tmap)
        except Exception:
            continue

    for key, tmpl in templates.items():
        if not isinstance(tmpl, dict):
            continue
        if _clean_term(key) == want:
            return tmpl
        tkey = tmpl.get("key") or {}
        if _clean_term(tkey.get("label")) == want or _clean_term(tkey.get("norm_key")) == want:
            return tmpl
        if any(_clean_term(a) == want for a in (tkey.get("aliases") or [])):
            return tmpl
    return None


def build_task_vocab(
    target: str,
    *,
    aliases=(),
    carriers=(),
    confusables=(),
    base_furniture=DEFAULT_BASE_FURNITURE,
    distractors=DEFAULT_DISTRACTORS,
    max_carriers: int = 12,
    excluded_labels=(),
) -> tuple[list[str], set[str], set[str]]:
    """Build compact deduplicated (prompts, target_prompt_set, distractor_prompt_set) for ObjectNav OWLv2.

    Priority order:
      1. target variants + aliases -> target_set (emitted as canonical target)
      2. carriers + base_furniture -> normal 3DSG objects
      3. template confusables + DEFAULT_DISTRACTORS (if not already in 1 or 2) -> distractor_set
         (compete in OWLv2 argmax to absorb false positives, then discarded before VitSAM/3DSG).
    """
    prompts: list[str] = []
    target_set: set[str] = set()
    distractor_set: set[str] = set()

    def _add(term: str, *, is_target: bool = False, is_distractor: bool = False):
        clean = _clean_term(term)
        if not clean:
            return
        if not is_target and not is_distractor and is_excluded_label(clean, excluded_labels):
            return
        if clean not in prompts:
            prompts.append(clean)
            if is_distractor:
                distractor_set.add(clean)
        if is_target:
            target_set.add(clean)
            distractor_set.discard(clean)

    for variant in _target_variants(target):
        _add(variant, is_target=True)
    for alias in list(aliases or ())[:6]:
        _add(alias, is_target=True)
    for carrier in list(carriers or ())[:max(0, int(max_carriers))]:
        _add(carrier, is_target=False)
    for item in (base_furniture or ()):
        _add(item, is_target=False)
    for conf in list(confusables or ())[:8]:
        _add(conf, is_distractor=True)
    for dist in (distractors or ()):
        _add(dist, is_distractor=True)

    return prompts, target_set, distractor_set


def dominant_color_name(bgr_image: np.ndarray, bbox: tuple[float, float, float, float]) -> str:
    """Fast (~0.1 ms) deterministic dominant color name from the inner crop of a BGR image."""
    if bgr_image is None or bgr_image.ndim != 3 or bgr_image.shape[2] < 3:
        return "unknown"
    h, w = bgr_image.shape[:2]
    x0, y0, x1, y1 = bbox
    bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    # Use inner 60% of the box to avoid background pixels near box borders.
    ix0 = max(0, min(w - 1, int(round(x0 + 0.2 * bw))))
    iy0 = max(0, min(h - 1, int(round(y0 + 0.2 * bh))))
    ix1 = max(ix0 + 1, min(w, int(round(x1 - 0.2 * bw))))
    iy1 = max(iy0 + 1, min(h, int(round(y1 - 0.2 * bh))))
    crop = bgr_image[iy0:iy1, ix0:ix1]
    if crop.size == 0:
        return "unknown"
    # Subsample large crops for speed.
    step = max(1, max(crop.shape[0], crop.shape[1]) // 32)
    sample = crop[::step, ::step, :3]
    import cv2
    hsv = cv2.cvtColor(np.ascontiguousarray(sample), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    sat = hsv[:, 1]
    val = hsv[:, 2]
    med_v = float(np.median(val))
    med_s = float(np.median(sat))
    if med_v < 45:
        return "black"
    if med_s < 32:
        return "white" if med_v > 185 else "gray"
    # Among moderately saturated pixels, pick median hue.
    colored = hsv[sat >= max(25, med_s * 0.6)]
    if len(colored) == 0:
        return "gray"
    med_h = float(np.median(colored[:, 0]))
    if med_s < 75 and med_v > 145 and 10 <= med_h <= 30:
        return "beige"
    if med_v < 115 and 5 <= med_h <= 28:
        return "brown"
    if med_h < 10 or med_h >= 168:
        return "red"
    if med_h < 22:
        return "orange"
    if med_h < 35:
        return "yellow"
    if med_h < 85:
        return "green"
    if med_h < 130:
        return "blue"
    if med_h < 155:
        return "purple"
    return "pink"


# *****
# Date: 2026-12-18
# Editor: WangZX
# Remark: Confirmation view (Sara's focus confirmation on the task-driven frontend). The target-focused VLM returns
#         the proposals that show the target with their visible category; a returned proposal counts as the target
#         only when that category is the target or one of its OWLv2 target prompts (word match, plural-insensitive),
#         so "doormat" returned for "rug" is not taken as a rug. With no OWLv2 proposal in the confirmation frame
#         the VLM is shown one central box, so a target OWLv2 missed at close range is not rejected unseen.
# *****
def _singular_words(text: str) -> list[str]:
    words = []
    for word in _clean_term(text).replace("-", " ").split():
        if len(word) > 3 and word.endswith("ies"):
            word = word[:-3] + "y"
        elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        words.append(word)
    return words


def matches_target_label(label, target_terms) -> bool:
    """True when the VLM's category names the target: one term's words all appear in the label's words."""
    got = _singular_words(label)
    if not got or got == ["unknown"]:
        return False
    for term in target_terms or ():
        want = _singular_words(term)
        if want and all(word in got for word in want):
            return True
    return False


def center_view_proposal(width: int, height: int, index: int = 0) -> dict:
    """One central box standing for 'what the robot is facing' when OWLv2 proposed nothing."""
    return {"proposal_index": int(index), "center_view": True,
            "bbox": [round(0.15 * width, 1), round(0.10 * height, 1),
                     round(0.85 * width, 1), round(0.95 * height, 1)],
            "score": 0.0}


def _resolve_owl_assets() -> tuple[Path, Path]:
    """Locate (owl_source_dir, owlv2_checkpoint_path) without importing Boxer's utils package."""
    here = Path(__file__).resolve()
    repo_root = here.parents[3] if len(here.parents) > 3 else here.parent

    owl_dir_candidates = [
        Path(os.environ.get("BOXER_ROOT", "/opt/boxer")) / "owl",
        repo_root / "third_party/boxer/owl",
        Path("/graph_api/third_party/boxer/owl"),
    ]
    owl_dir = next((p for p in owl_dir_candidates if (p / "owlv2_model.py").is_file() and (p / "clip_tokenizer.py").is_file()), None)
    if owl_dir is None:
        raise FileNotFoundError(f"OWLv2 model sources not found in {[str(p) for p in owl_dir_candidates]}")

    ckpt_name = "owlv2-base-patch16-ensemble.pt"
    ckpt_candidates = [
        Path(os.environ.get("GRAPHAPI_BOXER_CHECKPOINTS_RUNTIME", "/models/boxer/ckpts")) / ckpt_name,
        Path(os.environ.get("BOXER_ROOT", "/opt/boxer")) / "ckpts" / ckpt_name,
        Path(os.environ.get("BOXER_CHECKPOINT_DIR", "")) / ckpt_name if os.environ.get("BOXER_CHECKPOINT_DIR") else Path("/nonexistent"),
        repo_root / "models/boxer/ckpts" / ckpt_name,
    ]
    ckpt_path = next((p for p in ckpt_candidates if p.is_file()), None)
    if ckpt_path is None:
        raise FileNotFoundError(
            f"{ckpt_name} not found in {[str(p) for p in ckpt_candidates]}; "
            "run tools/download_boxer_checkpoints.sh"
        )
    return owl_dir, ckpt_path


def _load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _per_class_nms(boxes, scores, labels, iou_threshold: float):
    import torch
    keep = []
    for cls in labels.unique():
        cls_idx = (labels == cls).nonzero(as_tuple=True)[0]
        cls_scores = scores[cls_idx]
        cls_boxes = boxes[cls_idx]
        order = cls_scores.argsort(descending=True)
        cls_idx = cls_idx[order]
        cls_boxes = cls_boxes[order]
        suppressed = torch.zeros(len(cls_idx), dtype=torch.bool)
        for i in range(len(cls_idx)):
            if suppressed[i]:
                continue
            keep.append(int(cls_idx[i].item()))
            if i + 1 >= len(cls_idx):
                break
            ix1 = torch.max(cls_boxes[i, 0], cls_boxes[i + 1:, 0])
            iy1 = torch.max(cls_boxes[i, 1], cls_boxes[i + 1:, 1])
            ix2 = torch.min(cls_boxes[i, 2], cls_boxes[i + 1:, 2])
            iy2 = torch.min(cls_boxes[i, 3], cls_boxes[i + 1:, 3])
            inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
            area_i = (cls_boxes[i, 2] - cls_boxes[i, 0]) * (cls_boxes[i, 3] - cls_boxes[i, 1])
            area_j = (cls_boxes[i + 1:, 2] - cls_boxes[i + 1:, 0]) * (cls_boxes[i + 1:, 3] - cls_boxes[i + 1:, 1])
            iou = inter / (area_i + area_j - inter + 1e-6)
            suppressed[i + 1:] |= iou > iou_threshold
    keep.sort()
    return keep


class TaskDrivenOwlv2Detector:
    """Fast local OWLv2 open-vocabulary detector dedicated to ObjectNav Task-Driven 3DSG."""

    def __init__(self, target: str, cfg: dict | None = None, excluded_labels=(), log_fn=None):
        import torch
        import torch.nn as nn

        self._lock = threading.Lock()
        self._log_fn = log_fn
        td_cfg = (((cfg or {}).get("task") or {}).get("objectnav") or {}).get("task_driven_3dsg") or {}
        self.target = _clean_term(target)
        self.threshold = float(td_cfg.get("threshold", 0.22))
        self.target_threshold = float(td_cfg.get("target_threshold", 0.16))
        self.nms_iou_threshold = float(td_cfg.get("nms_iou_threshold", 0.50))
        self.max_detections = max(1, int(td_cfg.get("max_detections", 16)))
        self.max_carriers = max(0, int(td_cfg.get("max_carriers", 12)))
        self.min_box_frac = float(td_cfg.get("min_box_frac", 0.02))
        self.max_box_frac = float(td_cfg.get("max_box_frac", 0.98))
        self.base_furniture = tuple(td_cfg.get("base_furniture") or DEFAULT_BASE_FURNITURE)
        self.excluded_labels = list(excluded_labels or ())

        owl_dir, ckpt_path = _resolve_owl_assets()
        owlv2_mod = _load_module_from_path("_td_owlv2_model", owl_dir / "owlv2_model.py")
        tok_mod = _load_module_from_path("_td_clip_tokenizer", owl_dir / "clip_tokenizer.py")

        t0 = time.perf_counter()
        checkpoint = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        model_cfg = checkpoint["config"]
        self.image_mean = torch.tensor(model_cfg["image_mean"]).view(1, 3, 1, 1)
        self.image_std = torch.tensor(model_cfg["image_std"]).view(1, 3, 1, 1)
        self.native_size = tuple(int(x) for x in model_cfg["image_size"])

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        precision = str(td_cfg.get("precision", "auto") or "auto").strip().lower()
        if precision == "bfloat16":
            self.use_bfloat16 = self.device == "cuda"
        elif precision == "float32":
            self.use_bfloat16 = False
        else:
            self.use_bfloat16 = self.device == "cuda" and torch.cuda.is_bf16_supported()

        self.text_encoder = torch.jit.load(io.BytesIO(checkpoint["text_encoder"]), map_location="cpu")
        self.text_encoder.eval()
        self.tokenizer = tok_mod.CLIPTokenizer(
            vocab=checkpoint["tokenizer_vocab"],
            merges=checkpoint["tokenizer_merges"],
            max_length=model_cfg["max_seq_length"],
        )

        # Build VisionDetectorWrapper directly from owlv2_model.py (no owl_wrapper / utils import).
        sd = checkpoint["vision_detector_state_dict"]
        hidden_size = sd["embeddings.patch_embedding.weight"].shape[0]
        patch_size = sd["embeddings.patch_embedding.weight"].shape[2]
        num_positions = sd["embeddings.position_embedding.weight"].shape[0]
        intermediate_size = sd["encoder.layers.0.mlp.fc1.weight"].shape[0]
        num_heads = hidden_size // 64
        num_layers = max(int(k.split(".")[2]) for k in sd if k.startswith("encoder.layers.")) + 1
        query_dim = sd["class_head.dense0.weight"].shape[0]

        class _VisionDetector(nn.Module):
            def __init__(self_inner):
                super().__init__()
                self_inner.embeddings = owlv2_mod.CLIPVisionEmbeddings(hidden_size, patch_size, num_positions)
                self_inner.pre_layernorm = nn.LayerNorm(hidden_size)
                self_inner.encoder = owlv2_mod.CLIPEncoder(hidden_size, num_layers, num_heads, intermediate_size)
                self_inner.post_layernorm = nn.LayerNorm(hidden_size)
                self_inner.layer_norm = nn.LayerNorm(hidden_size)
                self_inner.class_head = owlv2_mod.Owlv2ClassPredictionHead(hidden_size, query_dim)
                self_inner.box_head = owlv2_mod.Owlv2BoxPredictionHead(hidden_size)
                self_inner.sigmoid = nn.Sigmoid()
                self_inner.register_buffer("box_bias", torch.zeros(num_positions - 1, 4))

            def forward(self_inner, pixel_values, query_embeds, query_mask):
                hidden_states = self_inner.encoder(self_inner.pre_layernorm(self_inner.embeddings(pixel_values)))
                image_embeds = self_inner.post_layernorm(hidden_states)
                cls_tok = torch.broadcast_to(image_embeds[:, :1, :], image_embeds[:, 1:, :].shape)
                image_feats = self_inner.layer_norm(image_embeds[:, 1:, :] * cls_tok)
                pred_logits, _ = self_inner.class_head(image_feats, query_embeds.unsqueeze(0), query_mask.unsqueeze(0))
                pred_boxes = self_inner.sigmoid(self_inner.box_head(image_feats) + self_inner.box_bias)
                return pred_logits, pred_boxes

        det = _VisionDetector()
        det.load_state_dict(sd)
        det.to(device=self.device, dtype=torch.bfloat16 if self.use_bfloat16 else torch.float32)
        det.eval()
        self.vision_detector = det

        # Seed initial vocab from cached offline/online HyLR template so frame 1 already has
        # carriers, aliases, and confusable distractors.
        tmpl = lookup_cached_template(self.target, cfg)
        aliases, carriers = extract_template_terms(tmpl, max_carriers=self.max_carriers)
        confusables = extract_template_confusables(tmpl)
        self.distractors = tuple(td_cfg.get("distractors") or DEFAULT_DISTRACTORS)
        self.prompts: list[str] = []
        self.target_prompts: set[str] = set()
        self.distractor_prompts: set[str] = set()
        self.text_embeddings = None
        self.query_mask = None
        self.per_prompt_thresholds = None
        self.is_distractor_prompt = None
        self.update_vocab(aliases=aliases, carriers=carriers, confusables=confusables)

        # Warmup one forward pass so first real frame has no CUDA init stall.
        with torch.inference_mode():
            dummy = torch.zeros(
                1, 3, self.native_size[0], self.native_size[1],
                device=self.device, dtype=torch.bfloat16 if self.use_bfloat16 else torch.float32,
            )
            self.vision_detector(dummy, self.text_embeddings, self.query_mask)

        dt = time.perf_counter() - t0
        self._log(
            "info",
            f"[TASK-3DSG][OWLv2] ready in {dt:.2f}s on {self.device} "
            f"({'bf16' if self.use_bfloat16 else 'fp32'}) | target={self.target!r} | "
            f"{len(self.prompts)} prompts (target_set={sorted(self.target_prompts)}): {self.prompts}",
        )

    def _log(self, level: str, message: str):
        if self._log_fn is not None:
            self._log_fn(level, message)
        else:
            print(message, flush=True)

    def update_vocab(self, *, aliases=(), carriers=(), confusables=(), target: str | None = None):
        """Thread-safe prompt update (called at init and when info_gain_node publishes a template)."""
        import torch

        tgt = _clean_term(target) if target else self.target
        prompts, target_set, distractor_set = build_task_vocab(
            tgt,
            aliases=aliases,
            carriers=carriers,
            confusables=confusables,
            base_furniture=self.base_furniture,
            distractors=self.distractors,
            max_carriers=self.max_carriers,
            excluded_labels=self.excluded_labels,
        )
        if not prompts:
            return False
        with self._lock:
            if (
                prompts == self.prompts
                and target_set == self.target_prompts
                and distractor_set == self.distractor_prompts
            ):
                return False
            tokens = self.tokenizer(prompts)
            with torch.no_grad():
                embeds = self.text_encoder(tokens["input_ids"], tokens["attention_mask"])
            embeds = embeds.to(device=self.device, dtype=torch.bfloat16 if self.use_bfloat16 else torch.float32)
            self.prompts = prompts
            self.target_prompts = target_set
            self.distractor_prompts = distractor_set
            self.text_embeddings = embeds
            self.query_mask = torch.ones(len(prompts), dtype=torch.bool, device=self.device)
            self.per_prompt_thresholds = torch.tensor(
                [self.target_threshold if p in target_set else self.threshold for p in prompts],
                dtype=torch.float32,
                device=self.device,
            )
            self.is_distractor_prompt = torch.tensor(
                [p in distractor_set for p in prompts],
                dtype=torch.bool,
                device=self.device,
            )
        self._log(
            "info",
            f"[TASK-3DSG][OWLv2] vocab updated ({len(prompts)} prompts: "
            f"{len(target_set)} target, {len(distractor_set)} distractors; "
            f"target_thr={self.target_threshold}, carrier_thr={self.threshold}): {prompts}",
        )
        return True

    def detect(self, bgr_image: np.ndarray) -> tuple[list[SceneObject], float]:
        """Run OWLv2 on a BGR frame; return (List[SceneObject], elapsed_ms)."""
        import torch
        import torch.nn.functional as F

        t0 = time.perf_counter()
        if bgr_image is None or bgr_image.ndim != 3:
            return [], 0.0
        hh, ww = bgr_image.shape[:2]
        rgb = np.ascontiguousarray(bgr_image[:, :, ::-1])

        with self._lock:
            prompts = list(self.prompts)
            target_set = set(self.target_prompts)
            text_embeddings = self.text_embeddings
            query_mask = self.query_mask
            thresholds = self.per_prompt_thresholds
            is_distractor = self.is_distractor_prompt

            with torch.inference_mode():
                img_t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float()
                pixel_values = F.interpolate(img_t, size=self.native_size, mode="bicubic", align_corners=False)
                pixel_values = (pixel_values / 255.0 - self.image_mean) / self.image_std
                pixel_values = pixel_values.to(
                    device=self.device,
                    dtype=torch.bfloat16 if self.use_bfloat16 else torch.float32,
                )
                logits, pred_boxes = self.vision_detector(pixel_values, text_embeddings, query_mask)
                logits = logits.float()[0]
                pred_boxes = pred_boxes.float()[0]

                probs = torch.sigmoid(logits)
                scores_all, labels_all = torch.max(probs, dim=-1)
                per_det_thr = thresholds[labels_all]
                keep = (scores_all > per_det_thr) & (~is_distractor[labels_all])
                if not torch.any(keep):
                    return [], (time.perf_counter() - t0) * 1000.0

                scores = scores_all[keep].cpu()
                labels = labels_all[keep].cpu()
                cx, cy, bw, bh = pred_boxes[keep].cpu().unbind(-1)
                x1 = (cx - bw / 2.0) * ww
                y1 = (cy - bh / 2.0) * hh
                x2 = (cx + bw / 2.0) * ww
                y2 = (cy + bh / 2.0) * hh
                boxes = torch.stack([x1, y1, x2, y2], dim=-1)

                w_frac = (x2 - x1) / max(1.0, float(ww))
                h_frac = (y2 - y1) / max(1.0, float(hh))
                size_ok = (
                    (w_frac >= self.min_box_frac)
                    & (h_frac >= self.min_box_frac)
                    & (w_frac <= self.max_box_frac)
                    & (h_frac <= self.max_box_frac)
                )
                boxes = boxes[size_ok]
                scores = scores[size_ok]
                labels = labels[size_ok]
                if len(boxes) == 0:
                    return [], (time.perf_counter() - t0) * 1000.0

                if self.nms_iou_threshold < 1.0:
                    # Collapse overlapping boxes across synonymous target prompts (e.g.
                    # "stair" / "stairs" / "staircase" / "steps") into a single NMS group
                    # so VitSAM and downstream VLM [CONFIRM] do not duplicate work.
                    nms_labels = labels.clone()
                    target_idx_set = {i for i, p in enumerate(prompts) if p in target_set}
                    if target_idx_set:
                        for tidx in target_idx_set:
                            nms_labels[nms_labels == tidx] = -1
                    nms_keep = _per_class_nms(boxes, scores, nms_labels, self.nms_iou_threshold)
                    boxes = boxes[nms_keep]
                    scores = scores[nms_keep]
                    labels = labels[nms_keep]

        candidates = []
        canonical_target = self.target
        for idx in range(len(boxes)):
            lbl = prompts[int(labels[idx].item())]
            clipped = clip_pixel_bbox(boxes[idx].tolist(), ww, hh)
            if clipped is None:
                continue
            sc = float(scores[idx].item())
            is_tgt = lbl in target_set
            emit_lbl = canonical_target if (is_tgt and canonical_target) else lbl
            candidates.append((is_tgt, sc, emit_lbl, clipped))

        # Prioritize target detections first, then highest-confidence carriers/furniture.
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        candidates = candidates[:self.max_detections]

        objects = []
        for _is_tgt, sc, lbl, clipped in candidates:
            color = dominant_color_name(bgr_image, clipped)
            objects.append(
                SceneObject(
                    label=lbl,
                    description="unknown",
                    color=color,
                    material="unknown",
                    shape="unknown",
                    bbox=clipped,
                    score=sc,
                )
            )
        return objects, (time.perf_counter() - t0) * 1000.0
