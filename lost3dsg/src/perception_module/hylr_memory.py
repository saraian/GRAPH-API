# *****
# Date: 2026-12-10
# Editor: WangZX
# Remark: HyLR hypothesis lifecycle, P0 -- memory management skeleton (design doc 2026-12-10, sections 1, 6, 7).
#         Pure Python, no ROS.
#         Memory directory: where the long-term memories of this run live. Today it holds the semantic memory
#         M_S (online.json, the anchor-template online layer); M_I (instance.json) and M_E (experience.json)
#         join it in P3 / P4. Resolution order: env GRAPH_API_MEMORY_DIR (set per sweep by the OVON runner,
#         tools/ovon/run_episodes.py --memory) > task.objectnav.lifecycle.memory_dir > /ws/anchor_cache (the
#         location used before 2026-12-10, so a plain run reads and writes exactly what it did before).
#         Write gate: env GRAPH_API_MEMORY_WRITE=0 (runner --memory-freeze) or lifecycle.memory_write false
#         turns every long-term write-back off (ablation "w/o cross-episode memory").
#         EpisodeRecord: <run>/memory/episode_record.json, rewritten atomically (throttled) during the episode:
#         initial hypotheses, belief trace, candidate decisions, the found object and the write-back decision.
#         It is the source for later consolidation / retraction and for analysis; it is never recalled.
# *****
import json
import os
import time
from pathlib import Path

DEFAULT_MEMORY_DIR = "/ws/anchor_cache"
ONLINE_FILE = "online.json"
EXPERIENCE_FILE = "experience.json"   # 2026-12-14 WangZX: P3 episodic experience memory M_E
RECORD_VERSION = "1.0"


def memory_dir(lifecycle_cfg=None, environ=None):
    env = os.environ if environ is None else environ
    value = (env.get("GRAPH_API_MEMORY_DIR") or (lifecycle_cfg or {}).get("memory_dir") or DEFAULT_MEMORY_DIR)
    return Path(str(value))


def memory_source(lifecycle_cfg=None, environ=None):
    """Where the memory directory came from (for the record and the log)."""
    env = os.environ if environ is None else environ
    if env.get("GRAPH_API_MEMORY_DIR"):
        return "env GRAPH_API_MEMORY_DIR"
    if (lifecycle_cfg or {}).get("memory_dir"):
        return "task.objectnav.lifecycle.memory_dir"
    return "default"


def online_cache_path(anchor_cfg=None, lifecycle_cfg=None, environ=None):
    """The M_S online layer: an explicit anchor.online_cache_path still wins (pre-2026-12-10 setting)."""
    explicit = str((anchor_cfg or {}).get("online_cache_path") or "").strip()
    if explicit:
        return Path(explicit)
    return memory_dir(lifecycle_cfg, environ) / ONLINE_FILE


def experience_path(lifecycle_cfg=None, environ=None):
    """M_E (lifecycle P3, hylr_rectify.ExperienceMemory) next to the online template layer."""
    return memory_dir(lifecycle_cfg, environ) / EXPERIENCE_FILE


def write_enabled(lifecycle_cfg=None, environ=None):
    env = os.environ if environ is None else environ
    if str(env.get("GRAPH_API_MEMORY_WRITE", "")).strip().lower() in ("0", "false", "no", "off"):
        return False
    return bool((lifecycle_cfg or {}).get("memory_write", True))


class EpisodeRecord:
    """One JSON document per run; set()/append() mark it dirty, flush() writes it at most every period_s."""

    def __init__(self, out_dir, period_s=10.0, enabled=True, max_items=2000):
        self.enabled = bool(enabled) and bool(out_dir)
        self.path = Path(out_dir) / "memory" / "episode_record.json" if out_dir else None
        self.period = float(period_s)
        self.max_items = int(max_items)
        self.data = {"version": RECORD_VERSION, "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
        self.dirty = False
        self.last_flush = 0.0
        self.error = None

    def set(self, key, value):
        if self.data.get(key) != value:
            self.data[key] = value
            self.dirty = True

    def append(self, key, item):
        items = self.data.setdefault(key, [])
        items.append(item)
        if len(items) > self.max_items:
            del items[: len(items) - self.max_items]
        self.dirty = True

    def flush(self, force=False):
        """Atomic rewrite; returns True when written. Never raises (the episode must not depend on it)."""
        if not self.enabled or not self.dirty:
            return False
        now = time.monotonic()
        if not force and now - self.last_flush < self.period:
            return False
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.data["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=1, default=str))
            os.replace(tmp, self.path)
        except OSError as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            return False
        self.dirty = False
        self.last_flush = now
        return True
