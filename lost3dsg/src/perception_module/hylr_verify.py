"""HyLR lifecycle P3, L2/verify: re-view a target candidate whose VLM "no" came from an unusable crop.

# *****
# Date: 2026-12-14
# Editor: WangZX
# Remark: The VLM confirms a target candidate on the crop captured when the object was admitted. When that view
#         is cut by the image border or tiny (a towel seen at the right edge of the frame, run 152328z), the VLM
#         answers "none of these" correctly for the crop and the object was rejected for good. This module grades
#         a view (crop_grade), follows the detections the perception archives (DetectionTail), finds the views of
#         one object (views_of / best_view) and builds a centred crop with context and the object's box drawn
#         in, from the archived frame (build_view_crop). info_gain_node wires it into the L2 ladder "verify"
#         (recrop -> approach_view -> alt_side_view; exhausted = final rejection, no escalation).
#         2026-12-15: + look_up_view after recrop (see cut_edges).
#         Pure Python; cv2 / numpy are imported only by build_view_crop.
# *****
"""
import json
import math
import os
import re

VERIFY_DEFAULTS = {
    "verify_border_px": 4,          # a 2D box within this many px of the image border is cut by it
    "verify_min_side_px": 40,       # a 2D box shorter than this on either side is too small to judge
    "verify_min_area": 0.004,       # ... or covering less than this share of the image
    "verify_match_m": 0.6,          # a detection belongs to the object when its 3D centre is this close
    "verify_view_m": 1.2,           # stand-off distance of the approach / other-side viewpoint
    "verify_window_s": 75.0,        # an approach succeeds or fails within this time (no qualified view = failed)
    "verify_negatives": 2,          # VLM "no" on this many qualified views = final rejection
    "verify_pad": 0.6,              # context around the box, as a share of its size on each side
    "verify_crop_px": 448,          # longest side of the crop sent to the VLM
    # 2026-12-15 WangZX: look-up rung and large objects cut on one side
    "verify_large_area": 0.12,      # a box this large (share of the image) cut by ONE border still counts as ok
    "verify_look_max_m": 3.0,       # look_up_view stands at the admission distance, clamped to [view_m, this]
}


def verify_params(cfg=None):
    p = dict(VERIFY_DEFAULTS)
    for k, v in (cfg or {}).items():
        if k in p:
            p[k] = v
    for k in ("verify_border_px", "verify_min_side_px", "verify_negatives", "verify_crop_px"):
        p[k] = max(0, int(p[k]))
    return p


# *****
# Date: 2026-12-15
# Editor: WangZX
# Remark: cut_edges names the borders a 2D box touches (top / bottom / left / right), so the ladder can pick the
#         fix by direction: a top cut (a tall or wall-mounted object above the camera's view) is fixed by raising
#         the camera (look_up_view), not by driving closer, which cuts more of it. A large box cut by one border
#         only (a wardrobe whose top is out of view) is graded ok: enough of it is in view to judge.
# *****
def cut_edges(bbox_2d, width, height, params=None):
    """-> list of the borders the box touches, in left / top / right / bottom order ([] = none or no box)."""
    p = verify_params(params)
    try:
        x0, y0, x1, y1 = (float(v) for v in bbox_2d[:4])
        width, height = float(width), float(height)
    except (TypeError, ValueError):
        return []
    m = float(p["verify_border_px"])
    return [side for side, hit in (("left", x0 <= m), ("top", y0 <= m), ("right", x1 >= width - m),
                                   ("bottom", y1 >= height - m)) if hit]


def crop_grade(bbox_2d, width, height, params=None):
    """-> (grade, detail): grade "ok" | "truncated" | "small" | None (no box / no image size)."""
    p = verify_params(params)
    try:
        x0, y0, x1, y1 = (float(v) for v in bbox_2d[:4])
        width, height = float(width), float(height)
    except (TypeError, ValueError):
        return None, "no 2D box"
    if width <= 0 or height <= 0:
        return None, "no image size"
    cut = cut_edges(bbox_2d, width, height, p)
    w, h = x1 - x0, y1 - y0
    area = (w * h) / (width * height)
    if len(cut) == 1 and area >= float(p["verify_large_area"]):
        return "ok", f"box {w:.0f}x{h:.0f} px ({area:.1%} of the image), large, cut by the {cut[0]} border"
    if cut:
        return "truncated", (f"box cut by the {'/'.join(cut)} border "
                             f"({x0:.0f}-{x1:.0f} x {y0:.0f}-{y1:.0f} px of {width:.0f}x{height:.0f})")
    if min(w, h) < float(p["verify_min_side_px"]) or area < float(p["verify_min_area"]):
        return "small", f"box {w:.0f}x{h:.0f} px ({area:.1%} of the image)"
    return "ok", f"box {w:.0f}x{h:.0f} px ({area:.1%} of the image)"


# *****
# Date: 2026-12-15
# Editor: WangZX
# Remark: Targets usually above the camera's view at the base pitch (task.objectnav.look_up.labels): a label is
#         "high" when one of its words (plural folded) is a keyword. look_up_distance places look_up_view at the
#         distance the object was admitted from, clamped to [view_m, max_m].
# *****
LOOK_UP_LABELS = ("window", "shutter", "shade", "curtain", "picture", "painting", "photo", "poster", "frame",
                  "mirror", "clock", "tv", "television", "wardrobe", "closet", "refrigerator", "fridge",
                  "cabinet", "shelf", "lamp")


def high_label(label, keywords=LOOK_UP_LABELS):
    words = {w[:-1] if len(w) > 3 and w.endswith("s") else w
             for w in re.split(r"[^a-z]+", str(label or "").lower()) if w}
    return any(str(k).strip().lower() in words for k in (keywords or ()))


def look_up_distance(camera_xy, obj_xy, params=None):
    p = verify_params(params)
    lo, hi = float(p["verify_view_m"]), max(float(p["verify_view_m"]), float(p["verify_look_max_m"]))
    try:
        d = math.dist([float(v) for v in camera_xy[:2]], [float(v) for v in obj_xy[:2]])
    except (TypeError, ValueError, IndexError):
        return lo
    return max(lo, min(hi, d))


def bbox_center(b):
    """Centre (x, y, z) of a 3D box dict (x_min .. z_max, or oriented_center), or None."""
    b = b or {}
    c = b.get("oriented_center")
    try:
        if c:
            return tuple(float(v) for v in c[:3])
        return tuple((float(b[f"{a}_min"]) + float(b[f"{a}_max"])) / 2.0 for a in "xyz")
    except (KeyError, TypeError, ValueError):
        return None


def _stamp(value):
    """frame stamps are "sec_nanosec" strings in the archive."""
    try:
        if isinstance(value, str) and "_" in value:
            sec, nsec = value.split("_", 1)
            return float(sec) + float(nsec) * 1e-9
        return float(value)
    except (TypeError, ValueError):
        return None


class DetectionTail:
    """Follows detections.jsonl (perception's detection archive) incrementally: compact rows only."""

    def __init__(self, path, keep=4000):
        self.path, self.keep = path, int(keep)
        self.offset = 0
        self.rows = []

    def poll(self):
        try:
            with open(self.path, "rb") as fh:
                fh.seek(self.offset)
                data = fh.read()
        except OSError:
            return self.rows
        end = data.rfind(b"\n")
        if end < 0:
            return self.rows
        self.offset += end + 1
        for line in data[:end].splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            center = bbox_center(r.get("bbox_3d"))
            if center is None or not r.get("bbox_2d") or not r.get("frame_id"):
                continue
            self.rows.append({"id": r.get("detection_id") or f"{r['frame_id']}:{len(self.rows)}",
                              "frame_id": str(r["frame_id"]), "t": _stamp(r.get("stamp") or r["frame_id"]),
                              "label": str(r.get("label") or ""), "bbox_2d": list(r["bbox_2d"][:4]),
                              "center": center, "camera": (r.get("camera_position") or [None, None])[:3]})
        self.rows = self.rows[-self.keep:]
        return self.rows


def views_of(rows, center, match_m, since=None):
    """Detections whose 3D centre is within match_m of the object's centre (any label: the detector may name
    the same thing differently), oldest first."""
    if center is None:
        return []
    out = []
    for r in rows:
        if since is not None and (r.get("t") is None or r["t"] < since):
            continue
        if math.dist(r["center"][:3], center[:3]) <= float(match_m):
            out.append(r)
    return out


def best_view(views, size_of, params=None, exclude=()):
    """The qualified view (grade ok) with the largest box, not in `exclude`; -> (row, detail) or (None, why).
    size_of(frame_id) -> (width, height) or None (frame not archived)."""
    best, why = None, "no view of the object"
    for r in views:
        if r["id"] in exclude:
            continue
        size = size_of(r["frame_id"])
        if not size:
            why = "frame not archived"
            continue
        grade, detail = crop_grade(r["bbox_2d"], size[0], size[1], params)
        if grade != "ok":
            why = detail
            continue
        x0, y0, x1, y1 = r["bbox_2d"]
        area = (x1 - x0) * (y1 - y0)
        if best is None or area > best[0]:
            best = (area, r, detail)
    return (best[1], best[2]) if best else (None, why)


def frame_path(output_dir, frame_id):
    return os.path.join(output_dir, "frames", f"{frame_id}.jpg")


def build_view_crop(image, bbox_2d, params=None):
    """Crop with context around the box, the box drawn in red, longest side verify_crop_px; -> JPEG bytes or None.
    `image` is a BGR array (cv2.imread)."""
    import cv2
    p = verify_params(params)
    if image is None:
        return None
    h, w = image.shape[:2]
    x0, y0, x1, y1 = (float(v) for v in bbox_2d[:4])
    bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    pad = float(p["verify_pad"])
    side = max(bw, bh) * (1.0 + 2.0 * pad)              # square window: the object stays in the centre
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    wx0, wy0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    wx1, wy1 = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
    if wx1 - wx0 < 2 or wy1 - wy0 < 2:
        return None
    crop = image[wy0:wy1, wx0:wx1].copy()
    thick = max(2, int(round(max(crop.shape[:2]) / 160)))
    cv2.rectangle(crop, (int(x0) - wx0, int(y0) - wy0), (int(x1) - wx0, int(y1) - wy0), (0, 0, 255), thick)
    scale = float(p["verify_crop_px"]) / max(crop.shape[:2])
    if scale < 1.0:
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale))),
                          interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return buf.tobytes() if ok else None


def verify_prompt(options):
    """Multiple choice on the boxed object; options = [(name, cue), ...], the target first."""
    letters = "ABCDEFG"
    text = "\n".join(f"{letters[i]}) {n}" + (f" -- {cue}" if cue else "") for i, (n, cue) in enumerate(options))
    none_letter = letters[len(options)]
    return ("Look at the object inside the red rectangle (the rest of the image is context). "
            "IMPORTANT: the red rectangle is an artificial software overlay, NOT a physical border or frame.\n"
            "First objectively name what is inside the red rectangle (observed_object). "
            "Then choose an option ONLY if it clearly and unambiguously matches (do NOT mistake door panels, "
            "walls, windows/blinds, dark glossy TV/monitor screens, wall clocks, framed artwork, or small "
            f"doorway mats for the target). If uncertain or none match, choose {none_letter}.\n"
            + text + f"\n{none_letter}) none of these\n"
            'Return JSON {"observed_object": "<short plain name>", "choice": "<letter>", "reason": "<at most 15 words>"}.')


def side_viewpoint(points, obj_xy, from_xy, side):
    """Of the ring points around the object, the one on the robot's side (near) or the opposite side (far)."""
    if not points:
        return None
    if from_xy is None:
        return points[0]
    ref = math.atan2(from_xy[1] - obj_xy[1], from_xy[0] - obj_xy[0])
    if side == "far":
        ref += math.pi

    def off(p):
        a = math.atan2(p[1] - obj_xy[1], p[0] - obj_xy[0]) - ref
        return abs(math.atan2(math.sin(a), math.cos(a)))
    return min(points, key=off)
