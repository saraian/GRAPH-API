"""Use RTNav's OWLv2, MobileSAM and PointNav for the OVON DAgRL+OD reproduction."""

import argparse
import base64
from pathlib import Path
from functools import wraps
from io import BytesIO
import json
import math
from multiprocessing.connection import Client, Listener
import time

import numpy as np


# Match the depth normalization saved with VLFM's PointNav checkpoint.
POINTNAV_MIN_DEPTH_M = 0.5
POINTNAV_MAX_DEPTH_M = 5.0


def request(socket, kind, **fields):
    buffer = BytesIO()
    np.savez(buffer, kind=kind, **fields)
    with Client(socket, family="AF_UNIX") as connection:
        connection.send_bytes(buffer.getvalue())
        if not connection.poll(120):
            raise RuntimeError("DAgRL+OD model service timed out")
        response = json.loads(connection.recv_bytes())
    if response["decision"] not in ("ready", "explore", "0", "1", "2", "3"):
        raise RuntimeError(f"DAgRL+OD model service failed with response {response!r}")
    return response


def configure_sensors(config):
    from habitat.config.default_structured_configs import (
        CompassSensorConfig, GPSSensorConfig, HabitatSimDepthSensorConfig,
    )
    from omegaconf import OmegaConf

    sensors = config.habitat.simulator.agents.main_agent.sim_sensors
    rgb = sensors.rgb_sensor
    rgb_config = OmegaConf.to_container(rgb, resolve=True)
    camera = {name: rgb_config[name]
              for name in ("width", "height", "hfov", "position", "orientation")}
    depth = HabitatSimDepthSensorConfig(
        **camera, min_depth=POINTNAV_MIN_DEPTH_M, max_depth=POINTNAV_MAX_DEPTH_M,
        normalize_depth=True,
    )
    sensors.depth_sensor = OmegaConf.structured(depth)
    config.habitat.task.lab_sensors.gps_sensor = OmegaConf.structured(GPSSensorConfig())
    config.habitat.task.lab_sensors.compass_sensor = OmegaConf.structured(CompassSensorConfig())
    return np.array([rgb.hfov, rgb.position[1], depth.min_depth, depth.max_depth])


def camera_rotation(sim):
    from quaternion import as_rotation_matrix

    pose = sim.get_agent_state()
    relative = pose.rotation.inverse() * pose.sensor_states["depth"].rotation
    # VLFM uses forward, left, up. Habitat uses right, up, backward.
    basis = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]])
    return basis.T @ as_rotation_matrix(relative) @ basis


def goal_distance(metrics):
    distance = float(metrics["distance_to_goal"])
    return distance if math.isfinite(distance) else None


def save_frame(directory, env, action, frame, response):
    from PIL import Image, ImageDraw
    from quaternion import as_rotation_matrix, from_float_array

    episode = env.current_episode
    target = directory / Path(episode.scene_id).parent.name / str(episode.episode_id)
    target.mkdir(parents=True, exist_ok=True)
    rgb = Image.fromarray(frame["rgb"][..., :3])
    rgb.save(target / f"{action:03d}-rgb.png")
    overlay = rgb.copy()
    mask = Image.open(BytesIO(base64.b64decode(response["mask_png"]))).convert("L")
    overlay.paste((255, 0, 170), mask=mask.point(lambda value: 100 if value else 0))
    draw = ImageDraw.Draw(overlay)
    for box, score in zip(response["boxes"], response["scores"]):
        xy = np.asarray(box) * [rgb.width, rgb.height, rgb.width, rgb.height]
        draw.rectangle(tuple(xy), outline="yellow", width=3)
        draw.text(tuple(xy[:2]), f"{score:.2f}", fill="yellow", stroke_width=1, stroke_fill="black")
    overlay.save(target / f"{action:03d}-overlay.png")
    goal = response.get("target_xy_episodic_m")
    if goal is None:
        return
    x, y = goal
    qx, qy, qz, qw = episode.start_rotation
    rotation = as_rotation_matrix(from_float_array([qw, qx, qy, qz]))
    world = episode.start_position + rotation @ np.array([-y, 0, -x])
    robot = np.asarray(env.sim.get_agent_state().position)[[0, 2]]
    viewpoints = env.task.measurements.measures["distance_to_goal"]._episode_view_points
    points = np.asarray(viewpoints)[:, [0, 2]]
    predicted = world[[0, 2]]
    all_points = np.vstack([robot, predicted, points])
    minimum = all_points.min(axis=0)
    scale = 520 / max(float(np.ptp(all_points, axis=0).max()), 1)
    def pixel(point):
        return tuple((point - minimum) * scale + [30, 55])
    plan = Image.new("RGB", (580, 610), "white")
    pen = ImageDraw.Draw(plan)
    pen.text((12, 12), "Blue: OVON viewpoints    Black: robot    Red: PointNav goal", fill="black")
    for point in points:
        cx, cy = pixel(point)
        pen.ellipse((cx-2, cy-2, cx+2, cy+2), fill="royalblue")
    for point, color in [(robot, "black"), (predicted, "red")]:
        cx, cy = pixel(point)
        pen.line([(cx-5, cy-5), (cx+5, cy+5)], fill=color, width=3)
        pen.line([(cx-5, cy+5), (cx+5, cy-5)], fill=color, width=3)
    plan.save(target / f"{action:03d}-map.png")


def switch_actions(env_type, explorer_policy, socket, camera, frames=None):
    """Evaluate detection on the raw frame before dispatching each simulator action."""
    original_reset, original_step = env_type.reset, env_type.step
    original_act = explorer_policy.act
    previous_pointnav_action = None

    @wraps(original_act)
    def act(policy, observations, hidden, prev_actions, masks, *args, **kwargs):
        if previous_pointnav_action is not None:
            # The Habitat evaluator remembers the action it proposed. Feed the explorer
            # the action the simulator executed, including when exploration resumes.
            prev_actions.fill_(previous_pointnav_action)
        return original_act(policy, observations, hidden, prev_actions, masks, *args, **kwargs)

    @wraps(original_reset)
    def reset(env, *args, **kwargs):
        nonlocal previous_pointnav_action
        previous_pointnav_action = None
        frame = original_reset(env, *args, **kwargs)
        env._ovon_od_frame = frame
        env._ovon_od_diagnostics = {
            "actions": 0, "detector_frames": 0, "frames_with_target_detection": 0,
            "first_detection_action": None, "handoff": None, "pointnav_goals": [],
        }
        return frame

    @wraps(original_step)
    def step(env, action, **kwargs):
        nonlocal previous_pointnav_action
        frame = env._ovon_od_frame
        stats = env._ovon_od_diagnostics
        capture = frames is not None and stats["handoff"] is None
        response = request(socket, "step", capture=capture, reset=stats["actions"] == 0, camera=camera,
                           target=env.current_episode.object_category, rgb=frame["rgb"],
                           depth=frame["depth"], gps=frame["gps"], compass=frame["compass"],
                           rotation=camera_rotation(env.sim))
        decision = response["decision"]
        if decision == "ready":
            raise RuntimeError("DAgRL+OD model service returned no action decision")
        stats["actions"] += 1
        if capture and "mask_png" in response and (
            stats["first_detection_action"] is None or response.get("target_xy_episodic_m") is not None
        ):
            save_frame(frames, env, stats["actions"], frame, response)
        if "detections" in response:
            stats["detector_frames"] += 1
            if response["detections"] > 0:
                stats["frames_with_target_detection"] += 1
                if stats["first_detection_action"] is None:
                    stats["first_detection_action"] = stats["actions"]
        goal = response.get("target_xy_episodic_m")
        goals = stats["pointnav_goals"]
        if goal != (goals[-1]["target_xy_episodic_m"] if goals else None):
            goals.append({"action": stats["actions"], "target_xy_episodic_m": goal})
        if goal is not None and stats["handoff"] is None:
            stats["handoff"] = {
                "action": stats["actions"],
                "target_xy_episodic_m": goal,
                "agent_xy_episodic_m": [float(frame["gps"][0]), -float(frame["gps"][1])],
                "distance_to_goal_m": goal_distance(env.get_metrics()),
            }
        previous_pointnav_action = None
        if decision != "explore":
            # VLFM defines these four actions in the same order as Habitat ObjectNav.
            action = ("stop", "move_forward", "turn_left", "turn_right")[int(decision)]
            previous_pointnav_action = tuple(env.task.actions).index(action)
        result = original_step(env, action, **kwargs)
        env._ovon_od_frame = result
        return result

    env_type.reset, env_type.step = reset, step
    explorer_policy.act = act


def make_policy():
    import torch
    from depth_camera_filtering import filter_depth
    from vlfm.policy.base_objectnav_policy import BaseObjectNavPolicy
    from vlfm.utils.geometry_utils import xyz_yaw_to_tf_matrix
    from vlfm.vlm.owlv2 import OWLv2
    from vlfm.vlm.sam import MobileSAM

    class ByteMaskSAM(MobileSAM):
        def segment_bbox(self, image, bbox):
            return super().segment_bbox(image, bbox).astype(np.uint8)

    class ApproachPolicy(BaseObjectNavPolicy):
        def __init__(self):
            super().__init__(pointnav_policy_path="data/pointnav_weights.pth",
                             depth_image_shape=(224, 224), pointnav_stop_radius=0.9,
                             object_map_erosion_size=5, visualize=False, compute_frontiers=False)
            self._object_detector = OWLv2()
            self._mobile_sam = ByteMaskSAM("data/mobile_sam.pt", device="cpu")
            self._stop_action = torch.zeros((1, 1), device="cuda", dtype=torch.long)
            self.goal = None

        @torch.inference_mode()
        def decide(self, rgb, depth, gps, compass, camera, rotation):
            self.detections = None
            hfov, height, min_depth, max_depth = camera
            x, y = gps
            heading = compass.item()
            position = np.array([x, -y, height])
            filtered = filter_depth(depth.reshape(rgb.shape[:2]), blur_type=None)
            if np.any((filtered > 0) & (filtered < 1)):
                # Update the object point cloud on every usable frame, including during PointNav.
                focal = rgb.shape[1] / (2 * np.tan(np.deg2rad(hfov) / 2))
                transform = xyz_yaw_to_tf_matrix(position, heading)
                transform[:3, :3] = transform[:3, :3] @ rotation
                detections = self._update_object_map(rgb, filtered, transform, min_depth, max_depth, focal, focal)
                self.frame_detections = detections
                self.detections = detections.num_detections
            previous_goal = self.goal
            self.goal = self._get_target_object_location(position[:2])
            if self.goal is None:
                if previous_goal is not None:
                    self._pointnav_policy.reset()
                    self._last_goal = np.zeros(2)
                    self._num_steps = 0
                return "explore"
            if previous_goal is None:
                print(f"DAgRL+OD detected {self._target_object!r}. Switching to PointNav.", flush=True)
            self._observations_cache = {
                "nav_depth": torch.as_tensor(depth, device="cuda").unsqueeze(0),
                "robot_xy": position[:2],
                "robot_heading": heading,
            }
            action = self._pointnav(self.goal, stop=True).item()
            self._num_steps += 1
            return str(action)

        def verify(self):
            from unittest.mock import patch
            from vlfm.vlm.detections import ObjectDetections

            rgb = np.zeros((640, 360, 3), dtype=np.uint8)
            depth = np.full((640, 360, 1), 0.3, dtype=np.float32)
            self._reset()
            self.set_target_object("chair")
            self._object_detector.predict(rgb, caption="chair .")
            if self._mobile_sam.segment_bbox(rgb, [90, 160, 270, 480]).shape != rgb.shape[:2]:
                raise RuntimeError("MobileSAM returned an unexpected mask shape")
            detection = ObjectDetections(boxes=torch.tensor([[0.25, 0.25, 0.75, 0.75]]),
                                         logits=torch.tensor([0.9]), phrases=["chair"],
                                         image_source=rgb, fmt="xyxy")
            mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
            mask[160:480, 90:270] = 1
            camera = [42, 1.31, POINTNAV_MIN_DEPTH_M, POINTNAV_MAX_DEPTH_M]
            frame = (rgb, depth, np.zeros(2), np.zeros(1), camera, np.eye(3))
            with patch.object(self._object_detector, "predict", return_value=detection) as detect:
                with patch.object(self._mobile_sam, "segment_bbox", return_value=mask):
                    actions = [self.decide(*frame)]
                    first_goal = self.goal
                    closer_depth = np.full_like(depth, 0.18)
                    actions.append(self.decide(rgb, closer_depth, *frame[2:]))
                if (detect.call_count != 2 or first_goal is None or self.goal is None
                        or np.linalg.norm(first_goal - self.goal) <= 0.1
                        or any(action not in ("0", "1", "2", "3") for action in actions)):
                    raise RuntimeError(f"DAgRL+OD did not update its PointNav goal: {actions}")
            self.goal = None
            self._reset()

    return ApproachPolicy()


def serve(socket):
    policy = make_policy()
    with Listener(socket, family="AF_UNIX") as listener:
        while True:
            with listener.accept() as connection:
                try:
                    payload = connection.recv_bytes()
                except EOFError:
                    continue
                with np.load(BytesIO(payload), allow_pickle=False) as message:
                    kind = message["kind"].item()
                    if kind in ("ping", "check"):
                        if kind == "check":
                            policy.verify()
                        response = {"decision": "ready"}
                    else:
                        if message["reset"].item():
                            policy.goal = None
                            policy._reset()
                            policy.set_target_object(message["target"].item())
                        decision = policy.decide(*(message[key] for key in
                                                   ("rgb", "depth", "gps", "compass", "camera", "rotation")))
                        response = {"decision": decision}
                        if policy.detections is not None:
                            response["detections"] = int(policy.detections)
                        if message["capture"].item() and policy.detections:
                            from PIL import Image
                            buffer = BytesIO()
                            Image.fromarray(policy._object_masks * 255).save(buffer, format="PNG")
                            response.update(mask_png=base64.b64encode(buffer.getvalue()).decode("ascii"),
                                            boxes=policy.frame_detections.boxes.tolist(),
                                            scores=policy.frame_detections.logits.tolist())
                        if policy.goal is not None:
                            response["target_xy_episodic_m"] = policy.goal.tolist()
                connection.send_bytes(json.dumps(response, allow_nan=False).encode("utf-8"))


def wait_for_service(socket, verify=False):
    deadline = time.monotonic() + 120
    while True:
        try:
            if request(socket, "check" if verify else "ping")["decision"] != "ready":
                raise RuntimeError("DAgRL+OD model service did not finish its startup check")
            if verify:
                print("Verified OWLv2, MobileSAM, and PointNav goal updates on synthetic frames")
            return
        except (FileNotFoundError, ConnectionRefusedError):
            if time.monotonic() >= deadline:
                raise RuntimeError("DAgRL+OD model service did not start") from None
            time.sleep(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("socket")
    serve(parser.parse_args().socket)
