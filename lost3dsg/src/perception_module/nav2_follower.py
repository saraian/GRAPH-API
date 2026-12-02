"""Drive a Habitat goto through Nav2 NavigateToPose."""

import math
import time


class Nav2Follower:
    # *****
    # Date: 2026-12-02
    # Editor: WangZX
    # Remark: on_failure(key, error) -> bool: executor hybrid hands a failed Nav2 segment (status 6: no global
    #         plan into unmapped space, or a stop short of the goal) to the grid planner. When it returns True
    #         the failure is not reported to the feed, so the goto continues instead of ending as unreachable.
    # *****
    def __init__(self, node, world, post, goal_tol, on_failure=None):
        from action_msgs.msg import GoalStatus
        from geometry_msgs.msg import Twist
        from nav_msgs.msg import Path
        from nav2_msgs.action import NavigateToPose
        from rclpy.action import ActionClient

        self.node = node
        self.world = world
        self.post = post
        self.goal_tol = goal_tol
        self.on_failure = on_failure
        self.goal_type = NavigateToPose.Goal
        self.success_status = GoalStatus.STATUS_SUCCEEDED
        self.client = ActionClient(node, NavigateToPose, "/navigate_to_pose")
        self.velocity_sub = node.create_subscription(Twist, "/graphapi/nav2_cmd_vel", self.on_velocity, 1)
        self.plan_sub = node.create_subscription(Path, "/plan", self.on_plan, 1)
        self.key = None
        self.action_key = None
        self.pending = None
        self.target = None
        self.handle = None
        self.running = False
        self.last_velocity = 0.0

    def ready(self):
        return self.client.server_is_ready()

    def sync(self, active):
        active = active or {}
        if self.key is not None and active.get("phase") != "travel":
            was_running = self.running
            self.key, self.pending, self.running = None, None, False
            if was_running and self.handle is not None:
                self.handle.cancel_goal_async()

    def navigate(self, key, target, start_xy):
        was_running = self.running
        self.key = key
        self.target = tuple(target[:2])
        self.pending = (key, self.target, tuple(start_xy))
        self.running = False
        # Humble may report success for the replacement while FollowPath still finishes
        # the previous goal. Wait for the old action's terminal result before submitting.
        if was_running and self.handle is not None:
            self.handle.cancel_goal_async()
        self.dispatch()

    def dispatch(self):
        if self.action_key is not None or self.pending is None:
            return
        key, target, start_xy = self.pending
        self.pending = None
        self.action_key = key
        goal = self.goal_type()
        goal.pose.header.frame_id = self.world
        goal.pose.header.stamp = self.node.get_clock().now().to_msg()
        x, y = target
        yaw = math.atan2(y - start_xy[1], x - start_xy[0])
        goal.pose.pose.position.x, goal.pose.pose.position.y = float(x), float(y)
        goal.pose.pose.orientation.z = math.sin(yaw / 2)
        goal.pose.pose.orientation.w = math.cos(yaw / 2)
        self.client.send_goal_async(goal).add_done_callback(lambda future: self.on_goal(key, future))

    def on_goal(self, key, future):
        try:
            handle = future.result()
        except Exception as exc:
            self.finish(key, f"Nav2 goal request failed: {exc}")
            return
        if not handle.accepted:
            self.finish(key, "Nav2 rejected the goal")
            return
        self.handle, self.running = handle, key == self.key
        handle.get_result_async().add_done_callback(lambda result: self.on_result(key, result))
        if key != self.key:
            handle.cancel_goal_async()

    def on_result(self, key, future):
        try:
            status = future.result().status
        except Exception as exc:
            self.finish(key, f"Nav2 result failed: {exc}")
            return
        error = f"Nav2 NavigateToPose ended with status {status}" if status != self.success_status else ""
        if not error and key == self.key:
            pose = self.node.robot()
            if pose is None:
                error = "Nav2 success could not be verified because the robot pose is unavailable"
            else:
                distance = math.dist(pose[:2], self.target)
                if distance > self.goal_tol:
                    error = f"Nav2 reported success while the robot was {distance:.2f} m from the goal"
        self.finish(key, error)

    def finish(self, key, error):
        if key != self.action_key:
            return
        self.action_key, self.handle, self.running = None, None, False
        if key == self.key:
            if error and self.on_failure is not None and self.on_failure(key, error):
                self.key = None                     # the grid planner owns this segment now
            else:
                self.publish({"result": "failed" if error else "reached", "error": error})
        self.dispatch()

    def on_velocity(self, msg):
        now = time.monotonic()
        if self.running and now - self.last_velocity >= 0.08:
            self.last_velocity = now
            self.publish({"linear": msg.linear.x, "angular": msg.angular.z})

    def on_plan(self, msg):
        if not self.running or msg.header.frame_id != self.world or not msg.poses:
            return
        end = msg.poses[-1].pose.position
        if math.dist((end.x, end.y), self.target) > 0.3:
            return
        seq, segment = self.key
        points = [[pose.pose.position.x, pose.pose.position.y] for pose in msg.poses]
        try:
            self.post("/goto_path", {"seq": seq, "segment": segment, "points": points, "mode": "nav2"},
                      timeout=0.2)
        except (OSError, ValueError) as exc:
            self.node.get_logger().warn(f"Habitat Nav2 plan display failed: {exc}", throttle_duration_sec=3.0)

    def publish(self, payload):
        seq, segment = self.key
        try:
            self.post("/nav2_motion", dict(payload, seq=seq, segment=segment), timeout=0.2)
        except (OSError, ValueError) as exc:
            self.node.get_logger().warn(f"Habitat Nav2 transport failed: {exc}", throttle_duration_sec=3.0)
