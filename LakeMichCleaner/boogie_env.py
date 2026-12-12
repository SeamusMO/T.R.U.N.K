import gymnasium as gym
from gymnasium import spaces
import numpy as np


class BoogieTrashEnv(gym.Env):
    """
    2D differential-thrust USV environment for autonomous trash collection.
    Matches XIAO ESP32S3 Sense (CV bounding box) + BNO085 (yaw rate & heading)
    + Dual forward-only brushless thrusters.
    """

    def __init__(self):
        super().__init__()
        # Actions: [left_throttle, right_throttle] in [0.0, 1.0] (forward-only ESCs)
        self.action_space = spaces.Box(low=0.0, high=1.0, shape=(2,), dtype=np.float32)

        # Observations (10 floats):
        # [target_x, target_proximity, target_visible, yaw_rate, home_heading_err,
        #  prev_uL, prev_uR, wave_phase, wave_strength, return_mode]
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(10,), dtype=np.float32
        )

        self.dt = 0.1  # 10 Hz control loop (matches ESP32-S3 CV + RL inference rate)
        self.max_steps = 400  # 40 seconds per episode
        self.fov_rad = np.deg2rad(65.0)  # Stock OV2640 horizontal FOV
        self.max_sight_dist = 6.0  # Max distance camera spots trash (meters)
        self.net_offset = 0.55  # Side-net offset from the boat centre (meters)
        self.capture_radius = 0.4  # Side-net capture tolerance (meters)

    def reset(self, seed=None, options=None):
        del options
        super().reset(seed=seed)

        # --- Domain Randomization (sim-to-real robustness) ---
        self.linear_drag = self.np_random.uniform(1.8, 3.2)   # High drag from submerged net
        self.angular_drag = self.np_random.uniform(2.5, 4.5)  # Rotational damping
        self.thrust_gain = self.np_random.uniform(1.5, 2.5)
        self.turn_gain = self.np_random.uniform(1.2, 2.0)
        # Account for 3D-printed prop asymmetry (one motor slightly stronger)
        self.left_motor_bias = self.np_random.uniform(0.85, 1.15)
        self.right_motor_bias = self.np_random.uniform(0.85, 1.15)
        self.wave_period = self.np_random.uniform(3.0, 6.0)
        self.wave_phase_offset = self.np_random.uniform(-np.pi, np.pi)
        self.wave_strength = self.np_random.uniform(0.2, 0.8)
        self.wave_flow_angle = self.np_random.uniform(-np.pi, np.pi)
        self.theta = self.wave_flow_angle + self.np_random.uniform(-0.35, 0.35)

        # Boat state: x, y (meters), theta (heading rad), v (forward speed), omega (yaw rate)
        self.pos = np.array([0.0, 0.0], dtype=np.float32)
        self.home_pos = np.array([0.0, 0.0], dtype=np.float32)
        self.v = 0.0
        self.omega = 0.0
        self.prev_action = np.zeros(2, dtype=np.float32)
        self.steps = 0

        # Spawn a line of floating trash along the episode's wave/current axis.
        self.trash = []
        flow = np.array(
            [np.cos(self.wave_flow_angle), np.sin(self.wave_flow_angle)]
        )
        cross_flow = np.array([-flow[1], flow[0]])
        cross_track = self.np_random.uniform(-0.35, 0.35)
        line_start = self.np_random.uniform(2.0, 2.8)
        for index in range(3):
            distance = line_start + index * 1.1
            distance += self.np_random.uniform(-0.15, 0.15)
            self.trash.append(
                distance * flow + cross_track * cross_flow
            )

        # Return-to-home mode flag (0 = collect trash, 1 = return to user)
        self.return_mode = False
        self.prev_dist = self._nearest_target_dist()

        return self._get_obs(), {}

    def _nearest_target_dist(self):
        if self.return_mode or len(self.trash) == 0:
            return float(np.linalg.norm(self.home_pos - self.pos))
        dists = [np.linalg.norm(t - self.pos) for t in self.trash]
        return float(min(dists))

    def _get_obs(self):
        target_x, target_y, visible = 0.0, 0.0, 0.0

        # Find closest trash inside camera FOV
        if not self.return_mode and len(self.trash) > 0:
            best_dist = self.max_sight_dist
            for t in self.trash:
                vec = t - self.pos
                dist = np.linalg.norm(vec)
                angle_to_t = np.arctan2(vec[1], vec[0])
                rel_angle = (angle_to_t - self.theta + np.pi) % (2 * np.pi) - np.pi

                if abs(rel_angle) <= (self.fov_rad / 2.0) and dist < best_dist:
                    best_dist = dist
                    visible = 1.0
                    # x is steering error; y is relative proximity, not meters.
                    target_x = np.clip(
                        rel_angle / (self.fov_rad / 2.0) + self.np_random.normal(0, 0.03),
                        -1.0,
                        1.0,
                    )
                    target_y = np.clip(
                        1.0 - (dist / self.max_sight_dist) + self.np_random.normal(0, 0.03),
                        0.0,
                        1.0,
                    )

        # Heading error back to launch point (from BNO085 magnetometer)
        home_vec = self.home_pos - self.pos
        home_angle = np.arctan2(home_vec[1], home_vec[0])
        home_err = ((home_angle - self.theta + np.pi) % (2 * np.pi) - np.pi) / np.pi

        # Add slight IMU gyro noise
        yaw_rate_norm = np.clip((self.omega + self.np_random.normal(0, 0.05)) / 3.0, -1.0, 1.0)
        wave_angle = (
            2.0 * np.pi * self.steps * self.dt / self.wave_period
            + self.wave_phase_offset
        )
        wave_phase = np.cos(wave_angle)
        wave_strength = np.clip(
            self.wave_strength + self.np_random.normal(0, 0.02), 0.0, 1.0
        )

        return np.array(
            [
                target_x,
                target_y,
                visible,
                yaw_rate_norm,
                home_err if self.return_mode else 0.0,
                self.prev_action[0],
                self.prev_action[1],
                wave_phase,
                wave_strength,
                float(self.return_mode),
            ],
            dtype=np.float32,
        )

    def step(self, action):
        self.steps += 1
        u_L = float(np.clip(action[0], 0.0, 1.0)) * self.left_motor_bias
        u_R = float(np.clip(action[1], 0.0, 1.0)) * self.right_motor_bias

        wave_angle = (
            2.0 * np.pi * self.steps * self.dt / self.wave_period
            + self.wave_phase_offset
        )
        wave_phase = np.sin(wave_angle)
        wave_ahead = max(0.0, np.cos(wave_angle))
        wave_surge = self.wave_strength * 0.12 * wave_ahead
        wave_v = self.np_random.normal(0, 0.02) + wave_surge
        wave_omega = (
            self.np_random.normal(0, 0.03)
            + self.wave_strength * wave_phase * 0.04
        )

        # Differential thrust equations of motion
        accel = self.thrust_gain * (u_L + u_R) - self.linear_drag * self.v + wave_v
        alpha = self.turn_gain * (u_L - u_R) - self.angular_drag * self.omega + wave_omega

        self.v = max(0.0, self.v + accel * self.dt)  # Forward-only motors
        self.omega += alpha * self.dt
        self.theta = (self.theta + self.omega * self.dt + np.pi) % (2 * np.pi) - np.pi

        self.pos[0] += self.v * np.cos(self.theta) * self.dt
        self.pos[1] += self.v * np.sin(self.theta) * self.dt
        flow_drift = self.wave_strength * 0.2 * wave_phase * self.dt
        self.pos[0] += flow_drift * np.cos(self.wave_flow_angle)
        self.pos[1] += flow_drift * np.sin(self.wave_flow_angle)

        reward = 0.0
        terminated = False

        # Check trash collection
        if not self.return_mode:
            remaining = []
            for t in self.trash:
                relative = t - self.pos
                forward = np.array([np.cos(self.theta), np.sin(self.theta)])
                right = np.array([np.sin(self.theta), -np.cos(self.theta)])
                longitudinal = float(np.dot(relative, forward))
                lateral = float(np.dot(relative, right))
                in_side_net = (
                    abs(longitudinal) <= self.capture_radius
                    and abs(abs(lateral) - self.net_offset) <= self.capture_radius
                )
                if in_side_net:
                    reward += 10.0  # Scooped trash into net!
                else:
                    remaining.append(t)
            self.trash = remaining
            if len(self.trash) == 0:
                self.return_mode = True  # Switch to Return-to-Home once clean

        # Progress & alignment shaping
        curr_dist = self._nearest_target_dist()
        reward += 1.5 * (self.prev_dist - curr_dist)
        self.prev_dist = curr_dist

        obs = self._get_obs()
        if obs[2] > 0.5:  # Trash is visible in camera
            reward -= 0.05 * abs(obs[0])  # Keep trash centered in narrow FOV
        elif not self.return_mode:
            # Gentle search turn penalty so it scans smoothly instead of stalling
            reward -= 0.02

        # Smooth throttle penalty (saves battery & prevents brownouts)
        wave_ahead = max(0.0, np.cos(wave_angle))
        reward -= 0.03 * np.sum((action - self.prev_action) ** 2)
        reward -= (
            0.01
            * float(np.sum(np.square(action)))
            * (1.0 + self.wave_strength * wave_ahead)
        )
        self.prev_action = np.array(action, dtype=np.float32)

        # Check if returned home after collecting all trash
        if self.return_mode and curr_dist <= 0.6:
            reward += 15.0
            terminated = True

        truncated = self.steps >= self.max_steps
        return obs, float(reward), terminated, truncated, {}