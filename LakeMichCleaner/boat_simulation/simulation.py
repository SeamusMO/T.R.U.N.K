"""2D boat dynamics, sensors, trash collection, and policy observations."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from time import perf_counter_ns

import numpy as np
from numpy.typing import NDArray

from .policy import BoatPolicy


Vector = NDArray[np.float64]
STEP_SECONDS = 0.1
CAMERA_FOV = math.radians(65.0)
CAMERA_RANGE_M = 6.0
NET_OFFSET_M = 0.55
CAPTURE_RADIUS_M = 0.4
OBSTACLE_RADIUS_M = 0.38
OBSTACLE_WARNING_M = 2.4


def _unit(angle: float) -> Vector:
    return np.asarray([math.cos(angle), math.sin(angle)], dtype=np.float64)


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


@dataclass(frozen=True)
class Obstacle:
    position: Vector
    radius: float = OBSTACLE_RADIUS_M
    label: str = "BUOY"


class BoatSimulation:
    """Physics and sensor model, driven by the exact exported network."""

    def __init__(self, policy: BoatPolicy) -> None:
        self.policy = policy
        self.path_angle = math.radians(12.0)
        self.current_speed = 1.2
        self.current_relative_angle = 80.0
        self.reset()

    def reset(self) -> None:
        self.time = 0.0
        self.step_count = 0
        self.position = np.zeros(2, dtype=np.float64)
        self.home = np.zeros(2, dtype=np.float64)
        self.heading = self.path_angle
        self.forward_speed = 0.0
        self.lateral_speed = 0.0
        self.yaw_rate = 0.0
        self.wave_period = 4.5
        self.wave_strength = 0.55
        self.wave_phase_offset = 0.7
        self.previous_action = np.zeros(2, dtype=np.float32)
        self.last_action = np.zeros(2, dtype=np.float32)
        self.inference_ms = 0.0
        self.return_mode = False
        self.collected = 0
        self.total_targets = 3
        self.targets = [
            self.home + distance * _unit(self.path_angle) + offset * self.path_normal
            for distance, offset in ((4.8, 0.18), (10.2, -0.22), (15.8, 0.12))
        ]
        self.obstacle_bases = [
            (7.4, 1.05, 0.65, 0.0, "BUOY A"),
            (12.8, -1.0, 0.5, 2.2, "BUOY B"),
            (18.2, 0.85, 0.55, 4.0, "BUOY C"),
        ]
        self.cross_track_history: deque[tuple[float, float]] = deque(maxlen=300)
        self.policy_observation = np.zeros(10, dtype=np.float32)
        self.last_target_visible = False
        self.last_collision = False

    @property
    def path_direction(self) -> Vector:
        return _unit(self.path_angle)

    @property
    def path_normal(self) -> Vector:
        return np.asarray(
            [-math.sin(self.path_angle), math.cos(self.path_angle)],
            dtype=np.float64,
        )

    @property
    def current_angle(self) -> float:
        return self.path_angle + math.radians(self.current_relative_angle)

    @property
    def current_vector(self) -> Vector:
        return self.current_speed * _unit(self.current_angle)

    @property
    def cross_track_error(self) -> float:
        return float(np.dot(self.position - self.home, self.path_normal))

    @property
    def ground_velocity(self) -> Vector:
        forward = _unit(self.heading)
        left = np.asarray([-forward[1], forward[0]])
        return (
            self.forward_speed * forward
            + self.lateral_speed * left
            + self.current_vector
        )

    @property
    def ground_speed(self) -> float:
        return float(np.linalg.norm(self.ground_velocity))

    @property
    def obstacles(self) -> list[Obstacle]:
        result = []
        for distance, offset, amplitude, phase, label in self.obstacle_bases:
            wobble = self.time * 0.42 + phase
            position = (
                self.home
                + distance * self.path_direction
                + (offset + amplitude * math.sin(wobble)) * self.path_normal
            )
            result.append(Obstacle(position=position, label=label))
        return result

    def _visible_target(self) -> tuple[int | None, float, float]:
        best: tuple[int | None, float, float] = (None, 0.0, 0.0)
        best_distance = CAMERA_RANGE_M
        for index, target in enumerate(self.targets):
            vector = target - self.position
            distance = float(np.linalg.norm(vector))
            if distance <= 1e-6 or distance >= best_distance:
                continue
            bearing = math.atan2(vector[1], vector[0])
            relative = wrap_angle(bearing - self.heading)
            if abs(relative) <= CAMERA_FOV / 2.0:
                best = (index, relative, distance)
                best_distance = distance
        return best

    def _observation(self) -> tuple[NDArray[np.float32], int | None, float]:
        target_index, relative_bearing, distance = self._visible_target()
        visible = target_index is not None
        home_vector = self.home - self.position
        home_bearing = math.atan2(home_vector[1], home_vector[0])
        home_error = wrap_angle(home_bearing - self.heading) / math.pi
        wave_angle = (
            2.0 * math.pi * self.time / self.wave_period + self.wave_phase_offset
        )
        observation = np.asarray(
            [
                np.clip(relative_bearing / (CAMERA_FOV / 2.0), -1.0, 1.0)
                if visible
                else 0.0,
                np.clip(1.0 - distance / CAMERA_RANGE_M, 0.0, 1.0)
                if visible
                else 0.0,
                float(visible),
                np.clip(self.yaw_rate / 3.0, -1.0, 1.0),
                home_error if self.return_mode else 0.0,
                self.previous_action[0],
                self.previous_action[1],
                math.cos(wave_angle),
                self.wave_strength,
                float(self.return_mode),
            ],
            dtype=np.float32,
        )
        return observation, target_index, relative_bearing

    def step(self) -> None:
        """Run one 10 Hz policy/physics tick using the training observation."""
        observation, target_index, _ = self._observation()
        started = perf_counter_ns()
        action = self.policy.predict(observation)
        self.inference_ms = (perf_counter_ns() - started) / 1_000_000.0
        self.policy_observation = observation
        self.last_target_visible = target_index is not None
        self.last_action = action.copy()

        dt = STEP_SECONDS
        wave_angle = (
            2.0 * math.pi * self.time / self.wave_period + self.wave_phase_offset
        )
        wave_phase = math.sin(wave_angle)
        wave_surge = self.wave_strength * 0.16 * max(0.0, math.cos(wave_angle))

        # Forward-only thrust, linear drag, yaw inertia, and lateral sideslip.
        average_thrust = float(np.mean(action))
        thrust_asymmetry = float(action[0] - action[1])
        self.forward_speed = max(
            0.0,
            self.forward_speed
            + (1.8 * average_thrust - 1.05 * self.forward_speed + wave_surge) * dt,
        )
        self.yaw_rate += (
            1.35 * thrust_asymmetry
            - 1.55 * self.yaw_rate
            + self.wave_strength * wave_phase * 0.04
        ) * dt
        self.heading = wrap_angle(self.heading + self.yaw_rate * dt)
        wind_angle = self.current_angle - math.radians(35.0)
        wind_side_force = 0.08 * math.sin(wind_angle - self.heading)
        self.lateral_speed += (
            -1.65 * self.lateral_speed
            - 0.16 * self.yaw_rate * self.forward_speed
            + wind_side_force
        ) * dt
        self.position += self.ground_velocity * dt
        current_drift = self.current_vector * dt
        self.targets = [target + current_drift for target in self.targets]

        self.time += dt
        self.step_count += 1
        self._resolve_obstacle_contacts()
        self._collect_targets()
        self.previous_action = action.copy()
        self.cross_track_history.append((self.time, self.cross_track_error))

    def _resolve_obstacle_contacts(self) -> None:
        self.last_collision = False
        hull_radius = 0.36
        for obstacle in self.obstacles:
            offset = self.position - obstacle.position
            distance = float(np.linalg.norm(offset))
            minimum = hull_radius + obstacle.radius
            if distance < minimum:
                normal = offset / distance if distance > 1e-6 else self.path_normal
                self.position = obstacle.position + normal * minimum
                self.forward_speed *= 0.45
                self.lateral_speed *= 0.3
                self.last_collision = True

    def _collect_targets(self) -> None:
        if self.return_mode:
            return
        forward = _unit(self.heading)
        left = np.asarray([-forward[1], forward[0]])
        remaining: list[Vector] = []
        for target in self.targets:
            relative = target - self.position
            longitudinal = float(np.dot(relative, forward))
            lateral = float(np.dot(relative, left))
            in_net = (
                abs(longitudinal) <= CAPTURE_RADIUS_M
                and abs(abs(lateral) - NET_OFFSET_M) <= CAPTURE_RADIUS_M
            )
            if in_net:
                self.collected += 1
            else:
                remaining.append(target)
        self.targets = remaining
        if not self.targets:
            self.return_mode = True

    def target_bearing_vector(self) -> tuple[Vector, str]:
        if self.return_mode or not self.targets:
            return self.home - self.position, "HOME"
        target = min(self.targets, key=lambda point: float(np.linalg.norm(point - self.position)))
        return target - self.position, "TRASH"

    def nearest_obstacle(self) -> tuple[Obstacle | None, float, float]:
        forward = _unit(self.heading)
        nearest: tuple[Obstacle | None, float, float] = (None, math.inf, 0.0)
        for obstacle in self.obstacles:
            vector = obstacle.position - self.position
            distance = float(np.linalg.norm(vector)) - obstacle.radius
            if distance < nearest[1]:
                bearing = wrap_angle(math.atan2(vector[1], vector[0]) - self.heading)
                nearest = (obstacle, max(0.0, distance), bearing)
        return nearest

    @property
    def heading_error_degrees(self) -> float:
        target_vector, _ = self.target_bearing_vector()
        target_bearing = math.atan2(target_vector[1], target_vector[0])
        return math.degrees(wrap_angle(target_bearing - self.heading))
