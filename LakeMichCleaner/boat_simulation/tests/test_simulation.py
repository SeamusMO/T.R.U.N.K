from pathlib import Path

import numpy as np

from boat_simulation.app import BoatSimApp, _consume_simulation_ticks
from boat_simulation.policy import BoatPolicy, default_weights_path
from boat_simulation.simulation import STEP_SECONDS, BoatSimulation


def test_simulation_timer_accumulates_substep_intervals():
    accumulated_ms = 0
    ticks = []

    for _ in range(4):
        count, accumulated_ms = _consume_simulation_ticks(33, accumulated_ms)
        ticks.append(count)

    assert ticks == [0, 0, 0, 1]
    assert accumulated_ms == 32


def test_firmware_header_loads_and_returns_two_safe_forward_outputs():
    policy_path = default_weights_path()
    policy = BoatPolicy.from_header(policy_path)
    action = policy.predict(np.zeros(10, dtype=np.float32))

    assert policy_path.name == "policy_weights.h"
    assert action.shape == (2,)
    assert np.isfinite(action).all()
    assert np.all((action >= 0.0) & (action <= 1.0))


def test_simulation_uses_policy_and_current_moves_the_hull_sideways():
    policy = BoatPolicy.from_header(default_weights_path())
    simulation = BoatSimulation(policy)
    initial_position = simulation.position.copy()

    simulation.step()

    assert simulation.policy_observation.shape == (10,)
    assert simulation.last_action.shape == (2,)
    assert simulation.inference_ms >= 0.0
    assert np.linalg.norm(simulation.position - initial_position) > 0.0


def test_floating_targets_drift_with_the_current():
    policy = BoatPolicy.from_header(default_weights_path())
    simulation = BoatSimulation(policy)
    initial_target = simulation.targets[0].copy()
    current_drift = simulation.current_vector * STEP_SECONDS

    simulation.step()

    np.testing.assert_allclose(simulation.targets[0], initial_target + current_drift)


def test_world_transform_keeps_hull_centered_and_moves_home():
    policy = BoatPolicy.from_header(default_weights_path())
    simulation = BoatSimulation(policy)
    app = BoatSimApp.__new__(BoatSimApp)
    app.sim = simulation
    scale, cx, cy = 30.0, 200.0, 150.0
    boat_before = app._world_transform(*simulation.position, scale, cx, cy)
    home_before = app._world_transform(*simulation.home, scale, cx, cy)

    simulation.position[0] += 1.0

    np.testing.assert_allclose(
        app._world_transform(*simulation.position, scale, cx, cy),
        boat_before,
    )
    np.testing.assert_allclose(
        app._world_transform(*simulation.home, scale, cx, cy),
        (home_before[0] - scale, home_before[1]),
    )


def test_differential_thrust_changes_yaw_gradually():
    policy = BoatPolicy.from_header(default_weights_path())
    simulation = BoatSimulation(policy)
    simulation.previous_action[:] = (1.0, 0.0)
    initial_heading = simulation.heading

    simulation.step()

    assert simulation.heading != initial_heading
    assert abs(simulation.yaw_rate) < 1.0
