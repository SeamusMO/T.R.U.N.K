import numpy as np

from boogie_env import BoogieTrashEnv


def test_observation_includes_wave_and_return_state():
    env = BoogieTrashEnv()

    observation, _ = env.reset(seed=7)

    assert observation.shape == (10,)
    assert -1.0 <= observation[7] <= 1.0
    assert 0.0 <= observation[8] <= 1.0
    assert observation[9] == 0.0

    next_observation, _, _, _, _ = env.step(np.zeros(2, dtype=np.float32))
    assert next_observation.shape == (10,)
    assert next_observation[9] == 0.0


def test_trash_line_and_initial_heading_follow_wave_flow():
    env = BoogieTrashEnv()
    env.reset(seed=19)
    flow = np.array(
        [np.cos(env.wave_flow_angle), np.sin(env.wave_flow_angle)]
    )
    distances = sorted(float(np.dot(target, flow)) for target in env.trash)
    heading_error = (
        env.theta - env.wave_flow_angle + np.pi
    ) % (2 * np.pi) - np.pi

    assert len(env.trash) == 3
    assert abs(heading_error) <= 0.35
    assert np.allclose(np.diff(distances), [1.1, 1.1], atol=0.3)


def test_side_net_collects_trash_at_the_lateral_capture_offset():
    env = BoogieTrashEnv()
    env.reset(seed=11)
    env.theta = 0.0
    env.pos[:] = 0.0
    env.v = 0.0
    env.omega = 0.0
    env.trash = [np.array([0.0, -env.net_offset])]

    _, reward, terminated, _, _ = env.step(np.zeros(2, dtype=np.float32))

    assert reward > 0.0
    assert terminated
    assert env.trash == []
