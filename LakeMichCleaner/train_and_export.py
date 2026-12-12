import sys

import torch.nn as nn
from pathlib import Path
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from boogie_env import BoogieTrashEnv

project_dir = Path(__file__).resolve().parent

if "--export-only" in sys.argv:
    model = PPO.load(project_dir / "boogie_ppo_policy.zip")
else:
    # Train across 8 parallel environments.
    vec_env = make_vec_env(BoogieTrashEnv, n_envs=8)

    policy_kwargs = dict(
        activation_fn=nn.Tanh,
        net_arch=dict(pi=[32, 32], vf=[32, 32]),
    )

    model = PPO(
        "MlpPolicy",
        vec_env,
        policy_kwargs=policy_kwargs,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=256,
        gamma=0.99,
        verbose=1,
    )

    model.learn(total_timesteps=400_000)
    model.save(project_dir / "boogie_ppo_policy")


# 2. Export the Actor MLP directly to a C header for the ESP32-S3
def export_to_c_header(ppo_model, filename):
    actor = ppo_model.policy.mlp_extractor.policy_net
    action_net = ppo_model.policy.action_net

    layers = [actor[0], actor[2], action_net]

    with open(filename, "w") as f:
        f.write("#pragma once\n#include <math.h>\n\n")
        for idx, layer in enumerate(layers):
            w = layer.weight.detach().cpu().numpy()
            b = layer.bias.detach().cpu().numpy()
            rows, cols = w.shape
            f.write(f"const float W{idx}[{rows}][{cols}] = {{\n")
            for r in w:
                f.write("  {" + ", ".join(f"{val:.6f}f" for val in r) + "},\n")
            f.write("};\n")
            f.write(
                f"const float BOAT_BIAS{idx}[{rows}] = {{"
                + ", ".join(f"{val:.6f}f" for val in b)
                + "};\n\n"
            )

        # Write standalone C++ inference function (zero external ML libraries needed)
        f.write("""
void run_rl_policy(const float obs[10], float out_throttle[2]) {
    float h0[32], h1[32];
    for (int i = 0; i < 32; i++) {
        float sum = BOAT_BIAS0[i];
        for (int j = 0; j < 10; j++) sum += W0[i][j] * obs[j];
        h0[i] = tanhf(sum);
    }
    for (int i = 0; i < 32; i++) {
        float sum = BOAT_BIAS1[i];
        for (int j = 0; j < 32; j++) sum += W1[i][j] * h0[j];
        h1[i] = tanhf(sum);
    }
    for (int i = 0; i < 2; i++) {
        float sum = BOAT_BIAS2[i];
        for (int j = 0; j < 32; j++) sum += W2[i][j] * h1[j];
        // PPO deterministic actions are Gaussian means clipped to [0, 1].
        out_throttle[i] = fminf(1.0f, fmaxf(0.0f, sum));
    }
}
""")
    print(f"Exported ESP32-S3 policy to {filename}")


firmware_dir = (
    project_dir.parent
    / "NRIR_Arduino"
    / "eeg_ble_NRIR_dart_Conn"
)
export_to_c_header(model, project_dir / "policy_weights.h")
export_to_c_header(model, firmware_dir / "policy_weights.h")