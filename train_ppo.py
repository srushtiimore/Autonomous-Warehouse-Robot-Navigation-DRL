from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from warehouse_env_large import WarehouseEnvLarge

env = make_vec_env(WarehouseEnvLarge, n_envs=4)

model = PPO(
    "MlpPolicy",
    env,

    learning_rate=0.0003,
    n_steps=512,
    batch_size=128,
    n_epochs=10,

    gamma=0.99,
    gae_lambda=0.95,

    clip_range=0.2,

    ent_coef=0.01,

    verbose=1,

    policy_kwargs=dict(
        net_arch=[256, 256]
    )
)

print("TRAINING PPO...")

model.learn(total_timesteps=300000)

model.save("warehouse_model_ppo_large")

print("✅ PPO TRAINING COMPLETE")