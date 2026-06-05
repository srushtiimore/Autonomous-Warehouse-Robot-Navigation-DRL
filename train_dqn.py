from stable_baselines3 import DQN
from warehouse_env import WarehouseEnv
import numpy as np

env = WarehouseEnv()

model = DQN(
    "MlpPolicy",
    env,
    learning_rate=0.001,
    buffer_size=100000,
    learning_starts=2000,
    batch_size=128,
    gamma=0.99,
    train_freq=4,
    target_update_interval=1000,
    exploration_fraction=0.5,   # explore for first 50% of training
    exploration_final_eps=0.02,
    policy_kwargs=dict(net_arch=[256, 256]),  # bigger network
    verbose=1
)

print("Training on ALL 10 item positions simultaneously (random each episode)...")

# ✅ Simple approach: random position each episode during training
# This is better than segmented training
original_reset = env.reset

def reset_with_random_item(seed=None, options=None):
    # Pick random item position before each episode
    idx = np.random.randint(0, len(env.item_positions))
    env.item_pos = env.item_positions[idx].copy()
    return original_reset(seed=seed, options=options)

env.reset = reset_with_random_item

model.learn(total_timesteps=500000)
model.save("warehouse_model")
print("\n✅ TRAINING DONE!")
