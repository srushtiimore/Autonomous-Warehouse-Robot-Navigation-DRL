import pygame
import time
import os
import json
from stable_baselines3 import DQN
from warehouse_env import WarehouseEnv

# ── Counter file: cycles through 10 positions across runs ──────────────────
COUNTER_FILE = "item_counter.json"

def get_next_index(total):
    idx = 0
    if os.path.exists(COUNTER_FILE):
        try:
            with open(COUNTER_FILE) as f:
                idx = json.load(f).get("index", 0)
        except:
            idx = 0
    with open(COUNTER_FILE, "w") as f:
        json.dump({"index": (idx + 1) % total}, f)
    return idx

env   = WarehouseEnv()
model = DQN.load("warehouse_model")

# Set item position for this run
current_index   = get_next_index(len(env.item_positions))
env.item_pos    = env.item_positions[current_index].copy()
print(f"\n🎯 Run #{current_index + 1}/10 — Item location: {env.item_pos}")

# ── Pygame setup ────────────────────────────────────────────────────────────
pygame.init()
font      = pygame.font.SysFont("Arial", 13, bold=True)
cell_size = 70
W         = env.size * cell_size
H         = env.size * cell_size + 55
screen    = pygame.display.set_mode((W, H))
pygame.display.set_caption("Autonomous Warehouse Robot — DQN")

COLORS = {
    "bg":       (245, 245, 245),
    "grid":     (210, 210, 210),
    "obstacle": (40,  40,  40),
    "item":     (255, 80,  160),
    "goal":     (30,  200, 80),
    "robot":    (30,  100, 220),   # blue = carrying
    "robot2":   (160, 80,  20),    # brown = searching
    "text_w":   (255, 255, 255),
    "text_b":   (20,  20,  20),
    "bar":      (50,  50,  80),
}

def draw_cell(color, row, col, label=None, label_color=None):
    rect = (col*cell_size+1, row*cell_size+1, cell_size-2, cell_size-2)
    pygame.draw.rect(screen, color, rect, border_radius=6)
    if label:
        lbl = font.render(label, True, label_color or COLORS["text_w"])
        screen.blit(lbl, (col*cell_size + (cell_size - lbl.get_width())//2,
                          row*cell_size + (cell_size - lbl.get_height())//2))

def draw(step, total_reward):
    screen.fill(COLORS["bg"])

    # Grid lines
    for r in range(env.size):
        for c in range(env.size):
            pygame.draw.rect(screen, COLORS["grid"],
                             (c*cell_size, r*cell_size, cell_size, cell_size), 1)

    # Obstacles
    for obs in env.obstacles:
        draw_cell(COLORS["obstacle"], obs[0], obs[1], "RACK")

    # Item (only if not picked)
    if not env.item_picked:
        draw_cell(COLORS["item"], env.item_pos[0], env.item_pos[1], "ITEM", (80, 0, 40))

    # Goal
    draw_cell(COLORS["goal"], env.goal_pos[0], env.goal_pos[1], "GOAL", (0, 50, 10))

    # Robot
    rc = COLORS["robot"] if env.item_picked else COLORS["robot2"]
    lbl = "🤖" if env.item_picked else "BOT"
    draw_cell(rc, env.robot_pos[0], env.robot_pos[1], lbl)

    # Status bar
    stage = "📦 CARRYING  →  Delivering to GOAL" if env.item_picked else "🔍 Navigating to ITEM"
    bar_rect = (0, env.size*cell_size, W, 55)
    pygame.draw.rect(screen, COLORS["bar"], bar_rect)
    line1 = font.render(f"Step: {step}   Total Reward: {total_reward:.0f}   Location {current_index+1}/10", True, (200,220,255))
    line2 = font.render(stage, True, (255, 220, 100))
    screen.blit(line1, (10, env.size*cell_size + 8))
    screen.blit(line2, (10, env.size*cell_size + 30))

    pygame.display.flip()

# ── Run episode ─────────────────────────────────────────────────────────────
obs, _ = env.reset()
total_reward = 0

for step in range(1, 301):
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            exit()

    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, truncated, _ = env.step(action)
    total_reward += reward

    draw(step, total_reward)
    time.sleep(1)

    if done:
        print(f"✅ TASK COMPLETED in {step} steps! Total reward: {total_reward:.0f}")
        draw(step, total_reward)
        time.sleep(3)
        break
    elif truncated:
        print(f"⏰ Timed out after {step} steps.")
        time.sleep(5)
        break

pygame.quit()
