import pygame
import time
from stable_baselines3 import PPO
from warehouse_env_large import WarehouseEnvLarge

env = WarehouseEnvLarge()

model = PPO.load("warehouse_model_ppo_large")

obs, _ = env.reset()

pygame.init()

cell_size = 70

W = env.size * cell_size
H = env.size * cell_size + 60

screen = pygame.display.set_mode((W, H))

pygame.display.set_caption("Warehouse PPO")

font = pygame.font.SysFont("Arial", 14, bold=True)

COLORS = {
    "bg": (240,240,240),
    "grid": (200,200,200),
    "obstacle": (40,40,40),
    "item": (255,80,150),
    "goal": (20,200,80),
    "robot": (30,120,255),
    "robot2": (180,120,20)
}

def draw():

    screen.fill(COLORS["bg"])

    for r in range(env.size):
        for c in range(env.size):

            pygame.draw.rect(
                screen,
                COLORS["grid"],
                (c*cell_size, r*cell_size, cell_size, cell_size),
                1
            )

    for obs in env.obstacles:

        pygame.draw.rect(
            screen,
            COLORS["obstacle"],
            (obs[1]*cell_size+2, obs[0]*cell_size+2,
             cell_size-4, cell_size-4),
            border_radius=5
        )

    if not env.item_picked:

        pygame.draw.rect(
            screen,
            COLORS["item"],
            (env.item_pos[1]*cell_size+5,
             env.item_pos[0]*cell_size+5,
             cell_size-10,
             cell_size-10),
            border_radius=8
        )

    pygame.draw.rect(
        screen,
        COLORS["goal"],
        (env.goal_pos[1]*cell_size+5,
         env.goal_pos[0]*cell_size+5,
         cell_size-10,
         cell_size-10),
        border_radius=8
    )

    robot_color = COLORS["robot"] if env.item_picked else COLORS["robot2"]

    pygame.draw.circle(
        screen,
        robot_color,
        (
            env.robot_pos[1]*cell_size + cell_size//2,
            env.robot_pos[0]*cell_size + cell_size//2
        ),
        20
    )

    status = "CARRYING ITEM" if env.item_picked else "SEARCHING ITEM"

    txt = font.render(status, True, (20,20,20))

    screen.blit(txt, (10, env.size*cell_size + 20))

    pygame.display.flip()

total_reward = 0

for step in range(300):

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            exit()

    action, _ = model.predict(obs, deterministic=True)

    obs, reward, done, truncated, _ = env.step(action)

    total_reward += reward

    draw()

    time.sleep(0.5)

    if done:
        print(f"✅ COMPLETED in {step} steps")
        time.sleep(3)
        break

    if truncated:
        print("⏰ TIMED OUT")
        time.sleep(3)
        break

pygame.quit()