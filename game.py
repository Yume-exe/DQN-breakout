import pygame
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import os
import time

TRAINING_MODE = False   #!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
LOAD_MODEL_PATH = "tron_dqn.pth"

#Game
WIDTH, HEIGHT = 800, 600
FPS = 60 if not TRAINING_MODE else 0 # Uncapped speed for training
BG_COLOR = (8, 0, 0)
PADDLE_COLOR = (255, 20, 20)
BALL_COLOR = (255, 255, 255)
BRICK_COLORS = [(255, 255, 255), (255, 180, 180), (255, 80, 80), (200, 0, 0), (100, 0, 0)]

PADDLE_W, PADDLE_H = 120, 15
BALL_RADIUS = 8
BRICK_ROWS, BRICK_COLS = 5, 10
BRICK_PADDING = 8
BRICK_W = (WIDTH - (BRICK_COLS + 1) * BRICK_PADDING) // BRICK_COLS
BRICK_H = 25

# hyperparameters
BATCH_SIZE = 64
GAMMA = 0.99
EPS_START = 1.0
EPS_END = 0.01
EPS_DECAY = 0.997
LR = 0.001
MEMORY_SIZE = 50000
TARGET_UPDATE = 10

# game env
class TronGameEnv:
    def __init__(self):
        self.screen = None
        if not TRAINING_MODE:
            pygame.init()
            pygame.font.init()
            self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
            pygame.display.set_caption("Breakout")
            self.font = pygame.font.SysFont('consolas', 28, bold=True)
            self.clock = pygame.time.Clock()

        self.reset()

    def reset(self):
        self.paddle_x = WIDTH // 2 - PADDLE_W // 2
        self.ball_x = WIDTH // 2
        self.ball_y = HEIGHT - 80
        self.ball_dx = 6 * random.choice([-1, 1])
        self.ball_dy = -6
        self.score = 0
        
        # Create Bricks
        self.bricks = []
        for r in range(BRICK_ROWS):
            for c in range(BRICK_COLS):
                bx = BRICK_PADDING + c * (BRICK_W + BRICK_PADDING)
                by = BRICK_PADDING + 80 + r * (BRICK_H + BRICK_PADDING)
                self.bricks.append(pygame.Rect(bx, by, BRICK_W, BRICK_H))
        
        self.active_bricks = [True] * len(self.bricks)
        return self.get_state()

    def get_state(self):
        state = [
            self.paddle_x / WIDTH,
            self.ball_x / WIDTH,
            self.ball_y / HEIGHT,
            self.ball_dx / 10.0,
            self.ball_dy / 10.0
        ]
        # input size 5 + 50 = 55
        state.extend([1.0 if b else 0.0 for b in self.active_bricks])
        return np.array(state, dtype=np.float32)

    def step(self, action):
        reward = 0
        done = False

        # Move Paddle
        if action == 0: self.paddle_x -= 10
        elif action == 2: self.paddle_x += 10
        self.paddle_x = max(0, min(WIDTH - PADDLE_W, self.paddle_x))

        # reward guidance
        paddle_center = self.paddle_x + PADDLE_W / 2
        dist_to_ball = abs(paddle_center - self.ball_x)
        reward += (1.0 - (dist_to_ball / WIDTH)) * 0.1

        # move ball
        self.ball_x += self.ball_dx
        self.ball_y += self.ball_dy

        # collisons
        if self.ball_x <= 0 or self.ball_x >= WIDTH: self.ball_dx *= -1
        if self.ball_y <= 60: self.ball_dy *= -1

        ball_rect = pygame.Rect(self.ball_x - BALL_RADIUS, self.ball_y - BALL_RADIUS, BALL_RADIUS*2, BALL_RADIUS*2)
        paddle_rect = pygame.Rect(self.paddle_x, HEIGHT - 50, PADDLE_W, PADDLE_H)

        # Paddle Hit
        if ball_rect.colliderect(paddle_rect):
            self.ball_dy = -abs(self.ball_dy)
            hit_pos = (self.ball_x) - (self.paddle_x + PADDLE_W / 2)
            self.ball_dx += hit_pos * 0.05
            reward += 5.0 # Explicit reward for hitting paddle

        # Brick Hit
        hit_index = ball_rect.collidelist([b for i, b in enumerate(self.bricks) if self.active_bricks[i]])
        if hit_index != -1:
            active_indices = [i for i, x in enumerate(self.active_bricks) if x]
            real_index = active_indices[hit_index]
            
            self.active_bricks[real_index] = False
            self.ball_dy *= -1
            self.score += 10
            reward += 10.0 # reward

        # Death 
        if self.ball_y > HEIGHT:
            done = True
            reward -= 20.0 # Punishment

        # Win
        if not any(self.active_bricks):
            done = True
            reward += 100.0

        return self.get_state(), reward, done

    def render(self):
        if TRAINING_MODE or self.screen is None: return

        self.screen.fill(BG_COLOR)
        
        # Grid
        for x in range(0, WIDTH, 40): pygame.draw.line(self.screen, (30, 0, 0), (x, 0), (x, HEIGHT))
        
        # Bricks
        for i, b in enumerate(self.bricks):
            if self.active_bricks[i]:
                color = BRICK_COLORS[(i // BRICK_COLS) % 5]
                pygame.draw.rect(self.screen, color, b)

        # Paddle
        pygame.draw.rect(self.screen, PADDLE_COLOR, (self.paddle_x, HEIGHT - 50, PADDLE_W, PADDLE_H))
        
        # Ball
        pygame.draw.circle(self.screen, BALL_COLOR, (int(self.ball_x), int(self.ball_y)), BALL_RADIUS)

        # UI
        score_txt = self.font.render(f"SCORE: {self.score}", True, (255, 255, 255))
        self.screen.blit(score_txt, (20, 20))
        
        pygame.display.flip()
        self.clock.tick(FPS)

# nn
class DQN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(DQN, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim)
        )

    def forward(self, x):
        return self.fc(x)

# agent
class Agent:
    def __init__(self, state_dim, action_dim):
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        self.policy_net = DQN(state_dim, action_dim)
        self.target_net = DQN(state_dim, action_dim)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=LR)
        self.memory = deque(maxlen=MEMORY_SIZE)
        self.epsilon = EPS_START

    def act(self, state):
        # Epsilon-Greedy
        if TRAINING_MODE and random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        
        state_t = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            q_values = self.policy_net(state_t)
        return torch.argmax(q_values).item()

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def replay(self):
        if len(self.memory) < BATCH_SIZE: return

        batch = random.sample(self.memory, BATCH_SIZE)
        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.FloatTensor(np.array(states))
        actions = torch.LongTensor(actions).unsqueeze(1)
        rewards = torch.FloatTensor(rewards).unsqueeze(1)
        next_states = torch.FloatTensor(np.array(next_states))
        dones = torch.FloatTensor(dones).unsqueeze(1)

        # Current Q
        curr_Q = self.policy_net(states).gather(1, actions)
        
        # Target Q
        next_Q = self.target_net(next_states).max(1)[0].unsqueeze(1)
        target_Q = rewards + (GAMMA * next_Q * (1 - dones))

        loss = nn.MSELoss()(curr_Q, target_Q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Decay Epsilon
        if self.epsilon > EPS_END:
            self.epsilon *= EPS_DECAY

    def update_target(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def save(self, path):
        torch.save(self.policy_net.state_dict(), path)

    def load(self, path):
        if os.path.exists(path):
            self.policy_net.load_state_dict(torch.load(path))
            self.policy_net.eval()
            print(">> Model Loaded!")
        else:
            print(">> No model found")

# loop

if __name__ == "__main__":
    import matplotlib.pyplot as plt

    env = TronGameEnv()
    
    input_dim = 5 + (BRICK_ROWS * BRICK_COLS) 
    agent = Agent(state_dim=input_dim, action_dim=3)

    if not TRAINING_MODE:
        agent.load(LOAD_MODEL_PATH)
        agent.epsilon = 0.0

    episodes = 2000 if TRAINING_MODE else 10

    all_rewards = []
    all_scores = []
    avg_rewards = []

    print(f"--- STARTING {'TRAINING' if TRAINING_MODE else 'PLAYING'} ---")

    for e in range(episodes):
        state = env.reset()
        total_reward = 0
        done = False
        
        while not done:
            if not TRAINING_MODE:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        done = True
                        episodes = 0 

            action = agent.act(state)
            next_state, reward, done = env.step(action)

            if TRAINING_MODE:
                agent.remember(state, action, reward, next_state, done)
                agent.replay()

            state = next_state
            total_reward += reward
            
            if not TRAINING_MODE:
                env.render()

        all_rewards.append(total_reward)
        all_scores.append(env.score)
        
        avg_reward = sum(all_rewards[-50:]) / min(len(all_rewards), 50)
        avg_rewards.append(avg_reward)

        if TRAINING_MODE:
            if e % TARGET_UPDATE == 0:
                agent.update_target()
            
            if e % 10 == 0:
                print(f"Ep {e} | Score: {env.score} | Avg Reward: {avg_reward:.1f} | Epsilon: {agent.epsilon:.2f}")
            
            if e % 50 == 0:
                agent.save(LOAD_MODEL_PATH)

    print("Execution Finished.")
    
    if TRAINING_MODE:
        print("Graph..")
        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        plt.plot(all_rewards, alpha=0.3, color='red', label='Raw Reward')
        plt.plot(avg_rewards, color='darkred', linewidth=2, label='Avg Reward (50 eps)')
        plt.title('Agent Learning Curve (Reward)')
        plt.xlabel('Episode')
        plt.ylabel('Total Reward')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.subplot(1, 2, 2)
        plt.plot(all_scores, color='blue', alpha=0.6)
        plt.title('Game Score Performance')
        plt.xlabel('Episode')
        plt.ylabel('Score (Points)')
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('training_results.png')
        print("Graph saved as 'training_results.png'")
        plt.show()

    pygame.quit()

    print("Execution Finished.")
    pygame.quit()