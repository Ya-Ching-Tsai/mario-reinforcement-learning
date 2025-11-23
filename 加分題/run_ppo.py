import os
import numpy as np
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import gym
from reward import *
import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from utils import preprocess_frame  # Make sure preprocess_frame is defined

# Hyperparameters
MAX_STAGNATION_STEPS = 500
TOTAL_TIMESTEPS = 5000
BEST_REWARD = -float('inf')  # Initialize the best reward to a very low value
state_dim = (1, 84, 84)  
state_dim_flattened = state_dim[0] * state_dim[1] * state_dim[2]  
action_dim = len(SIMPLE_MOVEMENT)  
learning_rate = 0.0003
gamma = 0.99
epsilon = 0.2
device = torch.device("mps")  # Change to "cuda" if using GPU

# ----------------- PPO 模型 ----------------- #
class PolicyNet(nn.Module):
    def __init__(self, input_dim, action_dim):
        super(PolicyNet, self).__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.policy_fc = nn.Linear(128, action_dim)

    def forward(self, x):
        x = x.view(x.size(0), -1)  # 展平成一维
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return F.softmax(self.policy_fc(x), dim=-1)


class ValueNet(nn.Module):
    def __init__(self, input_dim):
        super(ValueNet, self).__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.value_fc = nn.Linear(128, 1)

    def forward(self, x):
        x = x.view(x.size(0), -1)  # 展平成一维
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.value_fc(x)


class PPO(nn.Module):
    def __init__(self, state_dim, action_dim, gamma, epsilon, learning_rate, device):
        super(PPO, self).__init__()
        self.device = device
        self.gamma = gamma
        self.epsilon = epsilon
        self.policy_net = PolicyNet(state_dim, action_dim).to(device)
        self.value_net = ValueNet(state_dim).to(device)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)

    def take_action(self, state):
        state_x = torch.tensor(state, dtype=torch.float32, device=self.device).view(1, -1)
        with torch.no_grad():
            action_probs = self.policy_net(state_x)
            action_dist = torch.distributions.Categorical(action_probs)
            action = action_dist.sample()
            log_prob = action_dist.log_prob(action)
        return action.item(), log_prob.item()

    def ppo_train(self, state_dict):
        states = torch.tensor(state_dict['states'], dtype=torch.float32, device=self.device).view(len(state_dict['states']), -1)
        actions = torch.tensor(state_dict['actions'], dtype=torch.long, device=self.device)
        rewards = torch.tensor(state_dict['rewards'], dtype=torch.float32, device=self.device)
        next_states = torch.tensor(state_dict['next_states'], dtype=torch.float32, device=self.device).view(len(state_dict['next_states']), -1)
        dones = torch.tensor(state_dict['dones'], dtype=torch.float32, device=self.device)

        old_action_probs = self.policy_net(states)
        old_dist = torch.distributions.Categorical(old_action_probs)
        old_log_probs = old_dist.log_prob(actions)

        action_probs = self.policy_net(states)
        state_values = self.value_net(states).squeeze(-1)
        log_probs = torch.distributions.Categorical(action_probs).log_prob(actions)

        advantage = rewards + self.gamma * (1 - dones) * state_values - state_values.detach()
        ratio = torch.exp(log_probs - old_log_probs)

        surrogate_loss = torch.min(ratio * advantage, torch.clamp(ratio, 1 - self.epsilon, 1 + self.epsilon) * advantage)
        value_loss = F.mse_loss(state_values, rewards + self.gamma * state_values * (1 - dones))

        loss = -surrogate_loss.mean() + value_loss.mean()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

# ----------------- MaxAndSkipEnv Wrapper ----------------- #
class MaxAndSkipEnv(gym.Wrapper):
    def __init__(self, env, skip=4):
        super(MaxAndSkipEnv, self).__init__(env)
        self._obs_buffer = np.zeros((2,) + env.observation_space.shape, dtype=np.uint8)
        self._skip = skip

    def step(self, action):
        total_reward = 0.0
        done = None
        for i in range(self._skip):
            obs, reward, done, info = self.env.step(action)
            if i == self._skip - 2:
                self._obs_buffer[0] = obs
            if i == self._skip - 1:
                self._obs_buffer[1] = obs
            total_reward += reward
            if done:
                break
        max_frame = self._obs_buffer.max(axis=0)
        return max_frame, total_reward, done, info

    def reset(self):
        return self.env.reset()


# 創環境
env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0')
env = JoypadSpace(env, SIMPLE_MOVEMENT)
env = MaxAndSkipEnv(env, skip=4)

# 初始化 PPO 模型
ppo = PPO(state_dim_flattened, action_dim, gamma, epsilon, learning_rate, device)

# ----------------- training ----------------- #
for episode in tqdm(range(1, TOTAL_TIMESTEPS + 1), desc="Training Progress"):
    state = env.reset()
    state = preprocess_frame(state)
    state = np.expand_dims(state, axis=0)

    done = False
    cumulative_reward = 0
    cumulative_custom_reward = 0
    states, actions, rewards, next_states, dones = [], [], [], [], []

    while not done:
        env.render()  
        action, log_prob = ppo.take_action(state)
        next_state, reward, done, info = env.step(action)
        next_state = preprocess_frame(next_state)
        next_state = np.expand_dims(next_state, axis=0)
        cumulative_reward += reward
        states.append(state)
        actions.append(action)
        rewards.append(reward)
        next_states.append(next_state)
        dones.append(done)
        state = next_state

    state_dict = {
        'states': np.array(states),
        'actions': np.array(actions),
        'rewards': np.array(rewards),
        'next_states': np.array(next_states),
        'dones': np.array(dones)
    }

    ppo.ppo_train(state_dict)  

    # 保存模型
    if cumulative_reward > BEST_REWARD:
        BEST_REWARD = cumulative_reward
        os.makedirs("ckpt_test", exist_ok=True)
        model_path = os.path.join("ckpt_test", f"step_{episode}_reward_{int(cumulative_reward)}.pth")
        torch.save(ppo.state_dict(), model_path) 
        print(f"Model saved at {model_path}")

env.close()

