import torch as T
import torch.nn.functional as F
import torch.nn as nn
import torch
import numpy as np  

class PPO(nn.Module):
    def __init__(self,state_dim, action_dim, gamma, epsilon, learning_rate, device):
        super(PPO, self).__init__()
        self.device = device
        self.gamma = gamma
        self.epsilon = epsilon
        self.action_dim = action_dim
        
        # 網路結構
        self.fc1 = nn.Linear(state_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.policy_fc = nn.Linear(128, action_dim)  # 策略網路
        self.value_fc = nn.Linear(128, 1)  # 價值網路
        
        self.optimizer = T.optim.Adam(self.parameters(), lr=learning_rate)

    def forward(self, x):
        x = x.view(x.size(0), -1)  # 展平为 [batch_size, input_dim]
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        
        action_probs = F.softmax(self.policy_fc(x), dim=-1)  # 策略输出
        state_value = self.value_fc(x)  # 状态值输出
        
        return action_probs, state_value
    
    def take_action(self, state):
        state_x = T.tensor(state, dtype=T.float32, device=self.device).view(1, -1)  # 确保输入展平
        with T.no_grad():
            action_probs, _ = self(state_x)
            action_dist = T.distributions.Categorical(action_probs)
            action = action_dist.sample()  
        return action.item()  



    def get_loss(self, states, actions, rewards, next_states, dones, old_log_probs):
        action_probs, state_values = self(states)
        state_values = state_values.squeeze(-1)  

        next_states = next_states.view(next_states.size(0), -1)

        dist = T.distributions.Categorical(action_probs)
        log_probs = dist.log_prob(actions)
    
        advantage = rewards + self.gamma * state_values - state_values.detach()
        ratio = T.exp(log_probs - old_log_probs)

        surrogate_loss = T.min(ratio * advantage, T.clamp(ratio, 1 - self.epsilon, 1 + self.epsilon) * advantage)
        value_loss = F.mse_loss(state_values, rewards + self.gamma * state_values * (1 - dones.float()))

        return -surrogate_loss.mean() + value_loss.mean()
    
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

    def _state_2_tensor(self, state_dict):  
        states = T.tensor(state_dict['states'], dtype=T.float32, device=self.device)
        actions = T.tensor(state_dict['actions'], dtype=T.long, device=self.device)
        rewards = T.tensor(state_dict['rewards'], dtype=T.float32, device=self.device)
        next_states = T.tensor(state_dict['next_states'], dtype=T.float32, device=self.device)
        dones = T.tensor(state_dict['dones'], dtype=T.float32, device=self.device)

        return states, actions, rewards, next_states, dones
