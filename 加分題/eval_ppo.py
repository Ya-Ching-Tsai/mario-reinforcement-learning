import os
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from utils import preprocess_frame
from ppo import PPO

# ========== 配置参数 ===========
MODEL_PATH = os.path.join("ckpt_test", "step_782_reward_2419.pth")  
env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0')  
env = JoypadSpace(env, SIMPLE_MOVEMENT) 

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OBS_SHAPE = (1, 84, 84)  
N_ACTIONS = len(SIMPLE_MOVEMENT)  
VISUALIZE = True  
TOTAL_EPISODES = 10  

# ========== 初始化 PPO ===========
ppo = PPO(state_dim=OBS_SHAPE[0] * OBS_SHAPE[1] * OBS_SHAPE[2], action_dim=N_ACTIONS, gamma=0.99, epsilon=0.2, learning_rate=0.0003, device=device)

# ========== 匯入模型權重 ===========
if os.path.exists(MODEL_PATH):
    try:
        model_weights = torch.load(MODEL_PATH, map_location=device)
        corrected_weights = {k.replace("policy_net.", "").replace("value_net.", ""): v for k, v in model_weights.items()}
        ppo.load_state_dict(corrected_weights)  
        ppo.eval()  
        print(f"Model loaded successfully from {MODEL_PATH}")
    except Exception as e:
        print(f"Failed to load model weights: {e}")
        raise
else:
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")


# ========== valuating ===========
for episode in range(1, TOTAL_EPISODES + 1):
    state = env.reset()  # 重置环境
    state = preprocess_frame(state)
    state = np.expand_dims(state, axis=0)  # 增加 channel 维度
    state = np.expand_dims(state, axis=0)  # 增加 batch 维度
    done = False
    total_reward = 0

    while not done:
     
        if VISUALIZE:
            env.render()

        # 执行动作
        state_tensor = torch.tensor(state, dtype=torch.float32, device=device)
        with torch.no_grad():
            action_probs, _ = ppo(state_tensor)  
            action_dist = torch.distributions.Categorical(action_probs)  
            action = action_dist.sample().item()  

        next_state, reward, done, info = env.step(action)  
        next_state = preprocess_frame(next_state)
        next_state = np.expand_dims(next_state, axis=0)  
        next_state = np.expand_dims(next_state, axis=0)  

        total_reward += reward
        state = next_state  

    print(f"Episode {episode}/{TOTAL_EPISODES} - Total Reward: {total_reward}")

env.close()

