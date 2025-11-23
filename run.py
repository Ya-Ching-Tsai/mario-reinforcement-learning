import os
import numpy as np
import random
import torch
import torch.nn as nn
import cv2
from tqdm import tqdm
import gym
import gym_super_mario_bros                                      #導入gym_super_mario_bros，這是一個基於 Gym 的模組，用於模擬《Super Mario Bros》遊戲環境。
from nes_py.wrappers import JoypadSpace                          #從nes_py中導入JoypadSpace，用於限制遊戲中可用的按鈕動作（例如僅允許「移動右」或「跳躍」的動作集合）。
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT         #從 gym_super_mario_bros中導入SIMPLE_MOVEMENT，這是一個預定義的按鈕動作集合（如「右移」、「跳躍」等），用於控制 Mario 的行為。
                                                                 #簡化動作空間 NES 控制器有 8 個按鍵（上下左右、A、B、Select、Start），可能的按鍵組合數非常大
from utils import preprocess_frame                               #用於對遊戲的畫面進行預處理，例如灰階化、調整大小等，將其轉換為適合神經網路輸入的格式
from reward import *                                             #模組中導入所有函式，這些函式用於設計和計算自定義獎勵（例如根據 Mario 的硬幣數量、水平位移等來計算獎勵）。
from model import CustomCNN                                      #自定義的卷積神經網路模型，用於處理遊戲畫面並生成動作決策
from DQN import DQN, ReplayMemory 

# class EpisodicLifeWrapper(gym.Wrapper):
#     def __init__(self, env):
#         super(EpisodicLifeWrapper, self).__init__(env)
#         self.prev_life = None  # 上一回合的生命數量

#     def reset(self, **kwargs):
#         """重置環境，並初始化上一回合的生命數量"""
#         self.prev_life = None  # 每次開始新回合時重置
#         return self.env.reset(**kwargs)

#     def step(self, action):
#         """檢查玩家是否死亡，若死亡則重置環境"""
#         obs, reward, done, info = self.env.step(action)

#         # 如果info中有生命數量的資料
#         if 'life' in info:
#             if self.prev_life is not None and info['life'] < self.prev_life:
#                 # 如果生命數量減少，表示死亡，重置環境
#                 print("Agent died! Resetting environment...")
#                 done = True  # 標記為回合結束

#         # 更新上一回合的生命數量
#         self.prev_life = info.get('life', self.prev_life)
        
#         return obs, reward, done, info
    
# 定義 MaxAndSkipEnv，在每 skip 幀才返回一次畫面觀測，以減少處理每一幀的計算負擔，提高訓練效率。
class MaxAndSkipEnv(gym.Wrapper):
    def __init__(self, env, skip=4):
        """Return only every `skip`-th frame"""
        super(MaxAndSkipEnv, self).__init__(env)
        self._obs_buffer = np.zeros((2,) + env.observation_space.shape, dtype=np.uint8)
        self._skip = skip

    def step(self, action):
        total_reward = 0.0
        done = None
        for i in range(self._skip):
            obs, reward, done, info = self.env.step(action)
            if i == self._skip - 2: self._obs_buffer[0] = obs
            if i == self._skip - 1: self._obs_buffer[1] = obs
            total_reward += reward
            if done:
                break
        max_frame = self._obs_buffer.max(axis=0)
        return max_frame, total_reward, done, info

    def reset(self):
        return self.env.reset()

# 創建並包裝環境
env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0')
env = JoypadSpace(env, SIMPLE_MOVEMENT)  # 限制按鍵動作
env = MaxAndSkipEnv(env, skip=4)  # 添加 MaxAndSkipEnv 包裝器
# env = EpisodicLifeWrapper(env)  # 包裝環境



#========= basic train config==============================================
LR = 0.00001
BATCH_SIZE = 32                 #達到batch size更新主網路參數 達到50次更新目標網路的參數
GAMMA = 0.99                    #控制模型對長期獎勵和短期獎勵的權衡 gamma靠近1 模型更重視長期獎勵
MEMORY_SIZE = 2000             #用來儲存，遊戲過程中的記錄 如果存超過了 會刪除最早進來的
EPSILON_END = 0.3               #在訓練過程中，會逐漸從探索（隨機選擇動作）轉向利用（選擇模型預測的最佳動作）。
                                #EPSILON的值會隨著訓練進展逐漸下降，直到達到此最小值0.3
                                #即訓練後期仍保留 30% 的探索概率，避免模型陷入局部最優解
TARGET_UPDATE = 50              #每隔幾回合去更新目標網路的權重
TOTAL_TIMESTEPS = 1000          #總訓練的回合數
VISUALIZE = True                #是否在訓練過程中渲染遊戲畫面 顯示遊戲畫面
MAX_STAGNATION_STEPS = 500      # Max steps without x_pos change 500
device = torch.device("mps")
print(torch.backends.mps.is_available())  # 應返回 True

def clip_reward(value, min_value=-4000, max_value=4000):
    """
    限制獎勵值的範圍，防止獎勵過大或過小
    """
    return max(min(value, max_value), min_value)

# ========================DQN Initialization==========================================
obs_shape = (1, 84, 84)                         #obs_shape = (1, 84, 84)
n_actions = len(SIMPLE_MOVEMENT)                #定義動作空間大小，使用SIMPLE_MOVEMENT中的動作數量（例如向右移動、跳躍等）
model = CustomCNN                               #指定模型架構為CustomCNN用於處理圖像並預測各動作的 Q 值
dqn = DQN(                                      #初始化 DQN agent
    model=model,
    state_dim=obs_shape,                        #狀態空間大小
    action_dim=n_actions,                       #動作空間大小
    learning_rate=LR,                           #學習率
    gamma=GAMMA,                                #折扣因子，用於計算未來獎勵
    epsilon=EPSILON_END,                        #初始探索率
    target_update=TARGET_UPDATE,                #目標網路更新頻率
    device=device
)

memory = ReplayMemory(MEMORY_SIZE)              #創建經驗回放記憶體，用於存儲狀態轉移
step = 0                                        #記錄總步數
best_reward = -float('inf')                     # 儲存最佳累積獎勵Track the best reward in each SAVE_INTERVAL  
cumulative_reward = 0                           # 當前時間步的總累積獎勵Track cumulative reward for the current timestep

#=======================訓練開始============================

for timestep in tqdm(range(1, TOTAL_TIMESTEPS + 1), desc="Training Progress"):
    state = env.reset()
    state = preprocess_frame(state)
    state = np.expand_dims(state, axis=0)

    done = False
    prev_info = {
        "x_pos": 0,
        "y_pos": 0,
        "score": 0,
        "coins": 0,
        "time": 400,
        "flag_get": False,
        "life": 3,
    }
    stagnation_time = 0  # 初始化停滯時間
    cumulative_custom_reward = 0
    cumulative_reward = 0

    while not done:
        # 使用 DQN 選擇動作
        action_index = dqn.take_action(state)
        action = SIMPLE_MOVEMENT[action_index]

        # 執行動作並獲取下一狀態
        next_state, reward, done, info = env.step(action_index)
        next_state = preprocess_frame(next_state)
        next_state = np.expand_dims(next_state, axis=0)

        # 累計獎勵
        cumulative_reward += reward

        # ===========================計算自定義獎勵==========================
        custom_reward = 0
        custom_reward += clip_reward(get_coin_reward(info, reward, prev_info))
        custom_reward += clip_reward(distance_x_offset_reward(info, reward, prev_info))
        custom_reward += clip_reward(distance_y_offset_reward(info, reward, prev_info))
        custom_reward += clip_reward(complex_action_reward(info, reward, action))
        # custom_reward += clip_reward(death_penalty(info, reward, prev_info))
        # 其他獎勵與懲罰
        # custom_reward += clip_reward(jump_reward_with_context(info, reward, prev_info))
        custom_reward += clip_reward(monster_score_reward(info, reward, prev_info))
        custom_reward += clip_reward(stagnation_penalty(info, reward, prev_info, stagnation_time))
        custom_reward += clip_reward(monster_collision_penalty(info, reward, prev_info))
        #custom_reward += clip_reward(jump_over_monster_reward(info, reward, prev_info))
        custom_reward += avoid_falling_reward(info, custom_reward, prev_info, ground_level=0, fall_penalty=-50)  # 防止掉落懲罰
        custom_reward += clip_reward(final_flag_reward(info, reward))
        cumulative_custom_reward += custom_reward
        # ===========================

        # 停滯檢查
        if info["x_pos"] == prev_info["x_pos"]:
            stagnation_time += 1
            if stagnation_time >= MAX_STAGNATION_STEPS:
                print(f"Timestep {timestep} - Early stop triggered due to x_pos stagnation.")
                done = True
        else:
            stagnation_time = 0

        # 存儲狀態轉移到記憶體
        memory.push(state, action_index, custom_reward, next_state, done)
        # memory.push(state, action_index, reward, next_state, done)
        # 更新當前狀態
        state = next_state
        prev_info = info

        # 訓練 DQN
        if len(memory) >= BATCH_SIZE:
            batch = memory.sample(BATCH_SIZE)
            state_dict = {
                'states': batch[0],
                'actions': batch[1],
                'rewards': batch[2],
                'next_states': batch[3],
                'dones': batch[4],
            }
            dqn.train_per_step(state_dict)

        # 更新 epsilon
        # dqn.epsilon = EPSILON_END

        # 在每次 timestep 中更新 epsilon///
        dqn.epsilon = EPSILON_END

        # 可視化
        if VISUALIZE:
            env.render()

    # 輸出當前 timestep 的累積獎勵
    print(f"Timestep {timestep} - Total Reward: {cumulative_reward} - Total Custom Reward: {cumulative_custom_reward}")

  #保存最佳模型
    # if cumulative_reward > best_reward:  # 使用自定義獎勵判斷
    #     best_reward = cumulative_reward
    #     os.makedirs("ckpt_test", exist_ok=True)
    #     model_path = os.path.join("ckpt_test", f"step_{timestep}_reward_{int(cumulative_reward)}_custom_{int(cumulative_custom_reward)}.pth")
    #     torch.save(dqn.q_net.state_dict(), model_path)
    #     print(f"Model saved: {model_path}")

    if cumulative_custom_reward > best_reward:  # 使用自定義獎勵判斷
        best_reward = cumulative_custom_reward
        os.makedirs("ckpt_test", exist_ok=True)
        model_path = os.path.join("ckpt_test", f"step_{timestep}_reward_{int(cumulative_reward)}_custom_{int(cumulative_custom_reward)}.pth")
        torch.save(dqn.q_net.state_dict(), model_path)
        print(f"Model saved: {model_path}")

env.close()  