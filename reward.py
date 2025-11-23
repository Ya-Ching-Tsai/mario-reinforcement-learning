import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
import cv2

# Env state 
# info = {
#     "x_pos",  # (int) The player's horizontal position in the level.
#     "y_pos",  # (int) The player's vertical position in the level.
#     "score",  # (int) The current score accumulated by the player.
#     "coins",  # (int) The number of coins the player has collected.
#     "time",   # (int) The remaining time for the level.
#     "flag_get",  # (bool) True if the player has reached the end flag (level completion).
#     "life"   # (int) The number of lives the player has left.
# }

#simple actions_dim = 7 
SIMPLE_MOVEMENT = [
     ["NOOP"],       # Do nothing.
     ["right"],      # Move right.
     ["right", "A"], # Move right and jump.
     ["right", "B"], # Move right and run.
     ["right", "A", "B"], # Move right, run, and jump.
     ["A"],          # Jump straight up.
     ["left"],       # Move left.
 ]

#-----------------------------------------------------------------------------
#獎勵函數
'''
get_coin_reward         : 根據硬幣數量變化提供額外獎勵

'''
'''
環境資訊 (info)
1."x_pos": 水平位置，用於判斷角色的前進情況
2."y_pos": 垂直位置，用於分析跳躍或下落行為
3."score": 玩家目前的遊戲分數
4."coins": 收集到的硬幣數量
5."time": 剩餘時間
5."flag_get": 是否到達終點旗幟（遊戲完成）
6."life": 玩家剩餘的生命數
'''

#===============to do===============================請自定義獎勵函數 至少7個(包含提供的)
#例子:用來獎勵玩家蒐集硬幣的行為
def get_coin_reward(info, reward, prev_info):
    # Reward for collecting coins
    total_reward = reward
    total_reward += (info['coins'] - prev_info['coins']) * 20  # Reward per coin collected
    return total_reward

def distance_x_offset_reward(info, reward, prev_info):
    total_reward = reward
    x_offset = info['x_pos'] - prev_info['x_pos']
    if x_offset > 0:  # Moving right
        total_reward += x_offset * 25  # Reward for moving right
    elif x_offset < 0:  # Moving left
        total_reward -= abs(x_offset) * 10  # Penalty for moving left
    return total_reward

# def death_penalty(info, reward, prev_info):
#     """
#     當代理死亡時，根據生命數量的變化來給予懲罰。
#     :param info: 當前回合的遊戲狀態（包括生命數量等信息）
#     :param reward: 當前的獎勳
#     :param prev_info: 上一回合的遊戲狀態
#     :return: 返回更新後的獎勳
#     """
#     total_reward = reward

#     # 檢查當前回合和上一回合的生命數量
#     if 'life' in info and 'life' in prev_info:
#         if info['life'] < prev_info['life']:
#             # 如果生命數量減少，表示死亡，給予懲罰
#             print("Agent died! Applying death penalty...")
#             total_reward -= -500  # 死亡懲罰，這裡設為 -1000，你可以根據需要調整

#     return total_reward

def distance_y_offset_reward(info, reward, prev_info):
    total_reward = reward
    y_offset = (info['y_pos'] - prev_info['y_pos'])  # 計算垂直高度的變化
    if y_offset > 0:  # 如果發生了跳躍或高度變化
        total_reward += y_offset * 50  # 根據高度變化給予獎勵（加倍可以提高激勵）
    return total_reward

def complex_action_reward(info, reward, action):
        total_reward = reward
        if action == ["right", "A", "B"]:  # 向右奔跑並跳躍
            total_reward += 800
        elif action == ["right", "A"]:  # 向右跳躍
            total_reward += 600
        elif action == ["up", "A"]:  # 向上跳過障礙物（如水管）
            total_reward += 900  # 強化激勵水管跳過
        return total_reward

def stagnation_penalty(info, reward, prev_info, stagnation_time):
    total_reward = reward
    if stagnation_time > 10:  # 超過 10 步未移動
        total_reward -= stagnation_time * 5  # 懲罰
    return total_reward

#用來鼓勵玩家提高分數（例如擊敗敵人)
def monster_score_reward(info, reward, prev_info):
    total_reward = reward
    score_increase = info['score'] - prev_info['score']  # 計算分數增量
    if score_increase > 0:  # 當分數提升（擊敗敵人）
        total_reward += score_increase * 50  # 加大分數提升的權重
    return total_reward

def monster_collision_penalty(info, reward, prev_info):
    total_reward = reward
    if info['life'] < prev_info['life']:  # 撞到敵人減少生命
        total_reward -= 800  # 強化懲罰
    return total_reward

def jump_over_monster_reward(info, reward, prev_info):
    total_reward = reward
    if info['score'] > prev_info['score'] and info['y_pos'] > prev_info['y_pos']:
        total_reward += 600  # Reward for jumping over the monster
    return total_reward

def avoid_falling_reward(info, reward, prev_info, ground_level=70, fall_penalty=-500):
    total_reward = reward
    if info['y_pos'] < ground_level:
        total_reward += fall_penalty
    elif info['y_pos'] < prev_info['y_pos'] and (prev_info['y_pos'] - info['y_pos']) > 20:
        total_reward += fall_penalty
    else:
        total_reward += 200  # 安全狀態
    return total_reward

#用來鼓勵玩家完成關卡（到達終點旗幟）
def final_flag_reward(info, reward):
    total_reward = reward
    if info['flag_get']:  # 如果到達終點旗幟
        total_reward += 4000  # 給予一個極高的獎勵
    return total_reward

#===============to do==========================================

