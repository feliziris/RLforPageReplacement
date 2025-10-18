import gymnasium as gym
from gymnasium import spaces
from gymnasium import Env
from gymnasium.spaces import Box
import torch
import numpy as np
import envs.util as util

import yaml

class FullyAssociativeCache(Env):
    metadata = {"render_modes": ["human"], "render_fps": 30}
    def __init__(self, render_mode=None):
        super().__init__()
        with open('param.yml', 'r') as file:
            params = yaml.safe_load(file)
            hyperparams = params['ppo']
        
        self.render_mode=render_mode
        
        self.train_trace_path = hyperparams['train_trace_path']
        self.seq = util.get_vpn_list(self.train_trace_path)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.capacity = hyperparams['capacity']
        self.cache = []
        self.recency = []
        self.freq_after_insertion = []
        self.hit_per_rank = [0] * self.capacity
        self.miss = 0.0
        self.hit = 0.0
        self.t = 0
        
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, \
            shape=(400,), dtype=np.float32)
        self.action_space = spaces.Discrete(self.capacity)
        
        self.end = 2000000

    def step(self, action:int):
        truncated = False
        terminated = False
        mask = 0.0
        reward = 0.0

        cur_page = self.seq[self.t]
        slot_available = True if len(self.cache) < self.capacity else False

        if cur_page in self.cache:
            reward = 1.0
            self.hit += 1

            idx = self.cache.index(cur_page)
            page_hit = self.cache.pop(idx)
            self.cache.insert(0, page_hit)
            self.recency.pop(idx)
            self.recency.insert(0, self.t)
            freq = self.freq_after_insertion.pop(idx)
            self.freq_after_insertion.insert(0, freq+1)

            cur_cache_size = len(self.cache)
            if cur_cache_size < self.capacity:
                self.hit_per_rank[self.capacity-cur_cache_size+idx] += 1
            else:
                self.hit_per_rank[idx] += 1
            
        else:
            if len(self.cache) >= self.capacity:
                reward = -1.0
                self.miss += 1
            
            if slot_available:
                self.cache.insert(0, cur_page)
                self.recency.insert(0, self.t)
                self.freq_after_insertion.insert(0, 1)
            
            else:
                if 0 <= action < self.capacity:
                    self.cache.pop(action)
                    self.recency.pop(action)
                    self.recency.insert(0, self.t)
                    self.freq_after_insertion.pop(action)
                    self.freq_after_insertion.insert(0, 0)

                    self.cache.insert(0, cur_page)
                else:
                    print("[ERROR] Out of action index")
                    exit()
        
        self.t += 1
        if self.t >= self.end:
            terminated = True
            state = np.zeros(4*self.capacity, dtype=np.float32)
            
        else:
            state = self._transform_state()
            mask = 0.0
            next_is_in_cache = True if self.seq[self.t] in self.cache else False
            slot_available = True if len(self.cache) < self.capacity else False

            if (not next_is_in_cache) and (not slot_available):
                mask = 1.0
        
        info = {}
        
        return (state, reward, mask, terminated, info)

    def _transform_state(self):
        def norm_rank(x):
            return (x)/(self.capacity - 1)
        
        def norm_recency(v):
            v_max = self.t - min(self.recency)
            v_min = self.t - max(self.recency)
            return (v - v_min)/(v_max - v_min) if v_max > v_min else 0.0
        
        def norm_freq(freq):
            v_max = max(self.freq_after_insertion)
            v_min = min(self.freq_after_insertion)
            return (freq-v_min)/(v_max - v_min) if v_max > v_min else 0.0
        
        def norm_hit_cnt(n_hit):
            v_max = max(self.hit_per_rank)
            v_min = min(self.hit_per_rank)
            return (n_hit - v_min)/(v_max - v_min) if v_max > v_min else 0.0
        
        slot_feats = []
        cur_cache_size = len(self.cache)
        if cur_cache_size < self.capacity:
            slot_feats += [0.0, 0.0, 0.0, 0.0] * self.capacity
        else:
            for rank in range(self.capacity):
                slot_feats += [norm_rank(rank), norm_recency(self.recency[rank]), \
                               norm_freq(self.freq_after_insertion[rank]), norm_hit_cnt(self.hit_per_rank[rank])]
        
        state = np.array(slot_feats, dtype = np.float32)

        return state
    
    def hit_ratio(self):
        if self.hit + self.miss > 0:
            return round(self.hit/(self.hit+self.miss), 2)
        else:
            return None
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        self.cache = []
        self.recency = []
        self.freq_after_insertion = []
        self.hit_per_rank = [0] * self.capacity
        info = {}
        
        return self._transform_state(), info

    def render(self):
        return super().render()
    
    def close(self):
        return


