import gymnasium as gym
from gymnasium import spaces
import torch
import numpy as np

import yaml

class FullyAssociateCache(gym.Env):
    # metadata = {"render_modes": ["human"]}

    def __init__(self, access_seq):
        super().__init__()
        with open('param.yml', 'r') as file:
            params = yaml.safe_load(file)
            hyperparams = params['ppo']

        self.render_mode = None
        self.action_space = spaces.Discrete(self.capacity)
        self.observation_space = spaces.Discrete(4*self.capacity)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.seq = access_seq
        self.capacity = hyperparams['capacity']
        self.cache = []
        self.recency = []
        self.freq_after_insertion = []
        self.hit_per_rank = [0] * self.capacity
        self.miss = 0.0
        self.hit = 0.0
        self.t = 0

        self.end = 2000000

    def step(self, action:int):
        terminated = False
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
            if len(self.cache) >= self.cache:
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
                    print("[ERROR] Out of index")
                    exit()
        
        self.t += 1
        if self.t >= self.spec.max_episode_steps:
            terminated = True
            state = np.zeros(4*self.capacity, dtype=np.float32)
            mask = np.zeros(self.capacity, dtype=np.float32)
            
        else:
            state = self._transform_state()
            mask = np.zeros(self.capacity, dtype=np.float32)
            next_is_in_cache = True if self.seq[self.t] in self.cache else False
            slot_available = True if len(self.cache) < self.capacity else False

            if (not next_is_in_cache) and (not slot_available):
                mask[:] = 1.0
        
        return (state, mask, reward, terminated, {})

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
    
    def reset(self, seed=None, option=None):
        super().reset(seed=seed)
        self.t = 0
        self.cache = []
        self.recency = []
        self.freq_after_insertion = []
        self.hit_per_rank = [0] * self.capacity
        
        return self._transform_state, {}

    def render(self):
        return super().render()
    
    def close(self):
        return


gym.register(
    id="FullyAssociateCache-ppo",             # 환경 이름
    entry_point=__name__ + ":FullyAssociateCache",  # 모듈:클래스 경로
    max_episode_steps=2000000                      # optional
    # reward_threshold=10.0                     # optional
)