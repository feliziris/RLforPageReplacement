import torch
import numpy as np
from util import belady_get_vpn_list, get_vpn_list
import logging


class FullyAssociateCache():
    def __init__(self, access_seq, cache_size: int, max_page_id: int, min_page_id: int):
        self.device = torch.device("cuda" if torch.cuda.is_available() \
            else "cpu")
        self.seq = access_seq
        self.n = len(access_seq)
        self.C = cache_size
        self.max_page = max_page_id
        self.min_page = min_page_id
        self.t = 0
        self.prev = self.seq[0]
        self.cache = []
        self.recency = []
        self.freq_after_insertion = [] # freq
        self.hit_per_rank = [0] * self.C
        # self.t_diff_max = 87620
        # self.t_diff_min = 1
        self.miss = 0.0
        self.hit = 0.0
       
    def step(self, action: int):
        if self.t % 10000 == 0:
            logging.info(f"time step: {self.t}")
            # logging.info(f"vpns in cache: {self.cache}")
            if self.hit + self.miss > 0:
                logging.info(f"hit ratio: {self.hit/(self.hit+self.miss):.2f}")
            
        terminated = False
        reward = 0.0
        
        cur_page = self.seq[self.t]
        
        slot_avail = True if len(self.cache) < self.C else False
        
        if cur_page in self.cache: # cache hit
            reward = 1.0
            self.hit += 1
            
            idx = self.cache.index(cur_page)
            hit_page = self.cache.pop(idx)
            self.cache.insert(0, hit_page)
            self.recency.pop(idx)
            self.recency.insert(0, self.t)
            freq = self.freq_after_insertion.pop(idx)
            self.freq_after_insertion.insert(0, freq+1)
            
            length = len(self.cache)
            if length < self.C:
                self.hit_per_rank[self.C-length+idx] += 1
            else:
                self.hit_per_rank[idx] += 1
        
        else: # cache miss
            if len(self.cache) >= self.C: # cold-miss 고려
                reward = -1.0
                self.miss += 1
            
            if slot_avail:
                self.cache.insert(0, cur_page)
                self.recency.insert(0, self.t)
                self.freq_after_insertion.insert(0, 1)
                
            else:
                if 0 <= action < self.C:
                    self.cache.pop(action)
                    self.recency.pop(action)
                    self.recency.insert(0, self.t)
                    self.freq_after_insertion.pop(action)
                    self.freq_after_insertion.insert(0, 0)
                    
                    self.cache.insert(0, cur_page)
                else:
                    print("[ERROR] Out of index")

        self.t += 1
        if self.t >= self.n: # 모든 seq에 대해서 학습했을 시
            terminated = True
            state = np.zeros(4*self.C, dtype=np.float32) # state 어떻게 정하느냐에 따라 달라짐
            mask = np.zeros(self.C, dtype=np.float32) # 0
            return (state, mask, reward, terminated, {"t": self.t})
        
        state = self._features()
        
        mask = np.zeros(self.C, dtype=np.float32)
        next_is_in_cache = True if self.seq[self.t] in self.cache else False
        slot_avail_in_cache = True if len(self.cache) < self.C else False
        
        if (not next_is_in_cache) and (not slot_avail_in_cache): # cache miss and eviction
            mask[:] = 1.0
            
        return (state, mask, reward, terminated, {"t": self.t})
    
    
    def _features(self) -> np.ndarray:
        def norm_rank(x):
            return (x)/(self.C - 1)
        
        def norm_lpn(lpn):
            return (lpn-self.min_page)/(self.max_page-self.min_page)
        
        def norm_recency(v):
            v_max = self.t - min(self.recency)
            v_min = self.t - max(self.recency)
            return (v - v_min)/(v_max - v_min) if v_max > v_min else 0.0
        
        def norm_freq(freq):
            v_max = max(self.freq_after_insertion)
            v_min = min(self.freq_after_insertion)
            return (freq-v_min)/(v_max - v_min) if v_max > v_min else 0.0
        
        def norm_n_hit(n_hit):
            v_max = max(self.hit_per_rank)
            v_min = min(self.hit_per_rank)
            return (n_hit - v_min)/(v_max - v_min) if v_max > v_min else 0.0
        
        slot_feats = []
        length = len(self.cache)
        if length < self.C:
            for i in range(self.C - length):
                slot_feats += [0.0, 0.0, 0.0, 0.0]
            
            for j in range(length):
                rank = self.C - length + j
                slot_feats += [norm_rank(rank), norm_recency(self.recency[j]), \
                    norm_freq(self.freq_after_insertion[j]), norm_n_hit(self.hit_per_rank[rank])]
        
        else:
            for rank in range(self.C):
                slot_feats += [norm_rank(rank), norm_recency(self.recency[rank]), \
                    norm_freq(self.freq_after_insertion[rank]), norm_n_hit(self.hit_per_rank[rank])]
        
        state = np.array(slot_feats, dtype=np.float32)
        # print("len state: ",len(state))
        # print(state)
        
        return state
    
    def reset(self) -> np.ndarray:
        self.t = 0
        self.cache = []
        self.recency = []
        self.freq_after_insertion = []
        self.hit_per_rank = [0] * self.C

        return self._features()
    
    def debug(self):
        print("t_diff_max: ", self.t_diff_max)
        print("t_diff_min: ", self.t_diff_min)


# 연속 hit/miss 시 reward +1/-1씩
class FullyAssociateCache2():
    def __init__(self, access_seq, cache_size: int, max_page_id: int, min_page_id: int):
        self.seq = access_seq
        self.n = len(access_seq)
        self.C = cache_size
        self.n_feat = 4
        self.max_page = max_page_id
        self.min_page = min_page_id
        self.t = 0
        self.prev = self.seq[0]
        self.cache = []
        self.recency = []
        self.freq_after_insertion = [] # freq
        self.hit_per_rank = [0] * self.C
        self.stride = []
        self.t_diff_max = 87620
        self.t_diff_min = 1
        # self.reuse = {}
        self.miss = 0.0
        self.hit = 0.0
        self.n_hit = 0
        self.n_miss = 0
       
    def step(self, action: int):
        if self.t % 10000 == 0:
            logging.info(f"time step: {self.t}")
            # logging.info(f"vpns in cache: {self.cache}")
            if self.hit + self.miss > 0:
                logging.info(f"hit ratio: {self.hit/(self.hit+self.miss):.2f}")
            
        terminated = False
        reward = 0.0
        
        cur_page = self.seq[self.t]
        
        slot_avail = True if len(self.cache) < self.C else False
        
        if cur_page in self.cache: # cache hit
            self.hit += 1
            reward += 1.0
            self.n_hit += 1
            self.n_miss = 0
            if self.n_hit > 1:
                reward += 1.0
            
            idx = self.cache.index(cur_page)
            hit_page = self.cache.pop(idx)
            self.cache.insert(0, hit_page)
            self.recency.pop(idx)
            self.recency.insert(0, self.t)
            freq = self.freq_after_insertion.pop(idx)
            self.freq_after_insertion.insert(0, freq+1)
            if self.t <= 0:
                self.stride.insert(0, -1)
            else:
                self.stride.insert(0, self.seq[self.t-1] - cur_page)

            length = len(self.cache)
            if length < self.C:
                self.hit_per_rank[self.C-length+idx] += 1
                
            else:
                self.hit_per_rank[idx] += 1
        
        else: # cache miss
            self.n_hit = 0
            if len(self.cache) >= self.C: # cold-miss 고려
                reward -= 1.0
                self.miss += 1.0
                self.n_miss += 1
                if self.n_miss > 1:
                    reward -= 1.0
            
            if slot_avail:
                self.cache.insert(0, cur_page)
                self.recency.insert(0, self.t)
                self.freq_after_insertion.insert(0, 1)
                self.stride.insert(0, self.seq[self.t-1] - cur_page)
                
            else:
                if 0 <= action < self.C:
                    self.cache.pop(action)
                    self.recency.pop(action)
                    self.recency.insert(0, self.t)
                    self.freq_after_insertion.pop(action)
                    self.freq_after_insertion.insert(0, 0)
                    # self.stride.pop(action)
                    # self.stride.insert(0, self.seq[self.t-1] - cur_page)
                    
                    self.cache.insert(0, cur_page)
                else:
                    print("[ERROR] Out of index")

        self.t += 1
        if self.t > 2000000: # 모든 seq에 대해서 학습했을 시
            terminated = True
            state = np.zeros(self.n_feat*self.C, dtype=np.float32) # state 어떻게 정하느냐에 따라 달라짐
            mask = np.zeros(self.C, dtype=np.float32) # 0
            return (state, mask, reward, terminated, {"t": self.t})
        
        state = self._features()
        
        mask = np.zeros(self.C, dtype=np.float32)
        next_is_in_cache = True if self.seq[self.t] in self.cache else False
        slot_avail_in_cache = True if len(self.cache) < self.C else False
        
        if (not next_is_in_cache) and (not slot_avail_in_cache): # cache miss and eviction
            mask[:] = 1.0
            
        return (state, mask, reward, terminated, {"t": self.t})
    
    
    def _features(self) -> np.ndarray:
        def norm_rank(x):
            return (x)/(self.C - 1)
        def norm_stride(stride):
            v_max = max(self.stride)
            v_min = min(self.stride)
            return (stride - v_min)/(v_max - v_min) if v_max > v_min else 0.0
        def norm_recency(v):
            v_max = self.t - min(self.recency)
            v_min = self.t - max(self.recency)
            return (v - v_min)/(v_max - v_min) if v_max > v_min else 0.0
        def norm_freq(freq):
            v_max = max(self.freq_after_insertion)
            v_min = min(self.freq_after_insertion)
            return (freq-v_min)/(v_max - v_min) if v_max > v_min else 0.0
        def norm_n_hit(n_hit):
            v_max = max(self.hit_per_rank)
            v_min = min(self.hit_per_rank)
            return (n_hit - v_min)/(v_max - v_min) if v_max > v_min else 0.0
        
        slot_feats = []
        length = len(self.cache)
        if length < self.C:
            for i in range(self.C - length):
                slot_feats += [0.0] * self.n_feat
            
            for j in range(length):
                rank = self.C - length + j
                slot_feats += [norm_rank(rank), norm_n_hit(self.hit_per_rank[rank]), norm_recency(self.recency[j]), \
                    norm_freq(self.freq_after_insertion[j])]
        
        else:
            for rank in range(self.C):
                slot_feats += [norm_rank(rank), norm_n_hit(self.hit_per_rank[rank]), norm_recency(self.recency[rank]), \
                    norm_freq(self.freq_after_insertion[rank])]
        
        state = np.array(slot_feats, dtype=np.float32)
        
        return state
    
    def reset(self) -> np.ndarray:
        self.t = 0
        self.cache = []
        self.recency = []
        self.freq_after_insertion = []
        # self.stride = []
        self.hit_per_rank = [0] * self.C

        return self._features()
    
    def debug(self):
        print("t_diff_max: ", self.t_diff_max)
        print("t_diff_min: ", self.t_diff_min)
    