import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque, namedtuple
import random
import numpy as np


class ReplayMemory(object):
    def __init__(self, capacity):
        self.memory = deque([], maxlen=capacity)
    
    def push(self, transition: tuple): # (s, a, r, s', t)
        self.memory.append(transition)
    
    def sample(self, mini_batch_size):
        return random.sample(self.memory, mini_batch_size)
    
    def __len__(self):
        return len(self.memory)