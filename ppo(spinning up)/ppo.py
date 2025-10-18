import torch
from torch import nn
from torch.distributions.normal import Normal
from torch.distributions.categorical import Categorical
from torch.optim import Adam

import numpy as np
import gymnasium as gym

def mlp(sizes, activation, output_activation=nn.Identity):
    layers = []
    for j in range(len(sizes)-1):
        act = activation if j < len(sizes)-2 else output_activation
        layers += [nn.Linear(sizes[j], sizes[j+1]), act()]
    return nn.Sequential(*layers)

class Actor(nn.Module):
    def _distribution(self, obs):
        raise NotImplementedError
    
    def _log_prob_from_distribution(self, pi, act):
        raise NotImplementedError
    
    def forward(self, obs, act=None):
        pi = self._distribution(obs)
        logp_a = None
        if act is not None:
            logp_a = self._log_prob_from_distribution(pi, act)
        return pi, logp_a


class MLPCategoricalActor(Actor):
    def __init__(self, state_dim, action_dim, hidden_dim):
        super().__init__()
        self.pi_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),  
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim),
            nn.Softmax(dim=-1)
        )
    
    def _distribution(self, obs):
        logits = self.pi_net(obs)
        return Categorical(logits)
    
    def _log_prob_from_distribution(self, pi, act):
        return pi.log_prob(act) # 해당 action의 log_prob

class MLPCritic(nn.Module):
    def __init__(self, state_dim, hidden_sizes, activation):
        super().__init__()
        self.v_net = mlp([state_dim, list(hidden_sizes) + [1], activation])
    
    def forward(self, obs):
        return torch.squeeze(self.v_net(obs), -1)

class MLPActorCritic(nn.Module):
    def __init__(self, observation_space, action_space, \
                 hidden_sizes=(64, 64), activation=nn.Tanh):
        super().__init__()
        
        state_dim = observation_space.shape[0]
        
        self.pi = MLPCategoricalActor(state_dim, action_space.n, hidden_sizes, activation)
        # value function
        self.v = MLPCritic(state_dim, hidden_sizes, activation)
    
    def step(self, obs):
        with torch.no_grad():
            pi = self.pi._distribution(obs)
            a = pi.sample()
            logp_a = self.pi._log_prob_from_distribution(pi, a)
            v = self.v(obs)
        return a.numpy(), v.numpy(), logp_a.numpy()
    
    def act(self, obs):
        return self.step(obs)[0]
            

