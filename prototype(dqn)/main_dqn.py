import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
import torch.optim as optim

import Environment as env
from Environment import FullyAssociateCache2, FullyAssociateCache3
from dqn import DQN
from experience_replay import ReplayMemory
import util

import yaml
import argparse
import logging
import re
from datetime import datetime


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu")

# device = torch.device("cpu")

# seed 바꿔가면서 5번 정도 바꿔가며 학습 후 비교
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


class Agent():
    def __init__(self, hyperparam):
        with open('param.yml', 'r') as file:
            params = yaml.safe_load(file)
            hyperparams = params[hyperparam]
        
        self.train_trace_path = hyperparams['train_trace_path']
        self.test_trace_path = hyperparams['test_trace_path']
        self.capacity = hyperparams['capacity']
        self.memory_size = hyperparams['replay_memory_size']
        self.mini_batch_size = hyperparams['mini_batch_size']
        self.gamma = hyperparams['discount_factor']
        self.eps_init = hyperparams['eps_init']
        self.eps_decay = hyperparams['eps_decay']
        self.eps_min = hyperparams['eps_min']
        self.q_target_sync = hyperparams['q_target_sync']
        
        self.loss_fn = nn.CrossEntropyLoss()
        self.optimizer = None
        self.lr = hyperparams['learning_rate']
        self.train_data = util.get_vpn_list(self.train_trace_path)
        self.test_data = util.get_vpn_list(self.test_trace_path)
        self.SAVE_FILE = hyperparams['model_save_pth']
        self.LOAD_FILE = hyperparams['model_load_pth']
        self.log_dir = hyperparams['log_dir']
        self.model_dir = hyperparams['model_dir']
        self.debug = 0
        
    
    
    def run(self, is_training: bool, model: str | None, log: bool | None):
        if is_training:
            access_seq = self.train_data
            pth = re.split(r'[/.]', self.SAVE_FILE)[1]
            self.LOG_FILE = f'{self.log_dir}{pth}_train.log'
        else:
            access_seq = self.test_data
            pth = re.split(r'[/.]', self.LOAD_FILE)[1]
            self.LOG_FILE = f'{self.log_dir}{pth}_test.log'
        
        if log:
            logging.basicConfig(filename=self.LOG_FILE, \
                level=logging.INFO, \
                    format="%(message)s")
            
        max_id = max(access_seq)
        min_id = min(access_seq)
        
        env = FullyAssociateCache3(access_seq, self.capacity, max_id, min_id)
        state = env.reset()
        
        state_dim = state.shape[0]
        action_dim = self.capacity
        policy_net = DQN(state_dim, action_dim).to(device)
        
        if is_training:
            memory = ReplayMemory(10000)
            
            eps = self.eps_init
            
            target_net = DQN(state_dim, action_dim).to(device)
            if model != None:
                policy_net.load_state_dict(torch.load(model, weights_only=True))
            target_net.load_state_dict(policy_net.state_dict())
            
            self.optimizer = torch.optim.Adam(policy_net.parameters(), lr=self.lr)
            
            step_count = 0
            eps = self.eps_init
            eps_history = []
            
        else:
            policy_net.load_state_dict(torch.load(self.LOAD_FILE, weights_only=True))
            policy_net.eval()
                
        rewards_per_episode = []
        for n_epi in range(1):
            state = torch.tensor(state, dtype=torch.float, device=device)
            
            terminated  = False
            mask = np.zeros(self.capacity, dtype=np.float32)
            episode_reward = 0.0
            cnt = 0
            
            # step() return : (state, mask, reward, terminated , {"t": self.t})
            while not terminated :
                if mask is None:
                    print("mask is None")
                    return
                if mask is not None and mask.sum() == 0:
                    action = torch.tensor(0, dtype=torch.int64, device=device)
                    
                if mask is not None and mask.sum() > 0: # 캐시 아직 다 안찼을 때
                    if is_training:
                        if random.random() >= eps: # exploitation: eps 보다 크면 q_net으로 cache slot 선택
                            with torch.no_grad():
                                action = policy_net(state.unsqueeze(0)).squeeze().argmax() # 캐시 슬롯 중 가장 높은 확률을 가지는 위치의 인덱스 뽑아냄
                        
                        else: # exploration
                            action = int(random.randrange(action_dim))
                            action = torch.tensor(action, dtype=torch.int64, device=device)
                    
                    else: # test
                        with torch.no_grad():
                            action = policy_net(state.unsqueeze(0)).squeeze().argmax()
                
                new_state, mask, reward, terminated, _ = env.step(action.item())
                
                episode_reward += reward
                
                new_state = torch.tensor(new_state, dtype=torch.float, device=device)
                reward = torch.tensor(reward, dtype=torch.float, device=device)
                
                if is_training and mask.sum() > 0:
                    memory.push((state, action, reward, new_state, terminated)) # mask 정보는 넣어야할지 보류
                    
                    step_count += 1
                
                state = new_state
                
                
                if log:
                    if cnt % 10000 == 0:
                        logging.info(f"episode {n_epi}: reward {episode_reward} (d {episode_reward-self.debug})\n ")
                        self.debug = episode_reward
                        cnt = 0
                
                cnt += 1
                
                if is_training:
                    # decaying epsilon-greedy
                    eps_history.append(eps)
                    eps = max(eps*self.eps_decay, self.eps_min)
                    
                    if len(memory.memory) > self.mini_batch_size:
                        mini_batch = memory.sample(self.mini_batch_size)
                        
                        self.optimize(cnt, mini_batch, policy_net, target_net) # replay memory 아직 안찼으면 return

                        if step_count > self.q_target_sync:
                            target_net.load_state_dict(policy_net.state_dict())
                            # print("policy network to target network update !!!")
                            step_count = 0
            
            rewards_per_episode.append(episode_reward)
                
            if is_training and terminated:
                # print("Hayan")
                if log:
                    logging.info(f"Saved model at reward {episode_reward}")
                torch.save(policy_net.state_dict(), self.SAVE_FILE)
            
        # env.debug()
        print('Complete')
        
        
    def optimize(self, cnt, mini_batch, policy_net, target_net):
        states, actions, rewards, new_states, terminations = zip(*mini_batch)
        
        states = torch.stack(states)
        actions = torch.stack(actions)
        rewards = torch.stack(rewards)
        new_states = torch.stack(new_states)
        terminations = torch.tensor(terminations).float().to(device)
        
        with torch.no_grad():
            target_q = rewards + (1-terminations) * self.gamma * target_net(new_states).max(dim=1)[0]
        
        current_q = policy_net(states).gather(dim=1, index=actions.unsqueeze(dim=1)).squeeze() # action의 값들이 index로 dim=1 기준으로 -> network output에서 추출
        loss = self.loss_fn(current_q, target_q)
        
        self.optimizer.zero_grad()    # clear gradients
        loss.backward()               # compute gradients
        self.optimizer.step()         # update network parameters


if __name__=='__main__':
    parser = argparse.ArgumentParser(description='Set version, Train or Test')
    parser.add_argument('--version', '-v', help='Set hyperparam version in yaml')
    parser.add_argument('--model', type=str, help='model file to load')

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--train', action='store_true', help='Running train mode')
    mode.add_argument('--test', action='store_true', help='Running test mode')
    
    log = parser.add_mutually_exclusive_group(required=True)
    log.add_argument('--log', dest='log', action='store_true', help='Enabling logging')
    log.add_argument('--no-log', dest='log', action='store_false', help='Disabling logging')
    args = parser.parse_args()
    
    
    # main
    agent = Agent(hyperparam='v3')
    if args.train:
        agent.run(is_training=True, model=args.model, log=args.log)
    if args.test:
        agent.run(is_training=False, model=args.model, log=args.log)  