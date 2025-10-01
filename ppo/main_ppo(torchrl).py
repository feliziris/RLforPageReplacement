import warnings
warnings.filterwarnings("ignore")
from torch import multiprocessing

import torch
from tensordict.nn import TensorDictModule
from tensordict.nn.distributions import NormalParamExtractor
from torch import nn
from torchrl.collectors import SyncDataCollector
from torchrl.data.replay_buffers import ReplayBuffer
from torchrl.data.replay_buffers.samplers import SamplerWithoutReplacement
from torchrl.data.replay_buffers.storages import LazyTensorStorage
from torchrl.envs import (Compose, DoubleToFloat, ObservationNorm, StepCounter, \
    TransformedEnv)
from torchrl.envs.utils import check_env_specs, ExplorationType, set_exploration_type
from torchrl.modules import ProbabilisticActor, TanhNormal, ValueOperator
from torchrl.objectives import ClipPPOLoss
from torchrl.objectives.value import GAE
from collections import defaultdict
from tqdm import tqdm

from Environment import FullyAssociateCache
import util

import yaml
import argparse
import logging
import re
from datetime import datetime

# seed 바꿔가면서 5번 정도 바꿔가며 학습 후 비교
util.set_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() \
            else "cpu")


with open('param.yml', 'r') as file:
    params = yaml.safe_load(file)
    hyperparams = params['v3']
    
train_trace_path = hyperparams['train_trace_path']
test_trace_path = hyperparams['test_trace_path']
capacity = hyperparams['capacity']
lr = 3e-4
train_data = util.get_vpn_list(train_trace_path)
test_data = util.get_vpn_list(test_trace_path)
SAVE_FILE = hyperparams['model_save_pth']
LOAD_FILE = hyperparams['model_load_pth']
log_dir = hyperparams['log_dir']
model_dir = hyperparams['model_dir']
debug = 0

# Hyperparameters
max_grad_norm = 1.0

# data collection parameters
frames_per_batch = 100
total_frames = 2000000

# PPO parameters
sub_batch_size = 64
num_epochs = 1
clip_epsilon = (
    0.2
)
gamma = 0.99
lmbda = 0.95
entropy_eps = 1e-4

def run(is_training: bool, log: bool | None):
    if is_training:
        access_seq = train_data
        pth = re.split(r'[/.]', SAVE_FILE)[1]
        LOG_FILE = f'{log_dir}{pth}_train.log'
    else:
        access_seq = test_data
        pth = re.split(r'[/.]', LOAD_FILE)[1]
        LOG_FILE = f'{log_dir}{pth}_test.log'

    if log:
        logging.basicConfig(filename=LOG_FILE, \
            level=logging.INFO, \
                format="%(message)s")
    max_id = max(access_seq)
    min_id = min(access_seq)
    
    base_env = FullyAssociateCache(access_seq, capacity, max_id, min_id)
    env = TransformedEnv(
        base_env,
        Compose(
            ObservationNorm(in_keys=["observation"]),
            DoubleToFloat,
            StepCounter(),
        ),
    )
    rollout = env.rollout(10)
    state = env.reset()

    state_dim = state.shape[0]
    action_dim = capacity
    
    actor_net = nn.Sequential(
        nn.LazyLinear(state_dim, device=device),
        nn.Tanh(),
        nn.LazyLinear(state_dim, device=device),
        nn.Tanh(),
        nn.LazyLinear(2*action_dim, device=device),
        NormalParamExtractor(), # 뭐하는 애지?
    )
    value_net = nn.Sequential(
        nn.LazyLinear(state_dim, device=device),
        nn.Tanh(),
        nn.LazyLinear(state_dim, device=device),
        nn.Tanh(),
        nn.LazyLinear(1, device=device),
    )
    
    policy_module = TensorDictModule(
        actor_net, in_keys=["observation"], out_keys=["loc", "scale"]
    )
    # ???? 뭔 코드야
    policy_module = ProbabilisticActor(
        module=policy_module,
        spec=env.action_spec,
        in_keys=["loc", "scale"],
        distribution_class=TanhNormal,
        distribution_kwargs={
            "min": env.action_spec.space.low,
            "max": env.action_spec.space.high,
        },
        return_log_prob=True,
    )
    
    value_module = ValueOperator(
        module=value_net,
        in_keys=["observation"],
    )
    
    # Data collector
    collector = SyncDataCollector(
        env,
        policy_module,
        frames_per_batch=frames_per_batch,
        total_frames=total_frames,
        split_trajs=False,
        device=device,
    )
    
    # Replay buffer
    replay_buffer = ReplayBuffer(
        storage=LazyTensorStorage(max_size=frames_per_batch),
        sampler=SamplerWithoutReplacement(),
    )
    
    # loss function
    advantage_module = GAE(
        gamma=gamma, lmbda=lmbda, value_network=value_module, average_gae=True
    )
    
    loss_module = ClipPPOLoss(
        actor_network=policy_module,
        critic_network=value_module,
        clip_epsilon=clip_epsilon,
        entropy_bonus=bool(entropy_eps),
        entropy_coeff=entropy_eps,
        critic_coeff=1.0,
        loss_critic_type="smooth_l1",
    )
    
    optim = torch.optim.Adam(loss_module.parameters(), lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, total_frames // frames_per_batch, 0.0
    )
    
    # Training loop
    logs = defaultdict(list)
    pbar = tqdm(total=total_frames)
    eval_str = ""
    
    for i, tensordict_data in enumerate(collector):
        for _ in range(num_epochs):
            advantage_module(tensordict_data)
            data_view = tensordict_data.reshape(-1)
            replay_buffer.extend(data_view.cpu())
            
            n_iter = frames_per_batch // sub_batch_size
            for _ in range(n_iter):
                subdata = replay_buffer.sample(sub_batch_size)
                loss_vals = loss_module(subdata.to(device))
                loss_value = (
                    loss_vals["loss_objective"]
                    + loss_vals["loss_critic"]
                    + loss_vals["loss_entropy"]
                )
                
                loss_value.backward()
                # max_grad_norm이 뭔지???
                torch.nn.utils.clip_grad_norm_(loss_module.parameters(), max_grad_norm)
                optim.step()
                optim.zero_grad()
    
        logs["reward"].append(tensordict_data["next", "reward"].mean().item())
        pbar.update(tensordict_data.numel()) # numel?
        cum_reward_str = (
            f"average reward={logs['reward'][-1]: 4.4f} (init={logs['reward'][0]: 4.4f})"
        )
        
        logs["step_count"].append(tensordict_data["step_count"].max().item())
        stepcount_str = f"step count (max): {logs['step_count'][-1]}"
        logs["lr"].append(optim.param_groups[0]["lr"])
        lr_str = f"lr policy: {logs['lr'][-1]: 4.4f}"
        # batch 10 마다 policy 평가
        if i % 10 == 0:
            with set_exploration_type(ExplorationType.MEAN), torch.no_grad():
                eval_rollout = env.rollout(1000, policy_module)
                logs["eval reward"].append(eval_rollout["next", "reward"].mean().item())
                logs["eval reward (sum)"].append(
                    eval_rollout["next", "reward"].sum().item()
                )
                logs["eval step_count"].append(eval_rollout["step_count"].max().item())
                eval_str = (
                    f"eval cumulative reward: {logs['eval reward (sum)'][-1]: 4.4f} "
                    f"(init: {logs['eval reward (sum)'][0]: 4.4f}), "
                    f"eval step-count: {logs['eval step_count'][-1]}"
                )
                del eval_rollout
        pbar.set_description(", ".join([eval_str, cum_reward_str, stepcount_str, lr_str]))
        
        scheduler.step()
    
    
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
    if args.train:
        run(is_training=True, model=args.model, log=args.log)
    if args.test:
        run(is_training=False, model=args.model, log=args.log)  