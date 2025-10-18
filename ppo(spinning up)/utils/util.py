import os
import random
import torch

def belady_get_vpn_list(filename):
    vpn_list = []
    with open(filename, 'r') as f:
        next(f)
        for line in f:
            line = line.strip()
            if not line:
                return None
            
            parts = line.split(",")
            if len(parts) >= 2:
                vpn = parts[1].strip()
                vpn_list.append(vpn)
        
    return vpn_list

def get_vpn_list(filename):
    vpn_list = []
    with open(filename, 'r') as f:
        next(f)
        for line in f:
            line = line.strip()
            if not line:
                return None
            
            parts = line.split(",")
            if len(parts) >= 2:
                vpn = parts[1].strip()
                vpn_list.append(int(vpn))
        
    return vpn_list

def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)