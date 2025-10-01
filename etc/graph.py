from eviction_policy import LRUAlgorithm as lru, BeladyAlgorithm as belady
from util import get_vpn_list, belady_get_vpn_list
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import yaml

def run(hyperparam):
    with open('param.yml', 'r') as file:
        params = yaml.safe_load(file)
        hyperparams = params[hyperparam]
        
        trace_pth = hyperparams['trace_path']
        trace = get_vpn_list(trace_pth)
        
    # x축: 인덱스(시간), y축: vpn 값
    times = list(range(len(trace)))
    vpns = trace

    plt.figure(figsize=(8,4))
    plt.scatter(times, vpns, c="black", s=50)

    plt.xlabel("Time(t)")
    plt.ylabel("lpn")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.show()
        
        
if __name__=='__main__':
    run(hyperparam='lru')