import heapq
from collections import defaultdict, deque
from typing import Deque, Dict, List, Tuple
from DoublyLinkedList import DoublyLinkedList, Node
from collections import defaultdict
from util import belady_get_vpn_list, get_vpn_list
import math
import yaml
import matplotlib
import matplotlib.pyplot as plt

class BeladyAlgorithm():
    def __init__(self, hyperparam):
        with open('param.yml', 'r') as file:
            params = yaml.safe_load(file)
            hyperparams = params[hyperparam]
            
            self.vpn_future_position: Dict[str, Deque[int]] = defaultdict(deque)
            self.bc = hyperparams['trace_path1']
            self.bfs = hyperparams['trace_path2']
            self.cc = hyperparams['trace_path3']
            self.sssp = hyperparams['trace_path4']
            self.astar = hyperparams['trace_path5']
            self.pr = hyperparams['trace_path6']
            self.trace_list = [self.bc, self.bfs, self.cc, self.sssp, \
                               self.astar, self.pr]
            self.hit_ratio_list = defaultdict(list)
            
    
    def run(self):
        for trace in self.trace_list:
            ratio_list = [0.02, 0.04, 0.08, 0.16]
            ratio_list = [0.4, 0.9]
            access_seq = belady_get_vpn_list(trace)[:2000000]
            unique_set = set(access_seq)
            
            # capacity = 100
            for ratio in ratio_list:
                capacity = len(unique_set) * ratio
                # print("belady capacity: ", capacity)
                cache = set()
                heap: List[Tuple[int, str]] = []
                
                hit = 0.0
                miss = 0.0
                
                for idx, vpn in enumerate(access_seq):
                    self.vpn_future_position[vpn].append(idx)
                
                for idx, vpn in enumerate(access_seq):
                    dq = self.vpn_future_position[vpn]
                    if dq and dq[0] == idx:
                        dq.popleft()
                        
                    if vpn in cache:
                        hit += 1
                    
                    else:
                        miss += 1
                        if len(cache) < capacity:
                            cache.add(vpn)
                        else:
                            while True:
                                if not heap:
                                    victim = next(iter(cache))
                                    cache.remove(victim)
                                    break
                                neg_next, candidate = heapq.heappop(heap)
                                
                                if candidate in cache:
                                    cache.remove(candidate)
                                    break
                        cache.add(vpn)
                    
                    next_use = self.vpn_future_position[vpn][0] if self.vpn_future_position[vpn] else math.inf
                    
                    if next_use != math.inf:
                        heapq.heappush(heap, (-next_use, vpn))
                    else:
                        heapq.heappush(heap, (-(10**20), vpn))
                
                hit_ratio = hit/(hit+miss) if (hit+miss) > 0 else 0.0
                self.hit_ratio_list[trace].append(round(hit_ratio, 2))
            # print(f"workload: {trace}")
            # print(f"belady hit ratio: {hit_ratio:.2f} ")
        
        print(f"belady hit ratio list: {self.hit_ratio_list}")


class LRUAlgorithm():
    def __init__(self, hyperparam):
        with open('param.yml', 'r') as file:
            params = yaml.safe_load(file)
            hyperparams = params[hyperparam]
            
            self.bc = hyperparams['trace_path1']
            self.bfs = hyperparams['trace_path2']
            self.cc = hyperparams['trace_path3']
            self.sssp = hyperparams['trace_path4']
            self.astar = hyperparams['trace_path5']
            self.pr = hyperparams['trace_path6']
            self.trace_list = [self.bc, self.bfs, self.cc, self.sssp, \
                               self.astar, self.pr]
            self.hit_ratio_list = defaultdict(list)


    def run(self):
        for trace in self.trace_list:
            access_seq = get_vpn_list(trace)[:2000000]
            unique_set = set(access_seq)
            seq_len = len(unique_set)
            
            # capacity = 100
            ratio_list = [0.02, 0.04, 0.08, 0.16]
            ratio_list = [0.4, 0.9]
            for ratio in ratio_list:
                capacity = seq_len * ratio
                # print("lru capacity: ", capacity)
                cache = DoublyLinkedList(capacity)
                hit = 0
                miss = 0
                for vpn in access_seq:
                    idx = cache.search(vpn)
                    if idx is not None:
                        entry = cache.pop(idx)
                        cache.insert(entry)
                        hit += 1
                    else:
                        miss += 1
                        new_entry = Node(vpn)
                        if cache.len < capacity:
                            cache.insert(new_entry)
                        else:
                            victim = cache.pop(cache.len-1)
                            cache.insert(new_entry)
                
                            
                hit_ratio = hit/(hit+miss) if (hit+miss) > 0 else 0.0
                self.hit_ratio_list[trace].append(round(hit_ratio, 2))
                # print(f"workload: {trace}")
                # print(f"lru hit ratio: {hit_ratio:.3f}")
        
        print(f"lru hit ratio list: {self.hit_ratio_list}")
    
    
if __name__=='__main__':
    belady = BeladyAlgorithm(hyperparam='belady')
    belady.run()
    
    lru = LRUAlgorithm(hyperparam='lru')
    lru.run()