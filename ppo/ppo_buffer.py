class PPOMemory():
    def __init__(self, batch_size:int):
        self.states = []
        self.actions = []
        self.rewards = []
        self.vals = []
        self.logprobs = []
        self.done = []
        
        self.batch_size = batch_size
    
    def generate_batches(self):
        n_states = len(self.states)
        
        pass
    
    def store(self, s, a, r, v, logp):
        self.states.append(s)
        self.actions.append(a)
        self.rewards.append(r)
        self.vals.append(v)
        self.logprobs.append(logp)
    
    def clear(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.vals = []
        self.logprobs = []
        self.done = []
        