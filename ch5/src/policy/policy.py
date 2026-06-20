from collections.abc import Sequence

class Policy:
    states: Sequence
    actions_s: dict
    init: dict

    def __init__(self, states, actions_s, init=None):
        self.states = states
        self.actions_s = actions_s
        self.init = init

        self._policy = {}
        for s in self.states:
            self._policy[s] = {a: 0.0 for a in self.actions_s[s]}
        
        
        
    @property
    def policy(self):
        return self._policy
    
    @policy.setter
    def policy(self, new_policy):
        for s in self.states:
            # if new_policy[s].shape != self._policy[s].shape:
            #     raise ValueError(f"Policy for state {s} has incorrect shape. \n"
            #                      f"Expected {self._policy[s].shape}, got {new_policy[s].shape}")
            self._policy[s] = new_policy[s]
    
    def reset(self):
        if self.init is not None:
            self._policy = self.init
        else:
            # randomize
            self._policy = {}
            #TODO: randomize policy in correct shape, use a seed 
            # and init function