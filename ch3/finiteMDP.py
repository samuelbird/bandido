import numpy as np

class FiniteMDP:

    def __init__(self, states, actions, actions_s, rewards_sa, env_dynamics, discount=0.1):
        # List of possible environment states
        self.states = states
        # List of all possible agent actions
        self.actions = actions
        # Dictionary of all possible agent actions from a given state
        self.actions_s = actions_s
        # Dictionary of all possible (state, reward) pairs from a given (state, action) pair
        self.rewards_sa = rewards_sa
        # Environment dynamics, p(s', r| s, a)
        self.env_dynamics = env_dynamics

        # self.policy = Policy(states, actions_s)

    # RHS of value function Bellman optimality equation, v is an array of size len(states)
    def v_boe_rhs(self, v):
        rhs = np.zeros(len(v), dtype=float)
        for s in self.states:
            rhs_s = []
            for a in self.actions_s[s]:
                rhs_sa = 0
                for (sp, r) in self.rewards_sa[s][a]:
                    p = self.env_dynamics[s][a][sp][r]
                    rhs_sa += p * (r + self.discount * v[sp])
                rhs_s.append(rhs_sa)
            rhs[s] = max(rhs_s)
        return rhs
    
    # RHS of value function self-consistency Bellman equation, v is an array of size len(states)
    # def v_bsc_rhs(self, policy, v):
        


class Policy:
    
    def __init__(self, states, actions_s, init=None):
        self.states = states
        self.actions_s = actions_s
        self.init = init

        self._policy = {}
        for s in self.states:
            self._policy[s] = np.zeros(len(self.actions_s[s]), dtype=float)
        
        
        
    @property
    def policy(self):
        return self._policy
    
    @policy.setter
    def policy(self, new_policy):
        for s in self.states:
            if new_policy[s].shape != self._policy[s].shape:
                raise ValueError(f"Policy for state {s} has incorrect shape. \n"
                                 f"Expected {self._policy[s].shape}, got {new_policy[s].shape}")
            self._policy[s] = new_policy[s]
    
    def reset(self):
        if self.init is not None:
            self._policy = self.init
        else:
            # randomize
            self._policy = {}
            #TODO: randomize policy in correct shape, use a seed 
            # and init function



if __name__ == "__main__":
    r_search = 2
    r_wait = 1
    alpha = 0.1
    beta = 0.1
    states = ['high', 'low']
    actions = ['search', 'wait', 'recharge']
    actions_s = {
        'high': ['search', 'wait'], 
        'low': ['search', 'wait', 'recharge']
    }
    rewards_sa = {
        'high': {
            'search': [('high', r_search), ('low', r_search)], 
            'wait': [('high', r_wait)]
            },
        'low': {
            'search': [('low', r_search), ('high', -3)], 
            'wait': [('low', r_wait)], 
            'recharge': [('low', 0)]
            }
    }
    env_dynamics = {
        'high': {
            'search': {
                'high': {r_search: alpha},
                'low': {r_search: 1 - alpha}
                } , 
            'wait': {
                'high': {r_wait: 1.0},
                'low': {r_wait: 0.0}
                }
             },
        'low': {
            'search': {
                'low': {r_search: beta},
                'high': {-3: 1 - beta}
                } , 
            'wait': {
                'low': {r_wait: 1.0},
                'high': {r_wait: 0.0}
                }, 
            'recharge': {
                'low': {0: 1.0},
                'high': {0: 0.0}
                }
            }
    }

    FMDP = FiniteMDP(states, actions, actions_s, rewards_sa, env_dynamics)

    # BOE solver



        
    
