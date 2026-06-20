import numpy as np

class FiniteMDP:


    def __init__(self, states, actions, actions_s, rewards_sa, env_dynamics=None, discount=0.1):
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
        self.discount = discount

        # self.policy = Policy(states, actions_s)

    # RHS of value function Bellman optimality equation, v is an array of size len(states)
    def v_boe_rhs(self, v):
        if self.env_dynamics is None:
            raise ValueError("Environment dynamics not provided. " \
            "Cannot compute Bellman optimality equation RHS." \
            "If not model-free, provide env_dynamics as a dictionary.")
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
    def v_bsc_rhs(self, policy, v):
        if self.env_dynamics is None:
            raise ValueError("Environment dynamics not provided. " \
            "Cannot compute Bellman self-consistency equation RHS." \
            "If not model-free, provide env_dynamics as a dictionary.")
        rhs = {}
        for s in self.states:
            rhs_s = 0
            for a in self.actions_s[s]:
                pi_sa = policy[s][a]
                rhs_sa = 0
                for (sp, r) in self.rewards_sa[s][a]:
                    p = self.env_dynamics[s][a][sp][r]
                    rhs_sa += p * (r + self.discount * v[sp])
                rhs_s += pi_sa * rhs_sa
            rhs[s] = rhs_s
        return rhs
    
    # q_\pi(s,a) from v_\pi(s') and environment dynamics
    def q_sa(self, v, s, a):
        if self.env_dynamics is None:
            raise ValueError("Environment dynamics not provided. Cannot compute q(s,a).")
        q_sa = 0
        for (sp, r) in self.rewards_sa[s][a]:
            p = self.env_dynamics[s][a][sp][r]
            q_sa += p * (r + self.discount * v[sp])
        return q_sa
    
    # State value update of v(s) from self-consistency Bellman equation
    # at a single state s.
    def v_update_s(self, policy, v, s):
        rhs_s = 0
        for a in self.actions_s[s]:
            pi_sa = policy[s][a]
            rhs_sa = 0
            for (sp, r) in self.rewards_sa[s][a]:
                p = self.env_dynamics[s][a][sp][r]
                rhs_sa += p * (r + self.discount * v[sp])
            rhs_s += pi_sa * rhs_sa
        return rhs_s
    
    
