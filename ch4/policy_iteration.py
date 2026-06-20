import numpy as np

# from gpi import GPIDriver
from ch4.policy import Policy

class PolicyIterationDriver:

    def __init__(self, mdp, policy: Policy, vs_init=None):
        self.mdp = mdp
        self.states = mdp.states
        self.n_states = len(self.states)

        self.policy = policy
        
        if vs_init is not None and len(vs_init)==self.n_states:
            self.vs = vs_init
        else:
            self.vs = {state: np.random.random() for state in self.states}


    ### Policy evaluation ###
    
    def policy_evaluation(self, v_init=None, max_it=1000, tol=1e-4):
        if v_init is not None and len(v_init)==self.n_states:
            vs = v_init
        else:
            vs = self.vs

        epsilon = 1.0 #np.ones(self.n_states, dtype=float)
        i = 0
        while epsilon>tol and i<max_it:
            new_vs = self.backup_all(vs)
            epsilon = np.max([np.abs(new_vs[s] - vs[s]) for s in self.states])
            vs = new_vs
            i += 1
        self.vs = vs

    # policy evaluation (full) backup - all states
    def backup_all(self, vs):
        new_vs = self.mdp.v_bsc_rhs(self.policy.policy, vs)
        return new_vs
    
    # policy evaluation (full) backup - single state or list of states
    def backup_s(self, vs, s):
        # s: some list of states
        new_vs = self.mdp.v_update_s(self.policy.policy, vs, s)
        return new_vs


    ### Policy improvement ###

    # Deterministic greedy policy improvement step
    def greedy_policy_improvement(self):
        new_policy = {}
        for s in self.states:
            new_policy_s = {} #np.zeros(len(self.mdp.actions_s[s]), dtype=float)
            for a in self.mdp.actions_s[s]:
                new_policy_s[a] = self.mdp.q_sa(self.vs, s, a)
            # greedy policy improvement
            best_a = max(new_policy_s, key=new_policy_s.get)
            new_policy_s = {a: 0.0 for a in self.mdp.actions_s[s]}
            new_policy_s[best_a] = 1.0
            new_policy[s] = new_policy_s
        self.policy.policy = new_policy

    
    ### Policy iteration step ###

    def policy_iteration_step(self, v_init=None, max_it=1000, tol=1e-4):
        self.policy_evaluation(v_init=v_init, max_it=max_it, tol=tol)
        self.greedy_policy_improvement()

    
    ### Policy iteration loop ###

    def run(self, n_it=10, v_init=None, max_it=1000, tol=1e-4, callbacks=None):
        self._log = {}
        for i in range(n_it):
            print(f"Policy iteration step {i}")
            self.policy_iteration_step(v_init=v_init, max_it=max_it, tol=tol)
            if callbacks is not None:
                for callback in callbacks:
                    callback(i, self._log)
        
        out = self._log
        return out




    
