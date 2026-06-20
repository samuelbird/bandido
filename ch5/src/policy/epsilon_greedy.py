from ch5.src.policy.policy import Policy
from ch5.src.mdp import FiniteMDP
import random

class EpsilonGreedyPolicy(Policy):
    epsilon: float
    mdp: FiniteMDP
    
    def __init__(self, mdp, epsilon=0.1, init=None):
        super().__init__(mdp.states, mdp.actions_s, init)
        self.mdp = mdp
        self.epsilon = epsilon
    
    # Calculate policy with epsilon greedy action selection
    # from an action value function q_\pi(s,a)
    def epsilon_greedy(self, q_sa):
        policy = {}
        for s in self.mdp.states:
            policy[s] = {}
            actions = self.mdp.actions_s[s]
            best_action = max(actions, key=lambda a: q_sa(s, a))
            for a in actions:
                if a == best_action:
                    policy[s][a] = 1 - self.epsilon + self.epsilon / len(actions)
                else:
                    policy[s][a] = self.epsilon / len(actions)
        return policy
