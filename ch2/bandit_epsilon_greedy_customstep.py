import numpy as np
from random import randrange
import matplotlib.pyplot as plt

'''
epsilon-greedy algorithm for multi-armed bandit problem 

Objects:
- Agent: chooses actions and updates action value estimates by epsilon-greedy
algorithm and exponential recency-weighted sample averaging, or custom step \alpha(k)
- Bandit: generates (stationary distribution) rewards based on action taken
- Driver: performs learning steps and manages logged variables

Next steps:
* stationary bandits -> non-stationary bandits
* epsilon greedy -> UCB action selection
'''

class Agent:
    def __init__(self, step_fn, n_actions=10, epsilon=0.0, Qinit=None):
        self.epsilon = epsilon
        self.n_actions = n_actions
        if Qinit is None:
            self.Q = np.zeros(n_actions, dtype=float)
        else:
            self.Q = np.array(Qinit, dtype=float)
        self.current_action = 0
        self.action_count = np.zeros(n_actions, dtype=int)
        self.step_fn = step_fn
    
    def choose_action(self):
        if np.random.rand() < self.epsilon:
            action = randrange(self.n_actions)
        else:
            action = np.argmax(self.Q)
        self.current_action = action
        self.action_count[action] += 1
        return action
    
    def update_Q(self, action, R):
        Qk = self.Q[action]
        # self.Q[action] += 1/self.action_count[action] * (R - Qk)
        self.Q[action] += self.step_fn(self.action_count[action]) * (R - Qk)
        return 0
    



class Bandit:
    def __init__(self, n_actions=10):
        self.n_actions = n_actions
        self.exact_q = np.random.normal(size=n_actions)
    
    def generate_reward(self, action):
        mu = self.exact_q[action]
        var = 1.0
        return np.random.normal(loc=mu, scale=var)
    

class Driver:
    def __init__(self, step_fn, n_actions=10, epsilon=0.0, steps=1000, Qinit=None):
        self.agent = Agent(step_fn=step_fn, n_actions=n_actions, epsilon=epsilon, Qinit=Qinit)
        self.bandit = Bandit(n_actions=n_actions)
        self.steps = steps

        # Logging
        self.optimal_action = np.argmax(self.bandit.exact_q)
        self.n_optimal = 0
        self.optimal_ratio = []

    def step(self):
        action = self.agent.choose_action()
        reward = self.bandit.generate_reward(action)
        self.agent.update_Q(action, reward)
    
    def run(self):
        for i in range(self.steps):
            self.step()
            # Logging
            current_action = self.agent.current_action
            if current_action == self.optimal_action:
                self.n_optimal += 1
            self.optimal_ratio.append(self.n_optimal / (i + 1))

# Step functions

def exp_recency_weighted_step(k):
    alpha = 0.1
    return alpha

def custom_step(k):
    return 1/k

if __name__ == "__main__":
    n_runs = 2000
    n_steps = 1000
    n_actions = 10
    Qinit = np.array([5.0], dtype=float).repeat(n_actions)
    for epsilon in [0.0, 0.01, 0.1]:
        print(f"Running with epsilon={epsilon}")
        optimal_ratios = np.zeros(n_steps)
        for i in range(n_runs):
            driver = Driver(step_fn=exp_recency_weighted_step, 
                            n_actions=n_actions, epsilon=epsilon, 
                            steps=n_steps, Qinit=Qinit)
            driver.run()
            optimal_ratios += np.array(driver.optimal_ratio)
        optimal_ratios /= n_runs
        plt.plot(optimal_ratios, label=f"epsilon={epsilon}")
    plt.xlabel("Steps")
    plt.ylabel("Optimal Action Ratio")
    plt.title("Epsilon-Greedy Bandit Performance")
    plt.legend()
    plt.show()
            
            







