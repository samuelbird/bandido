import math
import numpy as np
import datetime

from ch4.policy_iteration import PolicyIterationDriver
from ch4.policy import Policy
from ch4.mdp import FiniteMDP


def poisson(n, lam=1):
    return lam**n/math.factorial(n)*np.exp(-lam)

if __name__ == "__main__":

    debug = True
    def debug_print(*args):
        if debug:
            print(*args)

    load_data = True

    max_cars = 10
    max_move = 5
    # expected number of cars leaving and arriving each day at each location - Poisson distributed random variables
    lam1_out = 2
    lam2_out = 2
    lam1_in = 4
    lam2_in = 4
    discount = 0.9

    if load_data:
        data = np.load("ch4/examples/car_rental_data/20260525231108_maxcar10_maxmove5_discount0.9_lam3_4_3_2.npy", allow_pickle=True).item()
        env_dynamics = data['env_dynamics']
        rewards_sa = data['rewards_sa']
        states = data['states']
        actions = data['actions']
        actions_s = data['actions_s']

    else:
        data = {}

        states = [(i, j) for i in range(max_cars + 1) for j in range(max_cars + 1)]
        actions = list(range(-max_move, max_move + 1))
        actions_s = {}
        for s in states:
            i,j = s
            # can't go below zero car
            max_ij = min([max_move, i, max_cars-j])
            max_ji = min([max_move, j, max_cars-i])
            actions_s[s] = list(range(-max_ji, max_ij+1))
        

        data['states'] = states
        data['actions'] = actions
        data['actions_s'] = actions_s
        print("States:", len(states))
        # print("Actions per state:", {s: len(a) for s, a in actions_s.items()})
        
        # rewards_sa: dictionary of all possible (state, reward) pairs from a given (state, action) pair.
        # Duplicates will be removed later, but we need to keep them for now to calculate the 
        # probabilities of each (state, reward) pair correctly. Here we separately track each possible 
        # combination of cars leaving and arriving at each location, which determines the next state and reward,
        # but multiple combinations can lead to the same in principle. 
        print("Calculating rewards_sa...")
        rewards_sa = {}
        for s in states:
            debug_print("Calculating rewards_sa for state:", s)
            i,j = s
            rewards_sa[s] = {}
            for a in actions_s[s]:
                rewards_sa[s][a] = []
                sp = (i-a, j+a)
                n1, n2 = sp
                for n1_out in range(n1 + 1):
                    n1p = n1 - n1_out
                    for n2_out in range(n2 + 1):
                        n2p = n2 - n2_out
                        # total cars rented out
                        n_out = n1_out + n2_out
                        for n1_in in range(max_cars - n1p + 1):
                            for n2_in in range(max_cars - n2p + 1):
                                p = poisson(n1_out, lam1_out) * poisson(n2_out, lam2_out) * poisson(n1_in, lam1_in) * poisson(n2_in, lam2_in)
                                i_next = min(max(n1p + n1_in, 0), max_cars)
                                j_next = min(max(n2p + n2_in, 0), max_cars)
                                # reward is $10 per car rented out, minus $2 per car moved between locations
                                r = 10 * n_out - 2 * abs(a)
                                rewards_sa[s][a].append(((i_next, j_next), r))

        print("Calculating env_dynamics...")

        # environment dynamics, p(s', r| s, a)
        env_dynamics = {}
        for s in states:
            debug_print("Calculating env_dynamics for state:", s)
            env_dynamics[s] = {}
            for a in actions_s[s]:
                env_dynamics[s][a] = {}
                for (sp, r) in rewards_sa[s][a]:
                    if sp not in env_dynamics[s][a]:
                        env_dynamics[s][a][sp] = {}
                    env_dynamics[s][a][sp][r] = 0
                    for (sp2, r2) in rewards_sa[s][a]:
                        if sp2 == sp and r2 == r:
                            p = poisson(sp[0], lam1_out) * poisson(sp[1], lam2_out) * poisson(sp[0], lam1_in) * poisson(sp[1], lam2_in)
                            env_dynamics[s][a][sp][r] += p
        
        data['env_dynamics'] = env_dynamics

        # remove duplicates in rewards_sa
        for s in states:
            for a in actions_s[s]:
                rewards_sa[s][a] = list(set(rewards_sa[s][a]))

        data['rewards_sa'] = rewards_sa

        timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        np.save(f"ch4/examples/car_rental_data/{timestamp}_maxcar{max_cars}_maxmove{max_move}_discount{discount}_lam{lam1_out}_{lam2_out}_{lam1_in}_{lam2_in}.npy", data)


    print("Initializing policy and MDP...")
    # initial policy: always move 0 cars
    init_policy = {}
    for s in states:
        init_policy[s] = np.zeros(len(actions_s[s]), dtype=float)
        init_policy[s][actions_s[s].index(0)] = 1.0
    
    policy = Policy(states, actions_s, init=init_policy)
    mdp = FiniteMDP(states, actions, actions_s, rewards_sa, env_dynamics, discount)
    driver = PolicyIterationDriver(mdp, policy)

    def callback(i, log):
        if 'policy' not in log.keys():
            log['policy'] = []
        if 'vs' not in log.keys():
            log['vs'] = []
        log['policy'].append(driver.policy.policy)
        log['vs'].append(driver.vs)

    nimp = 5
    neval = 1000
    tol = 1e-4
    
    # todo: add tqdm progress bar
    print("Running policy iteration...")
    out = driver.run(n_it=nimp, max_it=neval, tol=tol, callbacks=[callback])

    timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
    np.save(f"ch4/examples/car_rental_data/{timestamp}_maxcar{max_cars}_maxmove{max_move}_discount{discount}_lam{lam1_out}_{lam2_out}_{lam1_in}_{lam2_in}-nimp{nimp}_neval{neval}_tol{tol}.npy", out, allow_pickle=True)


    
    
