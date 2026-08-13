import numpy as np
from Environment import WirelessSchedulingEnv
from Environment2 import WirelessSchedulingDynEnv


def run_benchmarks():
    n_flows = 10
    t_slots = 2000
    
    # Initialize Environment
    env = WirelessSchedulingDynEnv(n_flows=n_flows, t_slots=t_slots)
    
    results = {}

    # -----------------------------------------
    # 1. Random Scheduler
    # -----------------------------------------
    env.reset(seed=42)
    done = False
    while not done:
        action = env.action_space.sample()
        _, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
    results['Random'] = np.sum(np.log(env.thetas_actual))

    # -----------------------------------------
    # 2. Round Robin Scheduler
    # -----------------------------------------
    env.reset(seed=42)
    done = False
    step_idx = 0
    while not done:
        action = step_idx % n_flows
        _, _, terminated, truncated, _ = env.step(action)
        step_idx += 1
        done = terminated or truncated
    results['Round Robin'] = np.sum(np.log(env.thetas_actual))

    # -----------------------------------------
    # 3. Proportional Fair Scheduler
    # -----------------------------------------
    obs, _ = env.reset(seed=42)
    done = False
    while not done:
        taus = obs[:n_flows]
        thetas = obs[n_flows:]
        
        # PF logic: max(tau / theta)
        pf_metric = taus / thetas
        action = np.argmax(pf_metric)
        
        obs, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
    results['Proportional Fair'] = np.sum(np.log(env.thetas_actual))

    # -----------------------------------------
    # Output Results
    # -----------------------------------------
    print("=== Total Utility Benchmark (Sum of Log Throughputs) ===")
    for algo, utility in sorted(results.items(), key=lambda item: item[1], reverse=True):
        print(f"{algo:>18}: {utility:.4f}")

if __name__ == "__main__":
    run_benchmarks()