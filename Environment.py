import gymnasium as gym
from gymnasium import spaces
import numpy as np


class WirelessSchedulingEnv(gym.Env):
    """
    Gymnasium Environment for Utility Optimal Wireless Scheduling.
    """
    metadata = {'render_modes': ['console']}

    def __init__(self, n_flows=5, t_slots=1000, alpha=0.01):
        super(WirelessSchedulingEnv, self).__init__()
        
        self.n_flows = n_flows
        self.t_slots = t_slots
        self.alpha = alpha # Exponential Weighted Moving Average (EWMA) factor for throughput
        
        # Action space: Select one of the n flows to schedule
        self.action_space = spaces.Discrete(self.n_flows)
        
        # Observation space: 
        # Array of size (2 * n_flows)
        # [0 : n_flows] -> Current achievable rates (tau)
        # [n_flows : 2*n_flows] -> Running throughputs (theta)
        self.observation_space = spaces.Box(
            low=0.0, high=100.0, shape=(2 * self.n_flows,), dtype=np.float32
        )
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        
        # Initialize throughputs (theta) with a small positive value to avoid log(0) and div/0
        self.thetas = np.ones(self.n_flows, dtype=np.float32) * 1e-3

        # Actual average throughput
        self.thetas_actual = np.zeros(self.n_flows, dtype=np.float32) * 1e-3
        
         # Cumulative achieved rate/data
        self.total_data = np.zeros(
            self.n_flows,
            dtype=np.float32
        )
        
        # Generate initial random achievable rates (tau) based on simulated channel states
        self.taus = self.np_random.uniform(low=1.0, high=20.0, size=(self.n_flows,)).astype(np.float32)
        
        return self._get_obs(), {}

    def _get_obs(self):
        return np.concatenate((self.taus/ 20, self.thetas))

    def step(self, action):
        # 1. Determine rates achieved in this slot based on the chosen action
        achieved_rates = np.zeros(self.n_flows)
        achieved_rates[action] = self.taus[action]
        
        # 2. Update historical throughputs (theta) using EWMA
        old_thetas = self.thetas.copy()
        self.thetas = (1 - self.alpha) * self.thetas + self.alpha * achieved_rates
        
        # 3. Calculate reward: The marginal change in the sum of log utilities
        reward = np.sum(np.log(self.thetas)) - np.sum(np.log(old_thetas))
        
        self.total_data += achieved_rates

        self.current_step += 1
    
        # Actual average throughput up to this slot
        self.thetas_actual = (
            self.total_data / self.current_step
        )
        
        terminated = self.current_step >= self.t_slots
        truncated = False
        
        # 4. Advance state: Simulate new channel conditions/rates for the next time slot
        self.taus = self.np_random.uniform(low=1.0, high=20.0, size=(self.n_flows,)).astype(np.float32)
        
        return self._get_obs(), reward, terminated, truncated, {}


