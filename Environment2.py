import gymnasium as gym
from gymnasium import spaces
import numpy as np


class WirelessSchedulingDynEnv(gym.Env):
    """
    Wireless scheduling with dynamic traffic.

    Each flow has:
        Q_i(t)  : queue/backlog
        A_i(t)  : traffic arrival rate
        tau_i(t): wireless achievable rate

    At every slot:
        1. Traffic arrives
        2. Scheduler selects one flow
        3. Selected flow transmits
        4. Queue is updated
        5. Wireless and traffic conditions change
    """

    metadata = {"render_modes": ["console"]}

    def __init__(
        self,
        n_flows=5,
        t_slots=1000,
        alpha=0.01,
        rate_min=1.0,
        rate_max=20.0,
        arrival_min=1.0,
        arrival_max=10.0,
    ):
        super().__init__()

        self.n_flows = n_flows
        self.t_slots = t_slots
        self.alpha = alpha

        # Wireless rate range
        self.rate_min = rate_min
        self.rate_max = rate_max

        # Traffic arrival range
        self.arrival_min = arrival_min
        self.arrival_max = arrival_max

        # ------------------------------------------------
        # Action
        # ------------------------------------------------

        # Select one flow
        self.action_space = spaces.Discrete(
            self.n_flows
        )

        # ------------------------------------------------
        # Observation
        # ------------------------------------------------

        # For each flow:
        #
        # tau       -> achievable wireless rate
        # theta     -> historical throughput
        # queue     -> current backlog
        # arrival   -> current traffic arrival rate
        #
        # Total = 4 * N

        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(4 * self.n_flows,),
            dtype=np.float32,
        )

    # ====================================================
    # RESET
    # ====================================================

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self.current_step = 0

        # ------------------------------------------------
        # Historical EWMA throughput
        # ------------------------------------------------

        self.thetas = (
            np.ones(
                self.n_flows,
                dtype=np.float32
            ) * 1e-3
        )

        # ------------------------------------------------
        # Actual cumulative transmitted data
        # ------------------------------------------------

        self.total_data = np.zeros(
            self.n_flows,
            dtype=np.float32
        )

        # ------------------------------------------------
        # Actual average throughput
        # ------------------------------------------------

        self.thetas_actual = np.zeros(
            self.n_flows,
            dtype=np.float32
        )

        # ------------------------------------------------
        # Initial queues
        # ------------------------------------------------

        self.queues = np.zeros(
            self.n_flows,
            dtype=np.float32
        )

        # ------------------------------------------------
        # Initial traffic arrivals
        # ------------------------------------------------

        self.arrivals = self.np_random.uniform(
            low=self.arrival_min,
            high=self.arrival_max,
            size=self.n_flows,
        ).astype(np.float32)

        # ------------------------------------------------
        # Initial wireless rates
        # ------------------------------------------------

        self.taus = self.np_random.uniform(
            low=self.rate_min,
            high=self.rate_max,
            size=self.n_flows,
        ).astype(np.float32)

        return self._get_obs(), {}

    # ====================================================
    # OBSERVATION
    # ====================================================

    def _get_obs(self):

        # Normalize all quantities

        tau_norm = (
            self.taus / self.rate_max
        )

        theta_norm = (
            self.thetas / self.rate_max
        )

        # Queue normalization
        #
        # Choose a scale sufficiently large for
        # expected queues.
        #
        queue_norm = (
            self.queues / 100.0
        )

        queue_norm = np.clip(
            queue_norm,
            0.0,
            1.0
        )

        arrival_norm = (
            self.arrivals / self.arrival_max
        )

        obs = np.concatenate(
            (
                tau_norm,
                theta_norm,
                queue_norm,
                arrival_norm,
            )
        )

        return obs.astype(np.float32)

    # ====================================================
    # STEP
    # ====================================================

    def step(self, action):

        # =================================================
        # 1. Traffic arrives
        # =================================================

        self.queues += self.arrivals

        # =================================================
        # 2. Schedule one flow
        # =================================================

        achieved_rates = np.zeros(
            self.n_flows,
            dtype=np.float32
        )

        # =================================================
        # 3. Determine actual transmission
        # =================================================

        # Only the selected flow can transmit
        #
        # But it cannot transmit more than its queue.

        transmitted = min(
            self.queues[action],
            self.taus[action]
        )

        achieved_rates[action] = transmitted

        # =================================================
        # 4. Update queue
        # =================================================

        self.queues[action] -= transmitted

        # =================================================
        # 5. Update EWMA throughput
        # =================================================

        old_thetas = self.thetas.copy()

        self.thetas = (
            (1 - self.alpha) * self.thetas
            + self.alpha * achieved_rates
        )

        # =================================================
        # 6. Update actual throughput
        # =================================================

        self.total_data += achieved_rates

        self.current_step += 1

        self.thetas_actual = (
            self.total_data
            / self.current_step
        )

        # =================================================
        # 7. Reward
        # =================================================

        reward = (
            np.sum(np.log(self.thetas))
            - np.sum(np.log(old_thetas))
        )

        # =================================================
        # 8. Time-varying traffic
        # =================================================

        self.arrivals = self.np_random.uniform(
            low=self.arrival_min,
            high=self.arrival_max,
            size=self.n_flows,
        ).astype(np.float32)

        # =================================================
        # 9. Time-varying wireless channel
        # =================================================

        self.taus = self.np_random.uniform(
            low=self.rate_min,
            high=self.rate_max,
            size=self.n_flows,
        ).astype(np.float32)

        # =================================================
        # 10. Termination
        # =================================================

        terminated = (
            self.current_step >= self.t_slots
        )

        truncated = False

        return (
            self._get_obs(),
            float(reward),
            terminated,
            truncated,
            {}
        )

    # ====================================================
    # METRICS
    # ====================================================

    def get_utility(self):

        theta = np.maximum(
            self.thetas_actual,
            1e-12
        )

        return float(
            np.sum(np.log(theta))
        )

    def get_aggregate_throughput(self):

        return float(
            np.sum(self.thetas_actual)
        )

    def get_jain_fairness(self):

        theta = self.thetas_actual

        numerator = np.sum(theta) ** 2

        denominator = (
            self.n_flows
            * np.sum(theta ** 2)
        )

        if denominator == 0:
            return 0.0

        return float(
            numerator / denominator
        )