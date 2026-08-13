import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import random
from collections import deque
from Environment import WirelessSchedulingEnv

# -----------------------------------------
# 1. Neural Network Architecture
# -----------------------------------------
class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(QNetwork, self).__init__()
        # A simple Multi-Layer Perceptron (MLP)
        self.fc1 = nn.Linear(state_dim, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

# -----------------------------------------
# 2. Experience Replay Buffer
# -----------------------------------------
class ReplayBuffer:
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = map(np.stack, zip(*batch))
        return state, action, reward, next_state, done

    def __len__(self):
        return len(self.buffer)

# -----------------------------------------
# 3. Custom DQN Agent
# -----------------------------------------
class DQNAgent:
    def __init__(self, state_dim, action_dim, lr=1e-4, gamma=0.99):
        self.action_dim = action_dim
        self.gamma = gamma # This is the discount factor (alpha in the document)
        self.device = "cuda"
        
        # We need two networks: The Policy Network (being trained) 
        # and the Target Network (for stable Bellman targets)
        self.policy_net = QNetwork(state_dim, action_dim).to(self.device)
        self.target_net = QNetwork(state_dim, action_dim).to(self.device)
        
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.memory = ReplayBuffer()

    def select_action(self, state, epsilon):
        # Epsilon-greedy action selection
        if random.random() < epsilon:
            return random.randrange(self.action_dim)
        else:
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            with torch.no_grad():
                q_values = self.policy_net(state_tensor.to(self.device))
            return q_values.argmax().item()

    def train_step(self, batch_size):
        if len(self.memory) < batch_size:
            return
        
        # Sample a batch from the replay buffer
        states, actions, rewards, next_states, dones = self.memory.sample(batch_size)
        
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)

        # Current Q-values from the Policy Network
        curr_q = self.policy_net(states).gather(1, actions)
        
        # Expected Q-values from the Target Network (Bellman Equation)
        with torch.no_grad():
            max_next_q = self.target_net(next_states).max(1)[0].unsqueeze(1)
            target_q = rewards + (self.gamma * max_next_q * (1 - dones))

        # Compute Mean Squared Error Loss
        loss = F.mse_loss(curr_q, target_q)
        
        # Optimize the Policy Network
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def update_target_network(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())

# -----------------------------------------
# 4. Training Loop
# -----------------------------------------
def train_custom_dqn(env):
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    agent = DQNAgent(state_dim, action_dim)
    
    episodes = 2000
    batch_size = 64
    epsilon_start = 1.0
    epsilon_end = 0.05
    epsilon_decay = 0.995
    epsilon = epsilon_start
    
    target_update_freq = 10 # Update target network every 10 episodes

    best_utility = -float("inf")
    best_episode = -1

    save_path = "best_dqn_model-dynEnv.pth"

    print("--- Starting Custom PyTorch DQN Training ---")
    for ep in range(episodes):
        state, _ = env.reset()
        done = False
        total_reward = 0
        
        while not done:
            action = agent.select_action(state, epsilon)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # Note: For strict truncation, standard practice is to treat done as False in Bellman updates 
            # if the episode only ended due to a time limit. We pass 'terminated' to the buffer.
            agent.memory.push(state, action, reward, next_state, terminated)
            
            agent.train_step(batch_size)
            
            state = next_state
            total_reward += reward

        
        epsilon = max(epsilon_end, epsilon_decay * epsilon)
        
        if ep % target_update_freq == 0:
            agent.update_target_network()
            
        current_utility = np.sum(np.log(env.thetas_actual))
        if current_utility > best_utility:

            best_utility = current_utility
            best_episode = ep

            torch.save(
                {
                    "episode": ep,
                    "model_state_dict": agent.policy_net.state_dict(),
                    "target_state_dict": agent.target_net.state_dict(),
                    "optimizer_state_dict": agent.optimizer.state_dict(),
                    "utility": current_utility,
                    "epsilon": epsilon,
                },
                save_path
            )

            print(
                f"*** New Best Model | "
                f"Episode: {ep} | "
                f"Utility: {current_utility:.4f} | "
                f"Saved: {save_path}"
            )
            
        if ep % 20 == 0:
            current_utility = np.sum(np.log(env.thetas_actual))
            
            print(f"Episode: {ep:>3} | Epsilon: {epsilon:.2f} | Final Utility: {current_utility:.4f} | Total Reward: {total_reward:.4f}")
            print("-"*200)

    print("Training Complete.")
    return agent

# Assuming WirelessSchedulingEnv is defined in your script:
env = WirelessSchedulingEnv(n_flows=10, t_slots=2000)
trained_agent = train_custom_dqn(env)