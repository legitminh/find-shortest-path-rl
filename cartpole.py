

# Run `pip install "gymnasium[classic-control]"` for this example.
import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt

learning_rate = 0.01
gamma = 0.99
num_episodes = 1000
render = True

#policy network
class PolicyNetwork(nn.Module):
    def __init__(self, state_space, action_space):
        super(PolicyNetwork, self).__init__()
        self.fc1 = nn.Linear(state_space, 128)
        self.fc2 = nn.Linear(128, action_space)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return self.softmax(x)

#reinforce algorithm
class REINFORCE:
    def __init__(self, state_space, action_space):
        self.policy_network = PolicyNetwork(state_space, action_space)
        self.optimizer = optim.Adam(self.policy_network.parameters(), lr=learning_rate)
        self.rewards = []
        self.log_probs = []

    def select_action(self, state):
        state = torch.tensor(np.asarray(state, dtype=np.float32).flatten()).unsqueeze(0)
        probs = self.policy_network(state)
        m = torch.distributions.Categorical(probs)
        action = m.sample()
        self.log_probs.append(m.log_prob(action))
        return action.item()

    def update_policy(self):
        discounted_rewards = []
        culmulative_reward = 0
        for reward in reversed(self.rewards):
            culmulative_reward = reward + gamma * culmulative_reward
            discounted_rewards.insert(0, culmulative_reward)
        
        discounted_rewards = torch.tensor(discounted_rewards)
        discounted_rewards = (discounted_rewards - discounted_rewards.mean()) / (discounted_rewards.std() + 1e-9)

        loss=0
        for log_prob, reward in zip(self.log_probs, discounted_rewards):
            loss -= log_prob * reward
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.rewards = []
        self.log_probs = []

#Visualize the training process
def plot_rewards(rewards):
    plt.figure(figsize=(10,5))
    plt.plot(rewards, label='Total Reward per Episode')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.title('Total Reward per Episode')
    plt.show()

#Main training loop
def main():
    env = gym.make('CartPole-v1')
    agent = REINFORCE(env.observation_space.shape[0], env.action_space.n)
    total_rewards = []

    for episode in range(num_episodes):
        state, _ = env.reset()
        episode_reward = 0

        while True:
            if render:
                env.render()
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, info = env.step(action)
            agent.rewards.append(reward)
            episode_reward += reward 
            state = next_state
            if terminated or truncated:
                break
        
        agent.update_policy()
        total_rewards.append(episode_reward)
        if (episode+1) % 50 == 0:
            print(f'Episode {episode+1}, Total Reward: {episode_reward}')
    plot_rewards(total_rewards)
    env.close() 

if __name__ == '__main__':
    main()