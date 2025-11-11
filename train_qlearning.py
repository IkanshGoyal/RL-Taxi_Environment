
"""
train_qlearning_visual.py

This script trains a tabular Q-learning agent on the custom TaxiEnv
with live visualization of the agent learning.

Usage:
    python train_qlearning.py --episodes 2000 --render_train

Requirements:
    numpy, matplotlib, pygame
"""

import numpy as np
import pickle
import matplotlib.pyplot as plt
import random
import argparse
from taxi_env import TaxiEnv
import os
import time

def train_qlearning(env, episodes=2000, alpha=0.1, gamma=0.99,
                    epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.995,
                    max_steps=200, save_path="qtable7x7.pkl", plot_path="rewards7x7.png",
                    render_train=False):
    n_states = env.observation_space
    n_actions = env.action_space
    Q = np.zeros((n_states, n_actions), dtype=float)
    rewards_per_episode = []

    for ep in range(1, episodes+1):
        state = env.reset()
        total_reward = 0
        done = False

        for step in range(max_steps):
            # ε-greedy
            if random.random() < epsilon:
                action = random.randint(0, n_actions-1)
            else:
                action = int(np.argmax(Q[state]))

            next_state, reward, done, _ = env.step(action)

            # Q-learning update
            Q[state, action] += alpha * (reward + gamma * np.max(Q[next_state]) - Q[state, action])
            state = next_state
            total_reward += reward

            # Render live during training
            if render_train:
                env.render()
                #time.sleep(0.05)  # adjust speed (lower = faster)

            if done:
                break

        # Decay epsilon
        if epsilon > epsilon_min:
            epsilon *= epsilon_decay

        rewards_per_episode.append(total_reward)

        if ep % 50 == 0 or ep == 1:
            avg_last = np.mean(rewards_per_episode[-50:])
            print(f"Episode {ep}/{episodes}  avg_reward(last50)={avg_last:.2f}  eps={epsilon:.3f}")

    # Save Q-table
    with open(save_path, "wb") as f:
        pickle.dump(Q, f)

    # Save reward plot
    plt.figure(figsize=(8,4))
    plt.plot(rewards_per_episode)
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title("Q-Learning: Reward per Episode")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(plot_path)
    print(f"Saved Q-table to {save_path} and reward plot to {plot_path}")

    # Evaluate
    evaluate_policy(env, Q, episodes=20, render=True)
    return Q, rewards_per_episode

def evaluate_policy(env, Q, episodes=20, render=True, max_steps=200):
    successes = 0
    steps_list = []

    for ep in range(episodes):
        state = env.reset()
        done = False
        steps = 0
        total_reward = 0

        while not done and steps < max_steps:
            action = int(np.argmax(Q[state]))
            state, reward, done, _ = env.step(action)
            total_reward += reward
            steps += 1

            if render:
                env.render()
                #time.sleep(0.5)

        if done and total_reward > 0:
            successes += 1
        steps_list.append(steps)
        print(f"Eval Episode {ep+1}: steps={steps}, total_reward={total_reward}, done={done}")

    success_rate = successes / episodes
    avg_steps = np.mean(steps_list)
    print(f"Evaluation over {episodes} episodes: success_rate={success_rate:.3f}, avg_steps={avg_steps:.1f}")
    return success_rate, avg_steps

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=10000)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--epsilon", type=float, default=1.0)
    parser.add_argument("--render_train", action="store_true", help="Render taxi learning during training")
    args = parser.parse_args()

    if not os.path.exists("img"):
        raise FileNotFoundError("The 'img' folder containing all images is missing.")

    env = TaxiEnv(render_mode="human" if args.render_train else None)
    Q, rewards = train_qlearning(env, episodes=args.episodes, alpha=args.alpha, gamma=args.gamma,
                                 epsilon=args.epsilon, render_train=args.render_train)
    env.close()

