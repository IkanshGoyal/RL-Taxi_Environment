import pickle
import time
from taxi_env import TaxiEnv
import numpy as np

with open("qtable7x7.pkl","rb") as f:
    q_table = pickle.load(f)

env = TaxiEnv(render_mode="human")

for ep in range(5):
    state = env.reset()
    done = False
    steps = 0
    max_steps = 200

    while not done and steps < max_steps:
        mask = env.action_mask(state)
        valid_actions = [a for a in range(len(mask)) if mask[a]==1]
        action = max(valid_actions, key=lambda a: q_table[state][a])

        print(f"State: {state}, Action: {action}")

        state, reward, done, info = env.step(action)
        steps += 1
        time.sleep(0.2)

    print(f"Episode {ep+1}: steps={steps}, total_reward={reward}")

env.close()