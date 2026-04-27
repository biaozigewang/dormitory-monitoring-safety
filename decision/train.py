"""
训练脚本：用模拟环境训练 DQN，保存模型到 models/dqn.pth
运行：python -m decision.train
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from decision.env import SafetyEnv
from decision.agent import DQNAgent

EPISODES = 3000
TARGET_SYNC_EVERY = 20
SAVE_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "dqn.pth")


def train():
    env = SafetyEnv()
    agent = DQNAgent()
    best_reward = -float("inf")

    for ep in range(1, EPISODES + 1):
        state, _ = env.reset()
        total_reward = 0.0

        while True:
            action = agent.act(state)
            next_state, reward, done, _, _ = env.step(action)
            agent.remember(state, action, reward, next_state, float(done))
            agent.learn()
            state = next_state
            total_reward += reward
            if done:
                break

        if ep % TARGET_SYNC_EVERY == 0:
            agent.sync_target()

        if total_reward > best_reward:
            best_reward = total_reward
            agent.save(SAVE_PATH)

        if ep % 200 == 0:
            print(f"Episode {ep:4d} | reward={total_reward:7.2f} | "
                  f"eps={agent.epsilon:.3f} | best={best_reward:.2f}")

    print(f"训练完成，模型已保存到 {SAVE_PATH}")


if __name__ == "__main__":
    train()
