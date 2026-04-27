"""
强化学习环境（Gymnasium）
状态：[fire_conf, smoke_conf, fall_conf, scream_conf, hour_sin, hour_cos, prev_level]  7维
动作：0=静默, 1=低级, 2=高级, 3=紧急
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces


class SafetyEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(7,), dtype=np.float32)
        self.action_space = spaces.Discrete(4)
        self._state = np.zeros(7, dtype=np.float32)
        self._step_count = 0
        self._max_steps = 200

    # ---- 供真实系统调用 ----
    def build_state(self, fire: float, smoke: float, fall: float,
                    scream: float, hour: int, prev_level: int) -> np.ndarray:
        h_rad = hour / 24 * 2 * np.pi
        return np.array([fire, smoke, fall, scream,
                         np.sin(h_rad), np.cos(h_rad),
                         prev_level / 3.0], dtype=np.float32)

    # ---- Gymnasium 接口（训练用）----
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._state = self._sample_state()
        self._step_count = 0
        return self._state.copy(), {}

    def step(self, action: int):
        reward = self._compute_reward(self._state, action)
        self._state = self._sample_state()
        self._step_count += 1
        done = self._step_count >= self._max_steps
        return self._state.copy(), reward, done, False, {}

    # ---- 内部方法 ----
    def _sample_state(self) -> np.ndarray:
        """随机生成训练样本，覆盖7种场景"""
        scenario = self.np_random.integers(0, 7)
        if scenario == 0:   # 完全正常
            fire, smoke, fall, scream = (self.np_random.uniform(0, 0.2) for _ in range(4))
        elif scenario == 1: # 火灾
            fire = self.np_random.uniform(0.7, 1.0)
            smoke = self.np_random.uniform(0.5, 1.0)
            fall, scream = self.np_random.uniform(0, 0.3), self.np_random.uniform(0, 0.5)
        elif scenario == 2: # 单独摔倒（刚倒下，fall=0.3~0.5）→ 低级
            fire, smoke = self.np_random.uniform(0, 0.15), self.np_random.uniform(0, 0.15)
            fall = self.np_random.uniform(0.3, 0.5)
            scream = self.np_random.uniform(0, 0.2)
        elif scenario == 3: # 摔倒+尖叫 → 高级
            fire, smoke = self.np_random.uniform(0, 0.15), self.np_random.uniform(0, 0.15)
            fall = self.np_random.uniform(0.3, 0.6)
            scream = self.np_random.uniform(0.6, 1.0)
        elif scenario == 4: # 长时间倒地（fall>0.8）→ 紧急
            fire, smoke = self.np_random.uniform(0, 0.15), self.np_random.uniform(0, 0.15)
            fall = self.np_random.uniform(0.8, 1.0)
            scream = self.np_random.uniform(0, 0.4)
        elif scenario == 5: # 误报边界（红色物体，无烟无声）→ 静默
            fire = self.np_random.uniform(0.4, 0.65)
            smoke, fall, scream = (self.np_random.uniform(0, 0.2) for _ in range(3))
        else:               # 混合低置信度
            fire, smoke, fall, scream = (self.np_random.uniform(0.2, 0.5) for _ in range(4))

        hour = self.np_random.integers(0, 24)
        prev_level = self.np_random.integers(0, 4)
        return self.build_state(fire, smoke, fall, scream, int(hour), int(prev_level))

    def _compute_reward(self, state: np.ndarray, action: int) -> float:
        fire, smoke, fall, scream = state[0], state[1], state[2], state[3]

        # 火灾危险度
        fire_danger = fire * 0.6 + smoke * 0.4

        # 跌倒危险度：fall本身反映持续时间，scream加权
        # fall<0.5 单独摔倒→1级, fall<0.5+scream高→2级, fall>=0.8→3级
        if fall >= 0.8:
            fall_danger = 1.0                        # 长时间倒地 → 紧急
        elif scream >= 0.6:
            fall_danger = 0.6 + fall * 0.2           # 摔倒+尖叫 → 高级
        elif fall >= 0.3:
            fall_danger = 0.25                       # 单独摔倒 → 低级
        else:
            fall_danger = 0.0

        danger = max(fire_danger, fall_danger)
        expected = int(min(danger * 3.99, 3))

        if action == expected:
            return 1.0
        gap = abs(action - expected)
        if action < expected:
            return -1.5 * gap   # 漏报惩罚更重
        return -0.5 * gap       # 误报轻罚
