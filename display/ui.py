"""
展示层：OpenCV 实时可视化
在检测画面上叠加：预警等级色条、置信度文字、告警记录
"""
import cv2
import numpy as np
from collections import deque

LEVEL_COLORS_BGR = {
    0: (0, 180, 0),
    1: (0, 200, 200),
    2: (0, 128, 255),
    3: (0, 0, 220),
}
LEVEL_NAMES = {0: "SAFE", 1: "LOW", 2: "HIGH", 3: "EMERGENCY"}

MAX_LOG = 5


class Display:
    def __init__(self, window_name="Dormitory Safety"):
        self.window_name = window_name
        self._log: deque[str] = deque(maxlen=MAX_LOG)
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 960, 540)

    def add_log(self, msg: str):
        self._log.appendleft(msg)

    def render(self, frame: np.ndarray, level: int,
               fire: float, smoke: float, fall: float, scream: float):
        h, w = frame.shape[:2]
        color = LEVEL_COLORS_BGR[level]

        # 顶部色条
        cv2.rectangle(frame, (0, 0), (w, 40), color, -1)
        cv2.putText(frame, f"  {LEVEL_NAMES[level]}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

        # 置信度条
        self._draw_bar(frame, "Fire",   fire,   w - 200, 60,  (0, 0, 220))
        self._draw_bar(frame, "Smoke",  smoke,  w - 200, 90,  (128, 128, 128))
        self._draw_bar(frame, "Fall",   fall,   w - 200, 120, (0, 165, 255))
        self._draw_bar(frame, "Scream", scream, w - 200, 150, (255, 0, 255))

        # 告警日志
        for i, msg in enumerate(self._log):
            cv2.putText(frame, msg, (10, h - 20 - i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow(self.window_name, frame)

    def _draw_bar(self, frame, label, value, x, y, color):
        bar_w = int(value * 150)
        cv2.rectangle(frame, (x, y - 12), (x + 150, y + 2), (50, 50, 50), -1)
        if bar_w > 0:
            cv2.rectangle(frame, (x, y - 12), (x + bar_w, y + 2), color, -1)
        cv2.putText(frame, f"{label}:{value:.2f}", (x - 90, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)

    def should_quit(self) -> bool:
        return cv2.waitKey(1) & 0xFF == ord("q")

    def close(self):
        cv2.destroyAllWindows()
