"""
视觉感知：YOLOv8 检测火焰/烟雾 + HSV颜色兜底
- 若 models/fire_best.pt 存在则用专用火焰模型
- 否则用 HSV 颜色特征估算 fire_conf（演示用）
"""
import os
import cv2
import numpy as np
from ultralytics import YOLO

FIRE_CLASSES = {"fire", "flame"}
SMOKE_CLASSES = {"smoke"}

_BASE = os.path.dirname(__file__)
_FIRE_MODEL = os.path.join(_BASE, "..", "models", "fire_best.pt")
_DEFAULT_MODEL = os.path.join(_BASE, "..", "models", "yolov8n.pt")


def _hsv_fire_conf(frame: np.ndarray) -> float:
    """用 HSV 颜色比例估算火焰置信度（红/橙/黄高饱和高亮度区域）"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # 红色区间1: 0-10, 区间2: 160-180
    m1 = cv2.inRange(hsv, (0, 120, 100), (10, 255, 255))
    m2 = cv2.inRange(hsv, (160, 120, 100), (180, 255, 255))
    # 橙黄区间
    m3 = cv2.inRange(hsv, (10, 120, 100), (35, 255, 255))
    fire_mask = cv2.bitwise_or(cv2.bitwise_or(m1, m2), m3)
    ratio = fire_mask.sum() / 255 / (frame.shape[0] * frame.shape[1])
    # 比例映射到置信度，超过5%像素认为有火
    return float(min(ratio / 0.05, 1.0))


def _hsv_smoke_conf(frame: np.ndarray) -> float:
    """用低饱和度灰色区域估算烟雾置信度"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    smoke_mask = cv2.inRange(hsv, (0, 0, 80), (180, 50, 200))
    ratio = smoke_mask.sum() / 255 / (frame.shape[0] * frame.shape[1])
    return float(min(ratio / 0.3, 1.0))


class VisionDetector:
    def __init__(self):
        if os.path.exists(_FIRE_MODEL):
            self.model = YOLO(_FIRE_MODEL)
            self._use_fire_model = True
            print("使用专用火焰检测模型")
        else:
            self.model = YOLO(_DEFAULT_MODEL)
            self._use_fire_model = False
            print("未找到火焰模型，使用 HSV 颜色兜底")

    def detect(self, frame: np.ndarray) -> dict:
        results = self.model(frame, verbose=False)[0]
        annotated = results.plot()

        if self._use_fire_model:
            fire_conf = 0.0
            smoke_conf = 0.0
            for box in results.boxes:
                cls_name = self.model.names[int(box.cls)].lower()
                conf = float(box.conf)
                if cls_name in FIRE_CLASSES:
                    fire_conf = max(fire_conf, conf)
                elif cls_name in SMOKE_CLASSES:
                    smoke_conf = max(smoke_conf, conf)
        else:
            fire_conf = _hsv_fire_conf(frame)
            smoke_conf = _hsv_smoke_conf(frame)

        return {
            "fire_conf": fire_conf,
            "smoke_conf": smoke_conf,
            "annotated": annotated,
        }
