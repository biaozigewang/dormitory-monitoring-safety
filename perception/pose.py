"""
姿态感知：MediaPipe Tasks API 检测跌倒
判断逻辑：躯干向量与竖直方向夹角 > 50° 且持续 0.5s 以上
"""
import time
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.components.containers import landmark as mp_landmark
import urllib.request
import os

MODEL_PATH = os.path.join(os.path.dirname(__file__), "pose_landmarker.task")
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"

# 关键点索引（与旧版一致）
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_HIP = 23
RIGHT_HIP = 24


def _ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("下载 MediaPipe 姿态模型...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("下载完成")


class FallDetector:
    def __init__(self, angle_thresh=50, duration=0.5):
        _ensure_model()
        base_opts = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
        opts = mp_vision.PoseLandmarkerOptions(
            base_options=base_opts,
            running_mode=mp_vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.5,
        )
        self.landmarker = mp_vision.PoseLandmarker.create_from_options(opts)
        self.angle_thresh = angle_thresh
        self.duration = duration
        self._fall_start: float | None = None

    def detect(self, frame: np.ndarray) -> float:
        rgb = frame[:, :, ::-1].copy()
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect(mp_image)

        if not result.pose_landmarks:
            self._fall_start = None
            return 0.0

        lm = result.pose_landmarks[0]
        shoulder = np.array([
            (lm[LEFT_SHOULDER].x + lm[RIGHT_SHOULDER].x) / 2,
            (lm[LEFT_SHOULDER].y + lm[RIGHT_SHOULDER].y) / 2,
        ])
        hip = np.array([
            (lm[LEFT_HIP].x + lm[RIGHT_HIP].x) / 2,
            (lm[LEFT_HIP].y + lm[RIGHT_HIP].y) / 2,
        ])
        torso = shoulder - hip
        vertical = np.array([0.0, -1.0])
        cos_a = np.dot(torso, vertical) / (np.linalg.norm(torso) + 1e-6)
        angle = np.degrees(np.arccos(np.clip(cos_a, -1, 1)))

        if angle > self.angle_thresh:
            if self._fall_start is None:
                self._fall_start = time.time()
            elapsed = time.time() - self._fall_start
            if elapsed < self.duration:
                return 0.0          # 还没到触发阈值
            # 0.5s→0.3, 3s→0.6, 10s→1.0，持续越久置信度越高
            return float(min(0.3 + (elapsed - self.duration) / 12.0, 1.0))
        else:
            self._fall_start = None
            return 0.0
