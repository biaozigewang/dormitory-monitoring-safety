"""
主循环：串联感知→决策→执行→展示
用法：
  1. 先训练：python -m decision.train
  2. 再运行：python main.py [摄像头索引或IP地址]
     例：python main.py 0
         python main.py http://192.168.1.100:8080/video
"""
import sys
import time
import datetime
import cv2
import numpy as np

from perception.vision import VisionDetector
from perception.pose import FallDetector
from perception.audio import AudioDetector
from decision.env import SafetyEnv
from decision.agent import DQNAgent
from execution.alert import AlertExecutor
from display.ui import Display

MODEL_PATH = "models/dqn.pth"


def main():
    source = sys.argv[1] if len(sys.argv) > 1 else "0"
    cap_src = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(cap_src)
    if not cap.isOpened():
        print(f"无法打开摄像头: {source}")
        sys.exit(1)

    vision   = VisionDetector()
    fall_det = FallDetector()
    audio    = AudioDetector()
    env      = SafetyEnv()
    agent    = DQNAgent()
    agent.load(MODEL_PATH)
    executor = AlertExecutor()
    display  = Display()

    prev_level = 0

    print("系统启动，按 q 退出")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 感知层
        vis_result = vision.detect(frame)
        fire_conf  = vis_result["fire_conf"]
        smoke_conf = vis_result["smoke_conf"]
        fall_conf  = fall_det.detect(frame)
        scream_conf = audio.get_conf()
        annotated  = vis_result["annotated"]

        # 决策层
        hour = datetime.datetime.now().hour
        state  = env.build_state(fire_conf, smoke_conf, fall_conf,
                                  scream_conf, hour, prev_level)
        action = agent.act(state)
        prev_level = action

        # 执行层
        executor.execute(action)

        # 展示层
        if action > 0:
            ts = datetime.datetime.now().strftime("%H:%M:%S")
            display.add_log(f"[{ts}] {executor.get_level_name()}")

        display.render(annotated, action,
                       fire_conf, smoke_conf, fall_conf, scream_conf)

        if display.should_quit():
            break

    cap.release()
    display.close()


if __name__ == "__main__":
    main()
