"""
Gradio 展示层：实时视频 + 状态面板
运行：python app.py [摄像头索引或IP地址]
"""
import sys
import os
import datetime
import threading
import time
import cv2
import numpy as np
import gradio as gr

sys.path.insert(0, os.path.dirname(__file__))

from perception.vision import VisionDetector
from perception.pose import FallDetector
from perception.audio import AudioDetector
from decision.env import SafetyEnv
from decision.agent import DQNAgent
from execution.alert import AlertExecutor

MODEL_PATH = "models/dqn.pth"

LEVEL_COLORS = {0: "#22c55e", 1: "#eab308", 2: "#f97316", 3: "#ef4444"}
LEVEL_NAMES  = {0: "✅ 安全", 1: "⚠️ 低级预警", 2: "🔶 高级预警", 3: "🚨 紧急警报"}

# 全局状态
_state = {
    "frame": None,
    "level": 0,
    "fire": 0.0,
    "smoke": 0.0,
    "fall": 0.0,
    "scream": 0.0,
    "logs": [],
    "running": False,
}
_lock = threading.Lock()


def _detection_loop(source):
    cap_src = int(source) if str(source).isdigit() else source
    cap = cv2.VideoCapture(cap_src)
    if not cap.isOpened():
        print(f"无法打开摄像头: {source}")
        return

    vision   = VisionDetector()
    fall_det = FallDetector()
    audio    = AudioDetector()
    env      = SafetyEnv()
    agent    = DQNAgent()
    agent.load(MODEL_PATH)
    executor = AlertExecutor()
    prev_level = 0

    print("检测线程启动")
    while _state["running"]:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue

        vis     = vision.detect(frame)
        fire    = vis["fire_conf"]
        smoke   = vis["smoke_conf"]
        fall    = fall_det.detect(frame)
        scream  = audio.get_conf()
        annotated = vis["annotated"]

        hour   = datetime.datetime.now().hour
        state  = env.build_state(fire, smoke, fall, scream, hour, prev_level)
        action = agent.act(state)
        prev_level = action
        executor.execute(action)

        # 在画面上叠加预警色条
        color_bgr = {0:(34,197,94), 1:(8,179,234), 2:(22,128,249), 3:(60,60,239)}[action]
        h, w = annotated.shape[:2]
        cv2.rectangle(annotated, (0, 0), (w, 44), color_bgr, -1)
        cv2.putText(annotated, LEVEL_NAMES[action].replace("✅","").replace("⚠️","")
                    .replace("🔶","").replace("🚨","").strip(),
                    (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)

        # 转 RGB 给 Gradio
        rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

        logs = _state["logs"]
        if action > 0:
            ts = datetime.datetime.now().strftime("%H:%M:%S")
            logs = [f"[{ts}] {LEVEL_NAMES[action]}"] + logs
            logs = logs[:20]

        with _lock:
            _state.update({"frame": rgb, "level": action,
                           "fire": fire, "smoke": smoke,
                           "fall": fall, "scream": scream, "logs": logs})

    cap.release()
    print("检测线程结束")


def _bar_html(label, value, color):
    pct = int(value * 100)
    return f"""
<div style="margin:6px 0">
  <div style="display:flex;justify-content:space-between;font-size:13px;color:#ccc">
    <span>{label}</span><span>{value:.2f}</span>
  </div>
  <div style="background:#374151;border-radius:4px;height:10px">
    <div style="width:{pct}%;background:{color};height:10px;border-radius:4px;transition:width 0.3s"></div>
  </div>
</div>"""


def _build_ui(source="0"):
    with gr.Blocks(
        title="宿舍安全预警系统",
        theme=gr.themes.Base(primary_hue="red"),
        css="""
        body{background:#111827}
        .status-box{border-radius:12px;padding:20px;text-align:center;font-size:22px;font-weight:bold;color:#fff}
        .log-box{background:#1f2937;border-radius:8px;padding:12px;font-size:12px;color:#9ca3af;height:180px;overflow-y:auto}
        """
    ) as demo:
        gr.Markdown("# 🏠 宿舍安全预警系统")
        gr.Markdown("基于多模态感知 + 强化学习决策的实时安全监控")

        with gr.Row():
            # 左：视频
            with gr.Column(scale=3):
                video_out = gr.Image(label="实时监控画面", height=400)

            # 右：状态面板
            with gr.Column(scale=2):
                status_html = gr.HTML()
                conf_html   = gr.HTML()
                log_html    = gr.HTML()

        with gr.Row():
            start_btn = gr.Button("▶ 启动检测", variant="primary")
            stop_btn  = gr.Button("⏹ 停止检测", variant="stop")

        def start(_):
            with _lock:
                _state["running"] = True
                _state["logs"] = []
            t = threading.Thread(target=_detection_loop, args=(source,), daemon=True)
            t.start()
            return gr.update(interactive=False), gr.update(interactive=True)

        def stop(_):
            with _lock:
                _state["running"] = False
            return gr.update(interactive=True), gr.update(interactive=False)

        def refresh():
            with _lock:
                frame  = _state["frame"]
                level  = _state["level"]
                fire   = _state["fire"]
                smoke  = _state["smoke"]
                fall   = _state["fall"]
                scream = _state["scream"]
                logs   = list(_state["logs"])

            # 状态框
            color = LEVEL_COLORS[level]
            s_html = f'<div class="status-box" style="background:{color}">{LEVEL_NAMES[level]}</div>'

            # 置信度条
            c_html = '<div style="padding:8px">'
            c_html += _bar_html("🔥 火焰", fire,   "#ef4444")
            c_html += _bar_html("💨 烟雾", smoke,  "#6b7280")
            c_html += _bar_html("🧍 跌倒", fall,   "#f97316")
            c_html += _bar_html("🔊 异响", scream, "#a855f7")
            c_html += "</div>"

            # 告警日志
            log_items = "".join(f"<div>{l}</div>" for l in logs) or "<div>暂无告警</div>"
            l_html = f'<div class="log-box"><b style="color:#fff">告警记录</b><br>{log_items}</div>'

            return frame, s_html, c_html, l_html

        start_btn.click(start, inputs=start_btn, outputs=[start_btn, stop_btn])
        stop_btn.click(stop,  inputs=stop_btn,  outputs=[start_btn, stop_btn])

        demo.load(None)
        timer = gr.Timer(value=0.1)
        timer.tick(refresh, outputs=[video_out, status_html, conf_html, log_html])

    return demo


if __name__ == "__main__":
    source = sys.argv[1] if len(sys.argv) > 1 else "0"
    demo = _build_ui(source)
    demo.launch(inbrowser=True)
