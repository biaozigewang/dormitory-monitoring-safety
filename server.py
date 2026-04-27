"""
一体化服务：检测 + WebSocket 推送 + H5页面
手机浏览器访问 http://<笔记本IP>:8000 即可
运行：python server.py [摄像头索引]
"""
import asyncio
import json
import datetime
import threading
import sys
import os
from contextlib import asynccontextmanager

import uvicorn
import cv2
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse

sys.path.insert(0, os.path.dirname(__file__))

_alert_state = {
    "level": 0, "level_name": "安全",
    "fire": 0.0, "smoke": 0.0, "fall": 0.0, "scream": 0.0,
    "timestamp": "--:--:--",
}
_clients: set[WebSocket] = set()
_clients_lock = asyncio.Lock()
_logs = []
_loop = None
_latest_frame: bytes = b""   # MJPEG 最新帧（JPEG bytes）
_frame_lock = threading.Lock()


async def _broadcast(data: dict):
    msg = json.dumps(data, ensure_ascii=False)
    dead = set()
    async with _clients_lock:
        for ws in _clients:
            try:
                await ws.send_text(msg)
            except Exception:
                dead.add(ws)
        _clients.difference_update(dead)


def push_state(level: int, fire: float, smoke: float, fall: float,
               scream: float, fall_who: str = ""):
    global _logs
    names = {0: "安全", 1: "低级预警", 2: "高级预警", 3: "紧急警报"}
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    _alert_state.update({
        "level": level, "level_name": names[level],
        "fire": round(fire, 3), "smoke": round(smoke, 3),
        "fall": round(fall, 3), "scream": round(scream, 3),
        "fall_who": fall_who,
        "timestamp": ts,
    })
    if level > 0:
        _logs.insert(0, {**_alert_state})
        _logs = _logs[:50]
    if _loop:
        asyncio.run_coroutine_threadsafe(_broadcast(_alert_state.copy()), _loop)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _loop
    _loop = asyncio.get_event_loop()
    # 先启动摄像头采集线程（立即有画面）
    t_cam = threading.Thread(target=_camera_loop, daemon=True)
    t_cam.start()
    # 再启动检测线程（慢慢加载模型）
    t_det = threading.Thread(target=_run_detection, daemon=True)
    t_det.start()
    yield


app = FastAPI(lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTMLResponse(open(
        os.path.join(os.path.dirname(__file__), "h5", "index.html"),
        encoding="utf-8"
    ).read())


@app.get("/video")
def video_feed():
    def gen():
        import time, numpy as np
        while True:
            with _frame_lock:
                frame = _latest_frame
            if not frame:
                # 检测线程还没启动，输出黑屏占位帧
                blank = np.zeros((480, 640, 3), dtype=np.uint8)
                _, buf = cv2.imencode(".jpg", blank)
                frame = buf.tobytes()
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                   + frame + b"\r\n")
            time.sleep(0.05)
    return StreamingResponse(gen(),
                             media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/state")
async def get_state():
    return _alert_state


@app.get("/logs")
async def get_logs():
    return _logs


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    async with _clients_lock:
        _clients.add(ws)
    await ws.send_text(json.dumps(_alert_state, ensure_ascii=False))
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        async with _clients_lock:
            _clients.discard(ws)


def _camera_loop():
    """独立采集线程：立即启动，不等模型加载"""
    global _latest_frame
    import time
    source = sys.argv[1] if len(sys.argv) > 1 else "0"
    cap_src = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(cap_src)
    print("摄像头已启动")
    while True:
        ret, frame = cap.read()
        if ret:
            _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
            with _frame_lock:
                _latest_frame = buf.tobytes()
        time.sleep(0.03)


def _run_detection():
    global _latest_frame
    import time
    import datetime as dt
    import cv2 as _cv2
    import numpy as np
    from perception.vision import VisionDetector
    from perception.pose import FallDetector
    from perception.audio import AudioDetector
    from perception.face import FaceRecognizer
    from decision.env import SafetyEnv
    from decision.agent import DQNAgent
    from execution.alert import AlertExecutor

    vision   = VisionDetector()
    fall_det = FallDetector()
    audio    = AudioDetector()
    face_rec = FaceRecognizer()
    env      = SafetyEnv()
    agent    = DQNAgent()
    agent.load("models/dqn.pth")
    executor = AlertExecutor()
    prev_level = 0

    print("检测线程启动")
    while True:
        with _frame_lock:
            raw = _latest_frame
        if not raw:
            time.sleep(0.05)
            continue

        # 解码当前帧
        buf = np.frombuffer(raw, dtype=np.uint8)
        frame = _cv2.imdecode(buf, _cv2.IMREAD_COLOR)
        if frame is None:
            time.sleep(0.05)
            continue

        vis    = vision.detect(frame)
        fire   = vis["fire_conf"]
        smoke  = vis["smoke_conf"]
        fall   = fall_det.detect(frame)
        scream = audio.get_conf()
        faces  = face_rec.detect(frame)
        hour   = dt.datetime.now().hour
        state  = env.build_state(fire, smoke, fall, scream, hour, prev_level)
        action = agent.act(state)
        prev_level = action
        executor.execute(action)

        # 跌倒时附带人名
        fall_who = ""
        if fall > 0.3 and faces:
            fall_who = faces[0]["name"]
        push_state(action, fire, smoke, fall, scream, fall_who)

        # 在标注帧上画人脸框和姓名
        annotated = vis["annotated"]
        for f in faces:
            color = (0, 255, 0) if f["name"] != "陌生人" else (0, 165, 255)
            _cv2.rectangle(annotated, (f["x1"], f["y1"]), (f["x2"], f["y2"]), color, 2)
            _cv2.putText(annotated, f["name"], (f["x1"], f["y1"] - 8),
                         _cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # 把标注帧写回供视频流使用
        annotated = vis["annotated"]
        _, enc = _cv2.imencode(".jpg", annotated, [_cv2.IMWRITE_JPEG_QUALITY, 70])
        with _frame_lock:
            _latest_frame = enc.tobytes()

        time.sleep(0.1)


if __name__ == "__main__":
    print("启动服务，手机浏览器访问 http://<本机IP>:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)
