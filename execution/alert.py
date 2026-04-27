"""
执行层：四级预警响应
0=静默, 1=低级(黄), 2=高级(橙), 3=紧急(红)
"""
import os
import time
import threading
import logging
from datetime import datetime

LOG_PATH = os.path.join(os.path.dirname(__file__), "..", "logs", "alerts.log")
logging.basicConfig(filename=LOG_PATH, level=logging.INFO,
                    format="%(asctime)s %(message)s")

LEVEL_NAMES = {0: "静默", 1: "低级预警", 2: "高级预警", 3: "紧急警报"}
LEVEL_COLORS_BGR = {
    0: (0, 200, 0),      # 绿
    1: (0, 200, 255),    # 黄
    2: (0, 128, 255),    # 橙
    3: (0, 0, 255),      # 红
}


class AlertExecutor:
    def __init__(self):
        self.current_level = 0
        self._beep_thread: threading.Thread | None = None

    def execute(self, level: int):
        if level == self.current_level:
            return
        self.current_level = level
        logging.info(f"[{LEVEL_NAMES[level]}] level={level}")

        if level >= 3:
            self._start_beep()
        else:
            self._stop_beep()

    def get_overlay_color(self):
        return LEVEL_COLORS_BGR[self.current_level]

    def get_level_name(self):
        return LEVEL_NAMES[self.current_level]

    def _start_beep(self):
        if self._beep_thread and self._beep_thread.is_alive():
            return
        self._beeping = True
        self._beep_thread = threading.Thread(target=self._beep_loop, daemon=True)
        self._beep_thread.start()

    def _stop_beep(self):
        self._beeping = False

    def _beep_loop(self):
        import winsound
        while getattr(self, "_beeping", False):
            winsound.Beep(1000, 500)
            time.sleep(0.6)
