"""
音频感知：YAMNet 检测尖叫/异响 + faster-whisper 关键词识别
- YAMNet：每 0.5s 分析一帧，输出危险音频置信度
- Whisper：每 3s 分析一次，检测到"救命/help/fire"等关键词时拉高置信度
"""
import threading
import collections
import numpy as np
import sounddevice as sd
import tensorflow_hub as hub

SAMPLE_RATE = 16000
CHUNK_SAMPLES = int(SAMPLE_RATE * 0.5)
WHISPER_INTERVAL = 3  # 秒
WHISPER_SAMPLES = SAMPLE_RATE * WHISPER_INTERVAL

DANGER_CLASSES = {22, 427, 494}  # Screaming, Smoke detector, Alarm
DANGER_KEYWORDS = {"救命", "着火", "火", "help", "fire", "emergency"}


class AudioDetector:
    def __init__(self, use_whisper=True):
        print("加载 YAMNet...")
        self.yamnet = hub.load("https://tfhub.dev/google/yamnet/1")
        self.scream_conf = 0.0
        self.keyword_conf = 0.0
        self._lock = threading.Lock()
        self._audio_buf = collections.deque(maxlen=WHISPER_SAMPLES)

        self._yamnet_thread = threading.Thread(target=self._yamnet_loop, daemon=True)
        self._yamnet_thread.start()

        self._whisper = None
        if use_whisper:
            try:
                from faster_whisper import WhisperModel
                print("加载 Whisper 模型...")
                self._whisper = WhisperModel("tiny", device="cpu", compute_type="int8")
                self._whisper_thread = threading.Thread(target=self._whisper_loop, daemon=True)
                self._whisper_thread.start()
                print("Whisper 加载成功")
            except Exception as e:
                print(f"Whisper 加载失败，跳过关键词识别: {e}")

    def _yamnet_loop(self):
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                            blocksize=CHUNK_SAMPLES) as stream:
            while True:
                audio, _ = stream.read(CHUNK_SAMPLES)
                waveform = audio.flatten()
                # 同时填充 whisper 缓冲
                self._audio_buf.extend(waveform.tolist())
                scores, _, _ = self.yamnet(waveform)
                scores = scores.numpy().mean(axis=0)
                danger = float(scores[list(DANGER_CLASSES)].max())
                with self._lock:
                    self.scream_conf = danger

    def _whisper_loop(self):
        import time, tempfile, os, scipy.io.wavfile as wav
        while True:
            time.sleep(WHISPER_INTERVAL)
            buf = list(self._audio_buf)
            if len(buf) < SAMPLE_RATE:
                continue
            audio = np.array(buf, dtype=np.float32)
            # 写临时 wav 文件
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                tmp = f.name
            wav.write(tmp, SAMPLE_RATE, audio)
            try:
                segments, _ = self._whisper.transcribe(tmp, language="zh")
                text = " ".join(s.text for s in segments).lower()
                hit = any(kw in text for kw in DANGER_KEYWORDS)
                with self._lock:
                    self.keyword_conf = 1.0 if hit else 0.0
            except Exception:
                pass
            finally:
                os.unlink(tmp)

    def get_conf(self) -> float:
        with self._lock:
            # 取 YAMNet 和关键词的最大值
            return max(self.scream_conf, self.keyword_conf)
