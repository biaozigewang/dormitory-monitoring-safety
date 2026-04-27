"""
人脸识别模块
- 注册：把舍友照片放到 faces/<姓名>/ 目录下，调用 build_db() 建库
- 识别：detect(frame) 返回画面中每个人的姓名和位置
所有数据只存本地，不上传
"""
import os
import json
import threading
import numpy as np
import cv2

FACES_DIR = os.path.join(os.path.dirname(__file__), "..", "faces")
DB_PATH   = os.path.join(os.path.dirname(__file__), "..", "models", "face_db.json")

# 把 deepface 权重目录指向自定义路径
os.environ["DEEPFACE_HOME"] = r"C:\Users\Lenovo\Desktop\cs"


class FaceRecognizer:
    def __init__(self):
        self._lock = threading.Lock()
        self._db: list[dict] = []   # [{"name": str, "embedding": list}]
        self._app = None
        self._ready = False
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        try:
            from deepface import DeepFace
            self._DeepFace = DeepFace
            # 加载已有特征库
            if os.path.exists(DB_PATH):
                with open(DB_PATH, encoding="utf-8") as f:
                    with self._lock:
                        self._db = json.load(f)
                print(f"人脸库加载完成，共 {len(self._db)} 条记录")
            self._ready = True
        except Exception as e:
            print(f"人脸模块加载失败: {e}")

    def build_db(self):
        """扫描 faces/<姓名>/ 目录，提取特征并保存"""
        if not self._ready:
            print("模型还未加载完成")
            return
        db = []
        for name in os.listdir(FACES_DIR):
            person_dir = os.path.join(FACES_DIR, name)
            if not os.path.isdir(person_dir):
                continue
            for img_file in os.listdir(person_dir):
                img_path = os.path.join(person_dir, img_file)
                try:
                    emb = self._DeepFace.represent(
                        img_path=img_path,
                        model_name="Facenet",
                        enforce_detection=False,
                    )
                    if emb:
                        db.append({"name": name, "embedding": emb[0]["embedding"]})
                        print(f"  注册: {name} <- {img_file}")
                except Exception as e:
                    print(f"  跳过 {img_file}: {e}")
        with self._lock:
            self._db = db
        os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
        with open(DB_PATH, "w", encoding="utf-8") as f:
            json.dump(db, f, ensure_ascii=False)
        print(f"人脸库已保存，共 {len(db)} 条")

    def detect(self, frame: np.ndarray) -> list[dict]:
        """
        返回 [{"name": str, "x1":int,"y1":int,"x2":int,"y2":int, "conf":float}]
        """
        if not self._ready:
            return []
        with self._lock:
            db = list(self._db)
        if not db:
            return []
        try:
            faces = self._DeepFace.represent(
                img_path=frame,
                model_name="Facenet",
                enforce_detection=False,
                detector_backend="opencv",
            )
        except Exception:
            return []

        results = []
        db_embs = np.array([d["embedding"] for d in db])
        db_names = [d["name"] for d in db]

        for face in faces:
            emb = np.array(face["embedding"])
            region = face.get("facial_area", {})
            x1 = region.get("x", 0)
            y1 = region.get("y", 0)
            x2 = x1 + region.get("w", 0)
            y2 = y1 + region.get("h", 0)

            # 余弦相似度
            norms = np.linalg.norm(db_embs, axis=1) * np.linalg.norm(emb)
            sims  = db_embs @ emb / (norms + 1e-6)
            best_idx = int(np.argmax(sims))
            best_sim = float(sims[best_idx])

            name = db_names[best_idx] if best_sim > 0.7 else "陌生人"
            results.append({"name": name, "x1": x1, "y1": y1,
                            "x2": x2, "y2": y2, "conf": best_sim})
        return results
