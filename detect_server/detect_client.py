"""HTTP 客户端 — Streamlit 通过此模块调用远端 ModelServer"""
import time
import cv2
import numpy as np
import requests

MODEL_SERVER_URL = "http://127.0.0.1:8765"


class ModelServerError(Exception):
    """模型服务器连接或业务错误"""


class DetectClient:
    """线程安全的模型服务器 HTTP 客户端（连接池复用）"""

    def __init__(self, base_url: str = MODEL_SERVER_URL):
        self.base_url = base_url.rstrip("/")
        self._sess = requests.Session()
        self._last_health = None

    def _get(self, path: str, **kw):
        try:
            r = self._sess.get(f"{self.base_url}{path}", timeout=10, **kw)
            r.raise_for_status()
            return r.json()
        except requests.ConnectionError:
            raise ModelServerError(f"无法连接模型服务器 {self.base_url}")
        except requests.Timeout:
            raise ModelServerError("模型服务器响应超时")
        except requests.HTTPError as e:
            raise ModelServerError(f"HTTP {r.status_code}: {r.text[:200]}")

    def _post(self, path: str, **kw):
        try:
            r = self._sess.post(f"{self.base_url}{path}", timeout=300, **kw)
            r.raise_for_status()
            ct = r.headers.get("content-type", "")
            if "json" in ct:
                return r.json()
            return r.content
        except requests.ConnectionError:
            raise ModelServerError(f"无法连接模型服务器 {self.base_url}")
        except requests.Timeout:
            raise ModelServerError("模型服务器响应超时")
        except requests.HTTPError as e:
            ct = r.headers.get("content-type", "")
            body = r.json() if "json" in ct else {"error": r.text[:200]}
            raise ModelServerError(f"HTTP {r.status_code}: {body}")

    # ── 公共 API ──

    def health(self) -> dict:
        self._last_health = self._get("/health")
        return self._last_health

    def detect(self, img_bytes: bytes, confidence: float) -> dict:
        img = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            h, w = img.shape[:2]
            max_edge = 1920
            if max(h, w) > max_edge:
                scale = max_edge / max(h, w)
                img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            img_bytes = buf.tobytes()
        return self._post(
            "/detect",
            files={"image": ("image.jpg", img_bytes, "image/jpeg")},
            data={"confidence": str(confidence)},
        )

    def switch_model(self, model_id: str) -> dict:
        return self._post("/models/switch", json={"model_id": model_id})

    def list_models(self) -> dict:
        return self._get("/models")

    def current_model_info(self) -> dict:
        return self._get("/models/current")

    # ── 摄像头实时检测 API ──

    def camera_start(self, source: str = "0", confidence: float = 0.4,
                     skip: int = 2) -> dict:
        return self._post("/camera/start", json={
            "source": str(source),
            "confidence": confidence,
            "skip": skip,
        })

    def camera_stop(self) -> dict:
        return self._post("/camera/stop")

    def camera_status(self) -> dict:
        return self._get("/camera/status")

    # ── 视频异步处理 API ──

    def detect_video_start(self, video_bytes: bytes, confidence: float) -> dict:
        return self._post(
            "/detect_video/start",
            files={"video": ("input.mp4", video_bytes, "video/mp4")},
            data={"confidence": str(confidence)},
        )

    def detect_video_progress(self, task_id: str) -> dict:
        return self._get(f"/detect_video/progress/{task_id}")

    def detect_video_result(self, task_id: str) -> bytes:
        try:
            r = self._sess.get(
                f"{self.base_url}/detect_video/result/{task_id}", timeout=300
            )
            r.raise_for_status()
            return r.content
        except requests.ConnectionError:
            raise ModelServerError(f"无法连接模型服务器 {self.base_url}")
        except requests.Timeout:
            raise ModelServerError("模型服务器响应超时")
        except requests.HTTPError as e:
            raise ModelServerError(f"HTTP {r.status_code}: {r.text[:200]}")

    def detect_video_wait(
        self, task_id: str, poll_interval: float = 0.5, callback=None
    ) -> bytes:
        deadline = time.time() + 600
        while time.time() < deadline:
            prog = self.detect_video_progress(task_id)
            if callback:
                callback(prog)
            if prog["status"] == "done":
                return self.detect_video_result(task_id)
            if prog["status"] == "error":
                raise ModelServerError(prog.get("error_msg", "未知错误"))
            time.sleep(poll_interval)
        raise ModelServerError("视频处理超时")

    def health_blocking(self, max_retries: int = 10, delay: float = 1.5) -> dict:
        for i in range(max_retries):
            try:
                return self.health()
            except ModelServerError:
                if i < max_retries - 1:
                    time.sleep(delay)
        raise ModelServerError(f"模型服务器在 {max_retries*delay:.0f}s 内未就绪")
