"""摄像头实时采集 + YOLO 推理引擎（线程安全）"""
import time
import platform
import cv2
import numpy as np
import threading
from typing import Optional, Union, Tuple
from . import IMG_SIZE, IOU_THRESH, DEVICE


_DRAW_COLORS = [(34, 197, 94), (250, 204, 21), (59, 130, 246), (239, 68, 68), (168, 85, 247)]


def draw_boxes(img: np.ndarray, dets: list) -> np.ndarray:
    """用 OpenCV 在图上画框，不依赖 ultralytics plot()"""
    for d in dets:
        b = d["box"]
        color = _DRAW_COLORS[d["class_id"] % len(_DRAW_COLORS)]
        cv2.rectangle(img, (b["xmin"], b["ymin"]), (b["xmax"], b["ymax"]), color, 3)
        label = d["label"]
        text = f"{label} {d['score']:.0%}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img, (b["xmin"], b["ymin"] - th - 8),
                      (b["xmin"] + tw + 8, b["ymin"]), color, -1)
        cv2.putText(img, text, (b["xmin"] + 4, b["ymin"] - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return img


class CameraCapture:
    """线程安全的摄像头捕获引擎，运行在后台 daemon 线程中。

    职责链：capture → YOLO infer → draw_boxes → imencode JPEG → thread-safe buffer
    """

    def __init__(self, model_manager):
        self._manager = model_manager
        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._source: Union[int, str] = 0
        self._confidence = 0.4
        self._skip = 2

        # 线程安全缓冲区
        self._lock = threading.Lock()
        self._latest_jpeg: Optional[bytes] = None
        self._latest_dets: list = []
        self._fps = 0.0
        self._frame_count = 0
        self._frame_h = 0
        self._frame_w = 0

        # 断线重连
        self._reconnect_attempts = 0
        self._max_reconnect = 5

    def start(self, source: Union[int, str] = 0, confidence: float = 0.4,
              skip: int = 2) -> dict:
        """打开摄像头并启动后台采集线程"""
        if self._running:
            return {"success": False, "error": "摄像头已运行"}

        # Windows 下用 DShow 后端避免 10s 阻塞超时
        # Windows: 用 DShow 后端避免 10s 阻塞，失败则试 MSMF
        if platform.system() == "Windows":
            for backend in [cv2.CAP_DSHOW, cv2.CAP_MSMF]:
                cap = cv2.VideoCapture(source, backend)
                if cap.isOpened():
                    break
                cap.release()
                cap = None
        else:
            cap = cv2.VideoCapture(source)
        if not cap or not cap.isOpened():
            hints = []
            if platform.system() == "Windows":
                hints.append("请检查摄像头驱动/Windows隐私设置中是否允许相机访问")
            hints.append("确认摄像头未被其他程序占用(如Zoom/微信)")
            hints.append("尝试其他摄像头来源(如 1, 2)")
            return {"success": False, "error": f"无法打开摄像头: {source}", "hints": hints}

        self._cap = cap
        self._source = source
        self._confidence = confidence
        self._skip = max(1, skip)
        self._running = True
        self._reconnect_attempts = 0

        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        return {"success": True}

    def stop(self) -> dict:
        """停止后台线程并释放摄像头"""
        self._running = False
        if self._thread:
            self._thread.join(timeout=3)
            self._thread = None
        if self._cap:
            self._cap.release()
            self._cap = None
        self._latest_jpeg = None
        self._latest_dets = []
        self._fps = 0.0
        self._frame_count = 0
        self._frame_h = 0
        self._frame_w = 0
        return {"success": True}

    def get_frame(self) -> Optional[Tuple[bytes, list, float]]:
        """线程安全获取最新帧，返回 (jpeg_bytes, dets, fps) 或 None"""
        with self._lock:
            if self._latest_jpeg is None:
                return None
            return (self._latest_jpeg, list(self._latest_dets), self._fps)

    def update_config(self, confidence: float = None, skip: int = None):
        """动态调整检测参数（线程安全）"""
        with self._lock:
            if confidence is not None:
                self._confidence = max(0.05, min(0.95, confidence))
            if skip is not None:
                self._skip = max(1, skip)

    def _safe_get_config(self) -> Tuple[float, int]:
        """线程安全读取配置"""
        with self._lock:
            return (self._confidence, self._skip)

    @property
    def status(self) -> dict:
        with self._lock:
            return {
                "running": self._running,
                "fps": round(self._fps, 1),
                "confidence": self._confidence,
                "skip": self._skip,
                "source": str(self._source),
                "frame_count": self._frame_count,
                "res_w": self._frame_w,
                "res_h": self._frame_h,
            }

    def _capture_loop(self):
        """后台采集主循环（daemon thread）"""
        prev_time = time.perf_counter()
        fps_ema = 0.0
        prev_dets = []
        frame_h, frame_w = 0, 0

        while self._running and self._cap:
            ret, frame = self._cap.read()
            if not ret:
                self._reconnect_attempts += 1
                if self._reconnect_attempts > self._max_reconnect:
                    print(f"[WARN] 摄像头断线重连失败，停止采集")
                    break
                time.sleep(2)
                self._cap.open(self._source)
                continue
            self._reconnect_attempts = 0

            if frame_h == 0:
                frame_h, frame_w = frame.shape[:2]

            confidence, skip = self._safe_get_config()
            self._frame_count += 1

            # 检测或跳帧
            if self._frame_count % skip == 0 or not prev_dets:
                try:
                    results = self._manager.model(
                        frame, conf=confidence, iou=IOU_THRESH,
                        imgsz=IMG_SIZE, device=DEVICE, verbose=False
                    )
                    boxes = results[0].boxes
                    dets = []
                    h, w = frame.shape[:2]
                    class_names = self._manager.class_names
                    if boxes is not None:
                        for box in boxes:
                            cls_id = int(box.cls[0])
                            x1, y1, x2, y2 = map(float, box.xyxyn[0])
                            dets.append({
                                "label": class_names[cls_id] if cls_id < len(class_names) else f"cls_{cls_id}",
                                "class_id": cls_id,
                                "score": float(box.conf[0]),
                                "box": {"xmin": int(x1 * w), "ymin": int(y1 * h),
                                        "xmax": int(x2 * w), "ymax": int(y2 * h)}
                            })
                    prev_dets = dets
                except Exception as e:
                    print(f"[WARN] YOLO 推理异常: {e}")
                    dets = prev_dets if prev_dets else []
            else:
                dets = prev_dets

            # 画框
            draw_boxes(frame, dets)

            # FPS 计算
            now = time.perf_counter()
            dt = now - prev_time
            if dt > 0:
                fps_ema = 0.9 * fps_ema + 0.1 * (1.0 / dt)
            prev_time = now

            # FPS 文字叠加在画面右上角（黑色底条，减少与检测框重叠）
            fps_text = f"FPS: {fps_ema:.1f}"
            (fw, fh), _ = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            px, py = frame.shape[1] - fw - 14, 10
            cv2.rectangle(frame, (px - 4, py - 2), (px + fw + 4, py + fh + 6), (0, 0, 0), -1)
            cv2.putText(frame, fps_text, (px, py + fh), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # JPEG 编码
            _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            with self._lock:
                self._latest_jpeg = buf.tobytes()
                self._latest_dets = dets
                self._fps = fps_ema
                self._frame_h = frame_h
                self._frame_w = frame_w

        self._running = False
