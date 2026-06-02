# 摄像头实时检测 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use subagent-driven-development (recommended) or executing-plans to implement this plan task-by-task.

**Goal:** 为 pc_yolo_detector 双进程架构增加摄像头实时 YOLO 检测 — 包括摄像头采集引擎、WebSocket 帧推送、自包含 HTML 组件 UI。

**Architecture:** CameraCapture 线程引擎驱动 cv2.VideoCapture + YOLO 推理；FastAPI WebSocket 推送 base64 JPEG 帧；Streamlit 通过 `st.components.v1.html()` 渲染自包含 HTML 组件（内嵌 JS WebSocket 客户端 + Canvas 渲染）。

**Tech Stack:** OpenCV + ultralytics YOLO + FastAPI WebSocket + Streamlit components.v1.html + Canvas JS API。

**Spec:** `docs/superpowers/specs/2026-05-24-camera-detection-design.md`

---

## File Structure

| Action | File | Responsibility |
|--------|------|---------------|
| **CREATE** | `detect_server/camera.py` | CameraCapture 引擎：open/close、采集循环、YOLO 推理、画框、JPEG 编码、FPS 统计 |
| **MODIFY** | `detect_server/detect_http.py` | + REST `/camera/start\|stop\|status` + WS `/camera/ws` |
| **MODIFY** | `detect_server/detect_client.py` | + `camera_start()` `camera_stop()` `camera_status()` |
| **CREATE** | `assets/camera_component.html` | 自包含 HTML 组件：Canvas + WS + 控制面板 |
| **MODIFY** | `app.py` | + 摄像头模式（st.html + 连接按钮） |

---

### Task 1: CameraCapture 引擎 — `camera.py`

**Files:**
- Create: `detect_server/camera.py`

- [ ] **Step 1: 编写 CameraCapture 类骨架**

```python
"""摄像头实时采集 + YOLO 推理引擎（线程安全）"""
import time
import cv2
import numpy as np
import threading
from typing import Optional, Union, Tuple
from collections import Counter
from . import IMG_SIZE, IOU_THRESH, DEVICE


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

        # 断线重连
        self._reconnect_attempts = 0
        self._max_reconnect = 5

    def start(self, source: Union[int, str] = 0, confidence: float = 0.4,
              skip: int = 2) -> dict:
        """打开摄像头并启动后台采集线程"""
        if self._running:
            return {"success": False, "error": "摄像头已运行"}

        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            return {"success": False, "error": f"无法打开摄像头: {source}"}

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
            }

    def _capture_loop(self):
        """后台采集主循环（daemon thread）"""
        prev_time = time.perf_counter()
        fps_ema = 0.0
        prev_dets = []
        confidence = self._confidence
        skip = self._skip

        while self._running and self._cap:
            ret, frame = self._cap.read()
            if not ret:
                self._reconnect_attempts += 1
                if self._reconnect_attempts > self._max_reconnect:
                    break
                time.sleep(2)
                self._cap.open(self._source)
                continue
            self._reconnect_attempts = 0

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
                except Exception:
                    prev_dets = prev_dets or []
            else:
                dets = prev_dets

            # 画框
            for d in dets:
                b = d["box"]
                color = (34, 197, 94)
                cv2.rectangle(frame, (b["xmin"], b["ymin"]), (b["xmax"], b["ymax"]), color, 3)
                text = f"{d['label']} {d['score']:.0%}"
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (b["xmin"], b["ymin"] - th - 8),
                              (b["xmin"] + tw + 8, b["ymin"]), color, -1)
                cv2.putText(frame, text, (b["xmin"] + 4, b["ymin"] - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # FPS 叠加
            now = time.perf_counter()
            dt = now - prev_time
            if dt > 0:
                fps_ema = 0.9 * fps_ema + 0.1 * (1.0 / dt)
            prev_time = now

            # JPEG 编码
            _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            with self._lock:
                self._latest_jpeg = buf.tobytes()
                self._latest_dets = dets
                self._fps = fps_ema

        self._running = False

    def draw_boxes(self, frame: np.ndarray, dets: list) -> np.ndarray:
        """OpenCV 画框（复用 detect_http 逻辑）"""
        colors = [(34, 197, 94), (250, 204, 21), (59, 130, 246), (239, 68, 68), (168, 85, 247)]
        for d in dets:
            b = d["box"]
            color = colors[d["class_id"] % len(colors)]
            cv2.rectangle(frame, (b["xmin"], b["ymin"]), (b["xmax"], b["ymax"]), color, 3)
            text = f"{d['label']} {d['score']:.0%}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (b["xmin"], b["ymin"] - th - 8),
                          (b["xmin"] + tw + 8, b["ymin"]), color, -1)
            cv2.putText(frame, text, (b["xmin"] + 4, b["ymin"] - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        return frame
```

- [ ] **Step 2: 验证 import 可用**

Run from project root:
```powershell
python -c "from detect_server.camera import CameraCapture; print('OK')"
```
Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add pc_yolo_detector/detect_server/camera.py
git commit -m "feat(camera): add CameraCapture engine with threaded capture+inference"
```

---

### Task 2: FastAPI 摄像头端点 — `detect_http.py`

**Files:**
- Modify: `detect_server/detect_http.py`

- [ ] **Step 1: 在文件顶部添加缺失的 import**

在第 8 行后（`import base64`）添加：
```python
import json
```

在第 18 行（`from fastapi import ...`）添加 `WebSocket, WebSocketDisconnect`：
```python
from fastapi import FastAPI, UploadFile, Form, File, WebSocket, WebSocketDisconnect
```

在第 21 行后添加：
```python
from .camera import CameraCapture
```

- [ ] **Step 2: 添加 CameraStartRequest Pydantic model**

在 `SwitchRequest` 类后（第 138 行后）插入：
```python
class CameraStartRequest(BaseModel):
    source: str = "0"
    confidence: float = 0.4
    skip: int = 2
```

- [ ] **Step 3: 在 create_app() 末尾（return app 前）添加摄像头端点**

在最后一个 `@app.post("/models/switch")` 后、`return app` 前插入以下代码：

```python
    # ── 摄像头实时检测 ──
    camera = CameraCapture(manager)
    loop_ = asyncio.get_event_loop()

    @app.post("/camera/start")
    async def camera_start(req: CameraStartRequest):
        try:
            source = int(req.source) if req.source.isdigit() else req.source
            result = await loop_.run_in_executor(
                None, camera.start, source, req.confidence, req.skip
            )
            return result
        except Exception as e:
            return JSONResponse(status_code=500, content={"success": False, "error": str(e)})

    @app.post("/camera/stop")
    async def camera_stop():
        try:
            result = await loop_.run_in_executor(None, camera.stop)
            return result
        except Exception as e:
            return JSONResponse(status_code=500, content={"success": False, "error": str(e)})

    @app.get("/camera/status")
    async def camera_status():
        return camera.status

    @app.websocket("/camera/ws")
    async def camera_ws(ws: WebSocket):
        await ws.accept()
        _last_ws_activity = time.time()
        _ws_stop_timer = None

        async def _ws_push():
            nonlocal _last_ws_activity
            while True:
                try:
                    frame = camera.get_frame()
                    if frame:
                        jpeg_bytes, dets, fps = frame
                        img_b64 = base64.b64encode(jpeg_bytes).decode()
                        counts = {}
                        for d in dets:
                            lb = d["label"]
                            counts[lb] = counts.get(lb, 0) + 1
                        msg = {
                            "type": "frame",
                            "image_b64": img_b64,
                            "res_w": 640,
                            "res_h": 480,
                            "fps": round(fps, 1),
                            "confidence": camera._confidence,
                            "skip": camera._skip,
                            "running": camera._running,
                            "dets": dets,
                            "counts": counts,
                        }
                        await ws.send_json(msg)
                        _last_ws_activity = time.time()
                    else:
                        await ws.send_json({
                            "type": "heartbeat",
                            "running": camera._running,
                            "fps": round(camera._fps, 1),
                        })
                    await asyncio.sleep(0.033)  # ~30fps push rate
                except Exception:
                    break

        push_task = asyncio.create_task(_ws_push())

        try:
            while True:
                data = await ws.receive_text()
                cmd = json.loads(data)
                action = cmd.get("action", "")
                if action == "config":
                    camera.update_config(
                        confidence=cmd.get("confidence"),
                        skip=cmd.get("skip")
                    )
                elif action == "start":
                    source = cmd.get("source", "0")
                    src = int(source) if isinstance(source, str) and source.isdigit() else source
                    await loop_.run_in_executor(
                        None, camera.start, src,
                        cmd.get("confidence", 0.4), cmd.get("skip", 2)
                    )
                elif action == "stop":
                    await loop_.run_in_executor(None, camera.stop)
        except Exception:
            pass
        finally:
            push_task.cancel()
            # 5s watchdog: 若 WS 断开且无新连接，释放摄像头
            if camera._running:
                await asyncio.sleep(5)
                # 检查是否有人重新连接（用全局标记简化）
                # 此处简化处理：WS 断开即 stop
                await loop_.run_in_executor(None, camera.stop)
```

- [ ] **Step 4: 验证启动**

Run from project root:
```powershell
python -m detect_server.detect_http
```
Expected: 服务正常启动，无 import 错误。

- [ ] **Step 5: Commit**

```bash
git add pc_yolo_detector/detect_server/detect_http.py
git commit -m "feat(camera): add FastAPI camera WS + REST endpoints"
```

---

### Task 3: 客户端 API — `detect_client.py`

**Files:**
- Modify: `detect_server/detect_client.py`

- [ ] **Step 1: 在 `DetectClient` 类末尾添加三个 camera 方法**

```python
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
```

- [ ] **Step 2: 验证**

```powershell
python -c "from detect_server.detect_client import DetectClient; c=DetectClient(); r=c.camera_status(); print(r)"
```
Expected: `{'running': False, 'fps': 0.0, ...}`

- [ ] **Step 3: Commit**

```bash
git add pc_yolo_detector/detect_server/detect_client.py
git commit -m "feat(camera): add client API methods for camera control"
```

---

### Task 4: HTML 自包含组件 — `camera_component.html`

**Files:**
- Create: `assets/camera_component.html`

这是最复杂的一个任务。创建完整的自包含 HTML 文件，包含 WebSocket 客户端、Canvas 渲染、控制面板。

- [ ] **Step 1: 创建 HTML 文件**

```html
<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>摄像头实时检测</title>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body { font-family: 'Fira Sans', -apple-system, sans-serif; background: #F0FDF4; color: #14532D; padding: 12px; }
  
  .header { display: flex; align-items: center; gap: 12px; margin-bottom: 10px; }
  .header h2 { font-size: 1.1rem; font-weight: 600; }
  .badge { font-size: .7rem; padding: 2px 8px; border-radius: 999px; background: #DCFCE7; color: #15803D; }
  .badge.off { background: #FEE2E2; color: #DC2626; }
  .fps { margin-left: auto; font-size: .8rem; font-weight: 500; }
  
  #canvas-wrap { position: relative; width: 100%; background: #000; border-radius: 12px; overflow: hidden; aspect-ratio: 4/3; display: flex; align-items: center; justify-content: center; }
  #canvas-wrap canvas { width: 100%; height: 100%; display: block; }
  #placeholder { color: #888; font-size: .9rem; text-align: center; padding: 40px; }
  #placeholder .icon { font-size: 2.5rem; margin-bottom: 8px; }
  
  .controls { margin-top: 12px; display: flex; flex-wrap: wrap; gap: 16px; align-items: center; }
  .control-group { display: flex; align-items: center; gap: 8px; }
  .control-group label { font-size: .78rem; color: #6B7280; white-space: nowrap; }
  
  input[type="range"] { width: 120px; accent-color: #15803D; }
  .val { font-size: .78rem; font-weight: 600; min-width: 30px; }
  
  .skip-group { display: flex; gap: 4px; }
  .skip-btn { padding: 3px 10px; font-size: .72rem; border: 1px solid #D1D5DB; border-radius: 6px; background: #FFF; cursor: pointer; color: #374151; transition: all .15s; }
  .skip-btn.active { background: #15803D; color: #FFF; border-color: #15803D; }
  .skip-btn:hover:not(.active) { background: #F0FDF4; }
  
  .stats { margin-top: 12px; display: flex; flex-wrap: wrap; gap: 6px; }
  .stat-item { font-size: .78rem; padding: 3px 10px; background: #DCFCE7; border-radius: 6px; display: flex; align-items: center; gap: 4px; }
  .stat-item .count { font-weight: 700; color: #15803D; }
  .stat-item.empty { background: #F3F4F6; color: #9CA3AF; }
  
  .error-msg { margin-top: 8px; padding: 6px 12px; background: #FEE2E2; border-radius: 6px; font-size: .78rem; color: #DC2626; display: none; }
</style>
</head>
<body>

<div class="header">
  <h2>📷 实时检测</h2>
  <span class="badge" id="statusBadge">● 等待连接</span>
  <span class="fps" id="fpsDisplay">— FPS</span>
</div>

<div id="canvas-wrap">
  <div id="placeholder">
    <div class="icon">📷</div>
    <div>摄像头未启动</div>
    <div style="font-size:.72rem;color:#aaa;margin-top:4px;">请点击左侧"打开摄像头"按钮</div>
  </div>
  <canvas id="feed" style="display:none;"></canvas>
</div>

<div class="controls">
  <div class="control-group">
    <label>置信度</label>
    <input type="range" id="confidenceSlider" min="5" max="95" value="40">
    <span class="val" id="confidenceVal">0.40</span>
  </div>
  <div class="control-group">
    <label>跳帧</label>
    <div class="skip-group">
      <button class="skip-btn" data-skip="1">每帧</button>
      <button class="skip-btn active" data-skip="2">隔帧</button>
      <button class="skip-btn" data-skip="3">每三帧</button>
    </div>
  </div>
</div>

<div class="stats" id="statsContainer"></div>
<div class="error-msg" id="errorMsg"></div>

<script>
(function() {
  const canvas = document.getElementById('feed');
  const ctx = canvas.getContext('2d');
  const placeholder = document.getElementById('placeholder');
  const statusBadge = document.getElementById('statusBadge');
  const fpsDisplay = document.getElementById('fpsDisplay');
  const confSlider = document.getElementById('confidenceSlider');
  const confVal = document.getElementById('confidenceVal');
  const statsContainer = document.getElementById('statsContainer');
  const errorMsg = document.getElementById('errorMsg');
  const skipBtns = document.querySelectorAll('.skip-btn');

  let ws = null;
  let reconnectTimer = null;
  let currentSkip = 2;

  // ── 跳帧按钮 ──
  skipBtns.forEach(btn => {
    btn.addEventListener('click', function() {
      skipBtns.forEach(b => b.classList.remove('active'));
      this.classList.add('active');
      currentSkip = parseInt(this.dataset.skip);
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({action: 'config', skip: currentSkip}));
      }
    });
  });

  // ── 置信度滑块 ──
  confSlider.addEventListener('input', function() {
    const val = parseInt(this.value) / 100;
    confVal.textContent = val.toFixed(2);
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({action: 'config', confidence: val}));
    }
  });

  // ── WebSocket 连接 ──
  function connectWS() {
    if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
      return;
    }
    const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const host = location.hostname || '127.0.0.1';
    const url = protocol + '//' + host + ':8765/camera/ws';

    statusBadge.textContent = '● 连接中...';
    statusBadge.className = 'badge off';

    try {
      ws = new WebSocket(url);
    } catch (e) {
      showError('WebSocket 连接失败: ' + e.message);
      scheduleReconnect();
      return;
    }

    ws.onopen = function() {
      statusBadge.textContent = '● 已连接';
      statusBadge.className = 'badge';
      hideError();
    };

    ws.onmessage = function(event) {
      try {
        const msg = JSON.parse(event.data);
        if (msg.type === 'frame') {
          renderFrame(msg);
        } else if (msg.type === 'heartbeat') {
          fpsDisplay.textContent = msg.fps.toFixed(1) + ' FPS';
          statusBadge.textContent = msg.running ? '● 检测中' : '● 已连接';
          statusBadge.className = msg.running ? 'badge' : 'badge off';
        }
      } catch (e) {
        // ignore parse errors
      }
    };

    ws.onclose = function() {
      statusBadge.textContent = '● 已断开';
      statusBadge.className = 'badge off';
      scheduleReconnect();
    };

    ws.onerror = function() {
      showError('WebSocket 连接异常');
    };
  }

  function scheduleReconnect() {
    if (reconnectTimer) clearTimeout(reconnectTimer);
    reconnectTimer = setTimeout(function() {
      connectWS();
    }, 2000);
  }

  // ── 渲染帧 ──
  let pendingFrame = null;
  let animating = false;

  function renderFrame(msg) {
    pendingFrame = msg;
    if (!animating) {
      animating = true;
      requestAnimationFrame(drawFrame);
    }
  }

  function drawFrame() {
    animating = false;
    if (!pendingFrame) return;
    const msg = pendingFrame;
    pendingFrame = null;

    placeholder.style.display = 'none';
    canvas.style.display = 'block';

    const img = new Image();
    img.onload = function() {
      canvas.width = img.naturalWidth || msg.res_w || 640;
      canvas.height = img.naturalHeight || msg.res_h || 480;
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    };
    img.src = 'data:image/jpeg;base64,' + msg.image_b64;

    fpsDisplay.textContent = (msg.fps || 0).toFixed(1) + ' FPS';
    statusBadge.textContent = msg.running ? '● 检测中' : '● 已连接';
    statusBadge.className = msg.running ? 'badge' : 'badge off';
    confSlider.value = Math.round((msg.confidence || 0.4) * 100);
    confVal.textContent = (msg.confidence || 0.4).toFixed(2);

    // 更新检测统计
    const counts = msg.counts || {};
    const emojiMap = {"flower":"🌸","chili":"🌶️","bell_pepper":"🫑","immature":"🟢","pedicle":"🌱"};
    const cnMap = {"flower":"花","chili":"青椒","bell_pepper":"甜椒","immature":"未熟果","pedicle":"果柄"};
    let html = '';
    const entries = Object.entries(counts);
    if (entries.length === 0) {
      html = '<span class="stat-item empty">未检测到目标</span>';
    } else {
      for (const [label, cnt] of entries) {
        const emoji = emojiMap[label] || '🔍';
        const cn = cnMap[label] || label;
        html += `<span class="stat-item">${emoji} ${cn} <span class="count">×${cnt}</span></span>`;
      }
    }
    statsContainer.innerHTML = html;
  }

  function showError(msg) {
    errorMsg.textContent = msg;
    errorMsg.style.display = 'block';
  }

  function hideError() {
    errorMsg.style.display = 'none';
  }

  // ── 初始化 ──
  connectWS();
})();
</script>
</body>
</html>
```

- [ ] **Step 2: 验证文件存在** — 确认 `assets/camera_component.html` 已创建。

- [ ] **Step 3: Commit**

```bash
git add pc_yolo_detector/assets/camera_component.html
git commit -m "feat(camera): add self-contained HTML component with WS + Canvas UI"
```

---

### Task 5: Streamlit 集成 — `app.py`

**Files:**
- Modify: `app.py`

- [ ] **Step 1: 在模式 radio 中添加"摄像头检测"选项**

找到 `mode = st.radio(...)` 行（当前第 256 行），修改选项列表：
```python
mode = st.radio("选择模式", ["图片检测", "视频检测", "摄像头检测"], horizontal=True, label_visibility="collapsed")
```

- [ ] **Step 2: 在 `else`（视频模式块后）添加摄像头模式分支**

在视频模式的 `else:` 块之后（即 `if mode == "图片检测":` ... `else:`（视频）块之后），添加第三个分支。当前视频模式以 `st.markdown("</div>", unsafe_allow_html=True)` 结尾（第 427 行），其后是 `# 延迟 rerun` 和 `# KPI 行`。

在 `else:`（视频模式）闭合后、`# 延迟 rerun` 之前，插入摄像头模式代码：

```python
# ── 摄像头模式 ──
elif mode == "摄像头检测":
    colL, colR = st.columns([3, 1], gap="large")

    with colL:
        st.markdown("""<div class="bento"><h3 style="margin:0 0 .5rem 0;">实时检测</h3>""",
                    unsafe_allow_html=True)
        html_path = Path(__file__).parent / "assets" / "camera_component.html"
        if html_path.exists():
            html_content = html_path.read_text(encoding="utf-8")
            st.components.v1.html(html_content, height=550)
        else:
            st.warning("camera_component.html 未找到")
        st.markdown("</div>", unsafe_allow_html=True)

    with colR:
        st.markdown("""<div class="bento"><h3 style="margin:0 0 .5rem 0;">控制</h3>""",
                    unsafe_allow_html=True)
        source = st.text_input("摄像头来源", value=st.session_state.get("camera_source", "0"),
                               help="数字=本地摄像头ID, rtsp://...=网络流")
        st.session_state.camera_source = source

        if not st.session_state.get("camera_on", False):
            if st.button("📷 打开摄像头", use_container_width=True, type="primary",
                         disabled=not ok):
                parsed = int(source) if source.isdigit() else source
                try:
                    client.camera_start(source=str(parsed), confidence=confidence, skip=2)
                    st.session_state.camera_on = True
                    st.rerun()
                except ModelServerError as e:
                    st.error(f"打开摄像头失败: {e}")
        else:
            cam_status = {}
            try:
                cam_status = client.camera_status()
            except ModelServerError:
                pass

            if cam_status.get("running"):
                st.success(f"● 检测中  FPS: {cam_status.get('fps', '—')}")
            else:
                st.warning("○ 已停止")

            if st.button("⏹ 关闭摄像头", use_container_width=True):
                try:
                    client.camera_stop()
                except ModelServerError as e:
                    st.error(f"关闭失败: {e}")
                st.session_state.camera_on = False
                st.rerun()

        st.markdown("</div>", unsafe_allow_html=True)
```

- [ ] **Step 3: 在模式切换时自动关闭摄像头**

在图片模式或视频模式下，如果摄像头仍在运行，自动关闭。在图片模式块的开始和视频模式块的开始添加检查。

在 `if mode == "图片检测":` 块内第一行添加：
```python
    if st.session_state.pop("camera_on", False):
        try:
            client.camera_stop()
        except ModelServerError:
            pass
```

在视频模式 `else:` 块内第一行（即 `# ── 视频模式 ──` 注释前）添加：
```python
    if st.session_state.pop("camera_on", False):
        try:
            client.camera_stop()
        except ModelServerError:
            pass
```

- [ ] **Step 4: 验证**

启动服务端和 Streamlit：
```powershell
# terminal 1
cd pc_yolo_detector
python -m detect_server.detect_http

# terminal 2
cd pc_yolo_detector
streamlit run app.py
```

验证：
1. 模式 radio 显示"摄像头检测"
2. 选择后显示 HTML 组件和"打开摄像头"按钮
3. 点击打开 → 显示实时摄像头画面
4. 调整置信度滑块 → WS 发送 config
5. 切换跳帧 → WS 发送 config
6. 关闭摄像头 → 状态重置
7. 切到图片模式 → 自动关闭摄像头

- [ ] **Step 5: Commit**

```bash
git add pc_yolo_detector/app.py
git commit -m "feat(camera): integrate camera mode in Streamlit UI"
```
