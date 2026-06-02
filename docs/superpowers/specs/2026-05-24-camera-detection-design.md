# 摄像头实时检测设计方案

> 在 pc_yolo_detector 双进程架构中增加摄像头实时 YOLO 检测功能。
> 最后更新：2026-05-24

---

## 1. 整体架构

### 1.1 模块结构

```
pc_yolo_detector/
├── detect_server/
│   ├── __init__.py              # 不变
│   ├── registry.py              # 不变 (ModelManager)
│   ├── detect_http.py           # ✚ WS /camera/ws + REST /camera/*
│   ├── camera.py                # ★ NEW — CameraCapture 核心引擎
│   ├── detect_client.py         # ✚ camera_start/stop/status
│   └── ...
├── app.py                       # ✚ 摄像头模式（st.html 组件）
├── assets/
│   └── camera_component.html    # ★ NEW — 自包含 HTML 组件模板
└── ...
```

### 1.2 角色分工

| 层 | 职责 | 技术 |
|----|------|------|
| **CameraCapture** (camera.py) | 摄像头采集 + YOLO 推理 + 画框 + JPEG 编码 | cv2.VideoCapture + ultralytics.YOLO + OpenCV |
| **FastAPI WS/REST** (detect_http.py) | WS 帧推送 + REST 生命周期管理 | FastAPI WebSocket + asyncio |
| **HTML 组件** (camera_component.html) | 画面渲染 + 控制面板 + 检测统计 | Canvas + WebSocket JS API |
| **Streamlit 胶水** (app.py) | 模式切换 + 连接按钮 proxy | st.components.v1.html |

### 1.3 数据流

```
cv2.VideoCapture (source)
  → CameraCapture thread
    → YOLO inference
    → draw_boxes + imencode JPEG
    → thread-safe buffer (lock)
      → WS push (JSON base64) → HTML canvas render (≈15-30fps)
      ↑ REST start/stop/status (Streamlit glue)
```

---

## 2. CameraCapture 引擎

### 2.1 类设计

```python
class CameraCapture:
    def __init__(self, model_manager: ModelManager)
    def start(source: Union[int, str] = 0, confidence: float = 0.4, skip: int = 2) -> dict
    def stop() -> dict
    def get_frame() -> Optional[tuple[bytes, list, float]]
    def update_config(confidence: float = None, skip: int = None)
    @property
    def status() -> dict  # running, fps, confidence, skip, source
```

### 2.2 捕获循环（daemon thread）

```
while running:
  ret, frame = cap.read()
  if not ret:
    # 断线重连
    for _ in range(5):
      time.sleep(2)
      cap.open(source)
      if cap.isOpened(): break
    if not cap.isOpened(): break

  frame_count += 1

  if frame_count % skip == 0 or prev_dets is None:
    # 检测帧：YOLO 推理 + 画框
    results = model(frame, conf=confidence, iou=IOU_THRESH, imgsz=IMG_SIZE, device=DEVICE, verbose=False)
    dets = parse_boxes(results, frame.shape)
    draw_boxes(frame, dets)
    prev_dets = dets
  else:
    # 跳帧：复用上次检测框
    draw_boxes(frame, prev_dets)
    dets = prev_dets

  _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
  with lock:
    latest_frame = (buf.tobytes(), dets, fps_ema)

  # FPS 平滑
  now = time.perf_counter()
  fps_ema = 0.9 * fps_ema + 0.1 * (1.0 / (now - prev_time))
  prev_time = now
```

### 2.3 双源支持

| source 类型 | 示例 | cv2.VideoCapture 参数 |
|-------------|------|----------------------|
| 本地 USB 摄像头 | `0` | `cv2.VideoCapture(0)` |
| 多个摄像头 | `1` | `cv2.VideoCapture(1)` |
| RTSP 流 | `"rtsp://192.168.1.100:554/stream"` | `cv2.VideoCapture("rtsp://...")` |
| IP Cam HTTP | `"http://..."` | `cv2.VideoCapture("http://...")` |

### 2.4 跳帧策略

| skip | 行为 | 典型 fps |
|------|------|----------|
| 1 | 每帧检测 | 15-30fps (受推理速度限制) |
| 2 | 隔帧检测 | 25-45fps |
| 3 | 每三帧检测一次 | 30-60fps |

跳帧帧从 `prev_dets` 复用检测框坐标绘制，画面始终显示检测框（只是框的更新频率降低）。

### 2.5 错误处理

| 场景 | 行为 |
|------|------|
| 摄像头无法打开 | `start()` 返回 `{"success":false,"error":"..."}` |
| 运行中断线 | 自动重连 5 次（间隔 2s），成功后继续 |
| 重连失败 | `stop()` 自身，status 返回 `running=false` |
| YOLO 推理异常 | 记录 error，跳过该帧，循环继续 |
| WS 断开 | 5 秒无连接后自动 stop 释放资源 |

---

## 3. WebSocket 协议

### 3.1 端点

```
ws://localhost:8765/camera/ws
```

### 3.2 消息格式

#### Server → Client（帧推送）

```json
{
  "type": "frame",
  "image_b64": "/9j/4AAQ...",     // JPEG base64
  "res_w": 640,
  "res_h": 480,
  "fps": 15.2,
  "confidence": 0.4,
  "skip": 2,
  "running": true,
  "dets": [
    {
      "label": "chili",
      "class_id": 1,
      "score": 0.87,
      "box": {"xmin": 120, "ymin": 200, "xmax": 310, "ymax": 420}
    }
  ],
  "counts": {"chili": 3, "flower": 1}
}
```

#### Server → Client（心跳）

```json
{
  "type": "heartbeat",
  "running": true,
  "fps": 15.2
}
```

#### Client → Server（控制）

```json
{"action": "start", "source": 0, "confidence": 0.4, "skip": 2}
{"action": "stop"}
{"action": "config", "confidence": 0.5}
{"action": "config", "skip": 1}
```

### 3.3 连接生命周期

```
Client connects
  → Server sends status heartbeat
Client sends "start"
  → Server starts CameraCapture
  → Server pushes frame messages at capture rate
Client sends "config"
  → Server calls camera.update_config()
Client sends "stop"
  → Server calls camera.stop()
  → Server pushes status-only heartbeats
Client disconnects (onclose)
  → Server starts 5s watchdog timer
  → If no reconnect within 5s: camera.stop()
```

---

## 4. REST API（Streamlit 胶水）

### 4.1 端点

| 端点 | 方法 | 请求体 | 响应 |
|------|------|--------|------|
| `/camera/start` | POST | `{"source": 0, "confidence": 0.4, "skip": 2}` | `{"success": true}` |
| `/camera/stop` | POST | — | `{"success": true}` |
| `/camera/status` | GET | — | `{"running": true/false, "fps": 15.2, "confidence": 0.4, "skip": 2, "source": 0}` |

### 4.2 服务端实现

CameraCapture 实例在 `create_app()` 闭包中创建，与 ModelManager 同级生命周期：

```python
def create_app(manager: ModelManager) -> FastAPI:
    camera = CameraCapture(manager)
    
    @app.post("/camera/start")
    async def camera_start(req: CameraStartRequest):
        result = await loop.run_in_executor(None, camera.start, req.source, req.confidence, req.skip)
        return result
    
    @app.post("/camera/stop")
    async def camera_stop():
        result = await loop.run_in_executor(None, camera.stop)
        return result
    
    @app.get("/camera/status")
    async def camera_status():
        return camera.status
    
    @app.websocket("/camera/ws")
    async def camera_ws(ws: WebSocket):
        await ws.accept()
        # ... WS loop
```

`start/stop` 在 `run_in_executor` 中执行以避免阻塞事件循环（同步的 `cv2.VideoCapture` 调用）。

---

## 5. HTML 自包含组件（UI）

### 5.1 组件概览

位于 `assets/camera_component.html`，由 `st.components.v1.html()` 渲染为 iframe。

### 5.2 布局

```
┌──────────────────────────────────────────────────────┐
│  📷 实时摄像头检测     [● 运行中]   FPS: 15.2        │
├──────────────────────────────────────────────────────┤
│                                                      │
│              ┌──────────────────────┐                │
│              │   实时画面 (canvas)   │                │
│              │   + 检测框叠加       │                │
│              │   chili 87% ██      │                │
│              │   flower 92% ██     │                │
│              │                     │                │
│              └──────────────────────┘                │
│                                                      │
├──────────────────────────────────────────────────────┤
│  置信度 ─────●────────────────────  0.40             │
│  跳帧   ○ 每帧  ● 隔帧  ○ 每三帧                     │
│                                                      │
│  来源: [本地摄像头(0) ▼]                             │
│                                                      │
│  ┌─────────── 检测统计 ───────────┐                  │
│  │ 🌶️ chili ×3  🌸 flower ×1    │                  │
│  │ 🫑 bell_pepper ×0  🟢 immature×0                │
│  └────────────────────────────────┘                  │
└──────────────────────────────────────────────────────┘
```

### 5.3 交互逻辑

| 元素 | 类型 | 行为 |
|------|------|------|
| 画面区域 | `<canvas>` | 渲染 JPEG + 检测框叠加，`requestAnimationFrame` 驱动 |
| 置信度滑块 | `<input type="range">` | oninput → WS send `config` → 服务器实时更新 |
| 跳帧 Radio | 3×`<input type="radio">` | onclick → WS send `config` → 切换检测频率 |
| 来源下拉 | `<select>` | 预设 "本地摄像头(0)" "本地摄像头(1)" + 自定义 RTSP |
| 连接/断开 | `<button>` | Streamlit 控制（非组件内） |
| 检测统计 | `<div>` | 从 frame message `counts` 字段更新 |
| FPS | `<span>` | 从 frame message `fps` 字段更新 |

### 5.4 JS 核心逻辑

```javascript
let ws = null;
let canvas = document.getElementById('feed');
let ctx = canvas.getContext('2d');

function connectWS() {
  ws = new WebSocket('ws://' + location.hostname + ':8765/camera/ws');
  
  ws.onmessage = function(event) {
    const msg = JSON.parse(event.data);
    if (msg.type === 'frame') {
      // 渲染画面
      const img = new Image();
      img.onload = function() {
        canvas.width = msg.res_w;
        canvas.height = msg.res_h;
        ctx.drawImage(img, 0, 0);
        // 更新统计
        updateStats(msg.counts, msg.fps);
      };
      img.src = 'data:image/jpeg;base64,' + msg.image_b64;
    }
  };
  
  ws.onclose = function() {
    setTimeout(connectWS, 1000);  // 自动重连
  };
}

function sendConfig(conf, skip) {
  ws.send(JSON.stringify({action: 'config', confidence: conf, skip: skip}));
}

// 滑块事件
document.getElementById('confidence').oninput = function() {
  sendConfig(parseFloat(this.value), currentSkip);
};
```

---

## 6. Streamlit 集成（app.py）

### 6.1 模式入口

```python
mode = st.radio("选择模式", ["图片检测", "视频检测", "摄像头检测"], horizontal=True)
```

### 6.2 摄像头模式逻辑

```python
if mode == "摄像头检测":
    colL, colR = st.columns([3, 1])
    
    with colL:
        html_content = Path("assets/camera_component.html").read_text()
        st.components.v1.html(html_content, height=700)
    
    with colR:
        st.markdown("### 摄像头控制")
        source = st.text_input("摄像头来源", "0",
            help="数字=本地摄像头ID, rtsp://...=网络流")
        
        if not st.session_state.get("camera_on"):
            if st.button("📷 打开摄像头", use_container_width=True, type="primary"):
                client.camera_start(
                    source=int(source) if source.isdigit() else source,
                    confidence=confidence,
                    skip=st.session_state.get("camera_skip", 2)
                )
                st.session_state.camera_on = True
                st.rerun()
        else:
            st.info(f"FPS: {st.session_state.get('camera_fps', '—')}")
            if st.button("⏹ 关闭摄像头", use_container_width=True):
                client.camera_stop()
                st.session_state.camera_on = False
                st.rerun()
```

### 6.3 模式切换保护

当用户从摄像头模式切换到其他模式时，自动关闭摄像头：

```python
elif st.session_state.get("camera_on"):
    # 离开摄像头模式，自动关闭
    try:
        client.camera_stop()
    except:
        pass
    st.session_state.camera_on = False
```

### 6.4 detect_client.py 新增

```python
def camera_start(self, source=0, confidence=0.4, skip=2) -> dict:
    return self._post("/camera/start", json={
        "source": source, "confidence": confidence, "skip": skip
    })

def camera_stop(self) -> dict:
    return self._post("/camera/stop")

def camera_status(self) -> dict:
    return self._get("/camera/status")
```

---

## 7. 错误处理与边界情况

| 场景 | 处理 |
|------|------|
| 无摄像头 | `camera.start()` 返回 400 + 错误信息，UI 显示错误提示 |
| 摄像头被占用 | cv2.VideoCapture 失败 → 返回错误 |
| WS 连接断开 | JS 端 1s 自动重连；服务端 5s 无连接自动释放摄像头 |
| 网络延迟高 | WS 帧推送速率自适应（无背压，丢弃积压帧） |
| 模型切换 | 摄像头持续运行，下一次推理使用新模型（由 ModelManager 保证线程安全） |
| 切换模式 | Streamlit 自动 POST /camera/stop 释放资源 |
| 浏览器关闭 | WS onclose → 5s 超时 → camera.stop() |

---

## 8. 未解决的问题

1. **多客户端 WS 连接** — 当前设计假设只有一个前端实例，多客户端需加 WS 连接计数
2. **摄像头分辨率自适应** — 当前使用默认分辨率，未来可增加 `/camera/config` 设置 `width/height`
3. **GPU 显存** — 同时运行摄像头推理 + 其他检测任务时 GPU 显存可能不足
