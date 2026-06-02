"""HTTP API 检测服务 — FastAPI（双进程架构）"""
import os
import io
import time
import json
import traceback
import cv2
import numpy as np
import tempfile
import base64
import shutil
import threading
import uuid
import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, UploadFile, Form, File, WebSocket, WebSocketDisconnect
from pydantic import BaseModel
from fastapi.responses import JSONResponse, StreamingResponse, HTMLResponse
import uvicorn
from . import IMG_SIZE, IOU_THRESH, DEVICE, CLASS_CN, CLASS_EMOJI
from .registry import MODEL_REGISTRY, ModelManager
from .camera import CameraCapture, draw_boxes

_TRY_CODECS = ["avc1", "mp4v", "X264", "H264"]


@dataclass
class VideoTask:
    task_id: str
    frames_total: int = 0
    current_frame: int = 0
    status: str = "processing"
    output_path: Optional[str] = None
    error_msg: Optional[str] = None
    created_at: float = 0.0
    _tmpdir: Optional[str] = None


_video_tasks: dict[str, VideoTask] = {}
_video_tasks_lock = threading.Lock()
_video_tasks_last_access: dict[str, float] = {}


def _cleanup_task(task_id: str):
    with _video_tasks_lock:
        task = _video_tasks.pop(task_id, None)
        _video_tasks_last_access.pop(task_id, None)
    if task is None:
        return
    if task._tmpdir and os.path.isdir(task._tmpdir):
        shutil.rmtree(task._tmpdir, ignore_errors=True)


def _process_video(task_id: str, tmp_in: str, tmp_out: str, tmpdir: str,
                   confidence: float, manager: "ModelManager"):
    cap = cv2.VideoCapture(tmp_in)
    if not cap.isOpened():
        with _video_tasks_lock:
            task = _video_tasks.get(task_id)
            if task:
                task.status = "error"
                task.error_msg = "无法打开视频"
        shutil.rmtree(tmpdir, ignore_errors=True)
        return
    total = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    with _video_tasks_lock:
        task = _video_tasks.get(task_id)
        if task:
            task.frames_total = total
    writer = None
    for c in _TRY_CODECS:
        fourcc = cv2.VideoWriter.fourcc(*c)
        writer = cv2.VideoWriter(tmp_out, fourcc, fps, (w, h))
        if writer.isOpened():
            break
        writer = None
    if writer is None:
        cap.release()
        with _video_tasks_lock:
            task = _video_tasks.get(task_id)
            if task:
                task.status = "error"
                task.error_msg = "无可用编码器"
        shutil.rmtree(tmpdir, ignore_errors=True)
        return
    try:
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            results = manager.model(frame, conf=confidence,
                                    iou=IOU_THRESH, imgsz=IMG_SIZE, device=DEVICE, verbose=False)
            boxes = results[0].boxes
            dets = []
            class_names = manager.class_names
            if boxes is not None:
                for box in boxes:
                    cls_id = int(box.cls[0])
                    x1, y1, x2, y2 = map(float, box.xyxyn[0])
                    dets.append({
                        "label": class_names[cls_id] if cls_id < len(class_names) else f"cls_{cls_id}",
                        "class_id": cls_id,
                        "score": float(box.conf[0]),
                        "box": {"xmin": int(x1*w), "ymin": int(y1*h), "xmax": int(x2*w), "ymax": int(y2*h)}
                    })
            draw_boxes(frame, dets)
            writer.write(frame)
            frame_count += 1
            with _video_tasks_lock:
                task = _video_tasks.get(task_id)
                if task:
                    task.current_frame = frame_count
    except Exception as e:
        traceback.print_exc()
        with _video_tasks_lock:
            task = _video_tasks.get(task_id)
            if task:
                task.status = "error"
                task.error_msg = str(e)
    finally:
        cap.release()
        writer.release()
    with _video_tasks_lock:
        task = _video_tasks.get(task_id)
        if task and task.status != "error":
            task.status = "done"
            task.output_path = tmp_out


class SwitchRequest(BaseModel):
    model_id: str
    path: str = None


class CameraStartRequest(BaseModel):
    source: str = "0"
    confidence: float = 0.4
    skip: int = 2


def create_app(manager: ModelManager) -> FastAPI:
    app = FastAPI(title="Pepper YOLO Detection Server")

    @app.get("/health")
    async def health():
        info = manager.get_info_safe()
        return {
            "status": "ok",
            "current_model": info.get("id", "unknown"),
            "name": info.get("name", ""),
            "params": info.get("params", ""),
            "flops": info.get("flops", ""),
            "mAP50": info.get("mAP50", ""),
            "classes": manager.class_names,
            "speed_gpu": info.get("speed_gpu", ""),
        }

    @app.post("/detect")
    async def detect(image: UploadFile = File(...), confidence: float = Form(0.4)):
        t0 = time.perf_counter()
        content = await image.read()
        img = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return JSONResponse(status_code=400, content={"error": "invalid image"})

        try:
            results = manager.model(img, conf=confidence,
                                    iou=IOU_THRESH, imgsz=IMG_SIZE, device=DEVICE, verbose=False)
            dt = (time.perf_counter() - t0) * 1000
            boxes = results[0].boxes
            class_names = manager.class_names
            dets = []
            h, w = img.shape[:2]
            if boxes is not None:
                for box in boxes:
                    cls_id = int(box.cls[0])
                    x1, y1, x2, y2 = map(float, box.xyxyn[0])
                    dets.append({
                        "label": class_names[cls_id] if cls_id < len(class_names) else f"cls_{cls_id}",
                        "class_id": cls_id,
                        "score": float(box.conf[0]),
                        "box": {"xmin": int(x1*w), "ymin": int(y1*h), "xmax": int(x2*w), "ymax": int(y2*h)}
                    })
            # 缩小大图 + 画框
            h2, w2 = img.shape[:2]
            max_edge = 1920
            if max(h2, w2) > max_edge:
                scale = max_edge / max(h2, w2)
                img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                for d in dets:
                    d["box"] = {k: int(v * scale) for k, v in d["box"].items()}
            draw_boxes(img, dets)
            _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            annotated_b64 = base64.b64encode(buf).decode()
            return {
                "success": True, "detections": dets,
                "inference_ms": round(dt, 1),
                "annotated": annotated_b64,
            }
        except Exception as e:
            traceback.print_exc()
            return JSONResponse(status_code=500, content={"error": str(e)})

    @app.post("/detect_video")
    async def detect_video(video: UploadFile, confidence: float = Form(0.4)):
        """已废弃，请使用 /detect_video/start 异步接口。保留以兼容旧客户端。"""
        return JSONResponse(
            status_code=400,
            content={"error": "该端点已废弃，请改用 /detect_video/start 异步接口"}
        )

    @app.post("/detect_video/start")
    async def detect_video_start(video: UploadFile = File(...), confidence: float = Form(0.4)):
        now = time.time()
        stale = []
        with _video_tasks_lock:
            for tid, last_access in list(_video_tasks_last_access.items()):
                if now - last_access > 30:
                    stale.append(tid)
        for tid in stale:
            _cleanup_task(tid)

        tmpdir = tempfile.mkdtemp()
        tmp_in = os.path.join(tmpdir, "input.mp4")
        tmp_out = os.path.join(tmpdir, "output.mp4")

        content = await video.read()
        with open(tmp_in, "wb") as f:
            f.write(content)

        cap = cv2.VideoCapture(tmp_in)
        if not cap.isOpened():
            shutil.rmtree(tmpdir, ignore_errors=True)
            return JSONResponse(status_code=400, content={"error": "无法打开视频"})

        total = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
        cap.release()

        task_id = str(uuid.uuid4())
        task = VideoTask(
            task_id=task_id,
            frames_total=total,
            created_at=time.time(),
            _tmpdir=tmpdir,
        )
        with _video_tasks_lock:
            _video_tasks[task_id] = task
            _video_tasks_last_access[task_id] = time.time()

        t = threading.Thread(
            target=_process_video,
            args=(task_id, tmp_in, tmp_out, tmpdir, confidence, manager),
            daemon=True,
        )
        t.start()
        return {"success": True, "task_id": task_id, "frames_total": total}

    @app.get("/detect_video/progress/{task_id}")
    async def detect_video_progress(task_id: str):
        with _video_tasks_lock:
            task = _video_tasks.get(task_id)
            if task is None:
                return JSONResponse(status_code=404, content={"error": "task not found"})
            status = task.status
            current = task.current_frame
            total = task.frames_total
            err = task.error_msg
            _video_tasks_last_access[task_id] = time.time()
        progress = current / max(total, 1)
        return {
            "status": status,
            "progress": round(progress, 4),
            "current_frame": current,
            "frames_total": total,
            "error_msg": err,
        }

    @app.get("/detect_video/result/{task_id}")
    async def detect_video_result(task_id: str):
        with _video_tasks_lock:
            task = _video_tasks.get(task_id)
            if task is None:
                return JSONResponse(status_code=404, content={"error": "task not found"})
            status = task.status
            err = task.error_msg
            out_path = task.output_path
            _video_tasks_last_access[task_id] = time.time()
        if status == "processing":
            return JSONResponse(status_code=404, content={"error": "still processing"})
        if status == "error":
            return JSONResponse(status_code=500, content={"error": "processing failed", "message": err})
        if not out_path or not os.path.exists(out_path):
            _cleanup_task(task_id)
            return JSONResponse(status_code=500, content={"error": "output file not found"})
        out_bytes = Path(out_path).read_bytes()
        _cleanup_task(task_id)
        return StreamingResponse(
            io.BytesIO(out_bytes),
            media_type="video/mp4",
            headers={"Content-Disposition": f"attachment; filename=detected_{task_id}.mp4"}
        )

    @app.get("/models")
    async def list_models():
        current_id = manager.get_info_safe().get("id", "")
        models = []
        for mid, info in MODEL_REGISTRY.items():
            entry = {
                "id": mid, "name": info["name"],
                "family": info["family"], "type": info["type"],
                "params": info["params"], "flops": info.get("flops", ""),
                "scenario": info["scenario"], "classes": info["classes"],
            }
            if "class_names" in info:
                entry["class_names"] = info["class_names"]
            if "mAP50" in info:
                entry["mAP50"] = info["mAP50"]
            if "speed_gpu" in info:
                entry["speed_gpu"] = info["speed_gpu"]
            models.append(entry)
        return {"success": True, "current_id": current_id, "models": models}

    @app.get("/models/current")
    async def current_model():
        info = manager.get_info_safe()
        return {"success": True, "model": info}

    @app.post("/models/switch")
    async def switch_model(req: SwitchRequest):
        try:
            loop = asyncio.get_event_loop()
            if req.model_id in MODEL_REGISTRY:
                result = await loop.run_in_executor(None, manager.switch, req.model_id)
            elif req.path:
                result = await loop.run_in_executor(None, manager.switch, req.path)
            else:
                return JSONResponse(
                    status_code=400,
                    content={"success": False, "error": f"未知模型ID: {req.model_id}"}
                )
            return result
        except Exception as e:
            return JSONResponse(
                status_code=500,
                content={"success": False, "error": str(e)}
            )

    # ── 摄像头实时检测 ──
    camera = CameraCapture(manager)

    # 静态资源：摄像头 HTML 组件（供 st.iframe 加载）
    _camera_html_path = Path(__file__).parent.parent / "assets" / "camera_component.html"
    if _camera_html_path.exists():
        _camera_html_content = _camera_html_path.read_text(encoding="utf-8")
    else:
        _camera_html_content = "<h1>camera_component.html 未找到</h1>"

    @app.get("/static/camera.html")
    async def static_camera_html():
        return HTMLResponse(content=_camera_html_content)

    @app.post("/camera/start")
    async def camera_start(req: CameraStartRequest):
        try:
            source = int(req.source) if req.source.isdigit() else req.source
            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(
                None, camera.start, source, req.confidence, req.skip
            )
            if not result.get("success", False):
                return JSONResponse(
                    status_code=400,
                    content=result
                )
            return result
        except Exception as e:
            return JSONResponse(status_code=500, content={"success": False, "error": str(e)})

    @app.post("/camera/stop")
    async def camera_stop():
        try:
            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(None, camera.stop)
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

        async def _ws_push():
            nonlocal _last_ws_activity
            while True:
                try:
                    frame = camera.get_frame()
                    cam_status = camera.status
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
                            "res_w": cam_status.get("res_w", 640),
                            "res_h": cam_status.get("res_h", 480),
                            "fps": round(fps, 1),
                            "confidence": cam_status["confidence"],
                            "skip": cam_status["skip"],
                            "running": cam_status["running"],
                            "dets": dets,
                            "counts": counts,
                        }
                        await ws.send_json(msg)
                        _last_ws_activity = time.time()
                    else:
                        await ws.send_json({
                            "type": "heartbeat",
                            "running": cam_status["running"],
                            "fps": round(cam_status["fps"], 1),
                        })
                    await asyncio.sleep(0.033)
                except Exception:
                    break

        push_task = asyncio.create_task(_ws_push())

        try:
            loop = asyncio.get_running_loop()
            while True:
                data = await ws.receive_text()
                _last_ws_activity = time.time()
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
                    await loop.run_in_executor(
                        None, camera.start, src,
                        cmd.get("confidence", 0.4), cmd.get("skip", 2)
                    )
                elif action == "stop":
                    await loop.run_in_executor(None, camera.stop)
        except WebSocketDisconnect:
            pass
        finally:
            push_task.cancel()
            # 5s watchdog：WS 断开后等待 5s，若期间无新连接则释放摄像头
            if camera._running:
                disconnect_time = time.time()
                await asyncio.sleep(5)
                # 如果 5s 内没有新 WS 连接活跃（简化：直接检查是否仍在运行）
                if camera._running and (time.time() - disconnect_time) >= 4.5:
                    loop2 = asyncio.get_running_loop()
                    await loop2.run_in_executor(None, camera.stop)

    return app


def run_server(host: str = "0.0.0.0", port: int = 8765,
               model_id: str = "custom_pepper_v26n"):
    print(f"[ModelServer] 加载模型 {model_id}...")
    t0 = time.perf_counter()
    manager = ModelManager(model_id)
    _ = manager.model  # eager warmup
    print(f"[ModelServer] 模型就绪 ({time.perf_counter() - t0:.1f}s)")
    app = create_app(manager)
    print(f"[ModelServer] listening on {host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    run_server()

