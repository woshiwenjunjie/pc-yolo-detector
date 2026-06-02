"""模型注册表与管理 — MODEL_REGISTRY + resolve_model + ModelManager"""
import threading
from pathlib import Path
from . import CLASS_NAMES, CONF_THRESH


MODEL_REGISTRY = {
    # === 内置 YOLOv8 系列 (COCO 80类) ===
    "yolov8n": {
        "name": "YOLOv8n", "family": "yolov8", "type": "builtin",
        "params": "3.2M", "flops": "8.7 GFLOPs",
        "speed_gpu": "~2ms", "speed_cpu": "~50ms",
        "scenario": "轻量级实时检测，适合边缘设备",
        "classes": 80, "default_conf": 0.25,
    },
    "yolov8s": {
        "name": "YOLOv8s", "family": "yolov8", "type": "builtin",
        "params": "11.2M", "flops": "28.6 GFLOPs",
        "speed_gpu": "~3ms", "speed_cpu": "~90ms",
        "scenario": "中等规模，精度与速度均衡",
        "classes": 80, "default_conf": 0.25,
    },
    "yolov8m": {
        "name": "YOLOv8m", "family": "yolov8", "type": "builtin",
        "params": "25.9M", "flops": "78.9 GFLOPs",
        "speed_gpu": "~6ms", "speed_cpu": "~200ms",
        "scenario": "较高精度，适合服务器端",
        "classes": 80, "default_conf": 0.25,
    },
    "yolov8l": {
        "name": "YOLOv8l", "family": "yolov8", "type": "builtin",
        "params": "43.7M", "flops": "165.2 GFLOPs",
        "speed_gpu": "~10ms", "speed_cpu": "~400ms",
        "scenario": "高精度，适合高性能 GPU",
        "classes": 80, "default_conf": 0.25,
    },
    "yolov8x": {
        "name": "YOLOv8x", "family": "yolov8", "type": "builtin",
        "params": "68.2M", "flops": "257.8 GFLOPs",
        "speed_gpu": "~12ms", "speed_cpu": "~800ms",
        "scenario": "最高精度，适合离线批量检测",
        "classes": 80, "default_conf": 0.25,
    },
    # === 内置 YOLOv26 系列 (COCO 80类) ===
    "yolo26n": {
        "name": "YOLOv26n", "family": "yolo26", "type": "builtin",
        "params": "2.5M", "flops": "5.8 GFLOPs",
        "speed_gpu": "~1.5ms", "speed_cpu": "~40ms",
        "scenario": "最新架构，超轻量，适合移动端",
        "classes": 80, "default_conf": 0.25,
    },
    "yolo26s": {
        "name": "YOLOv26s", "family": "yolo26", "type": "builtin",
        "params": "7.2M", "flops": "21.6 GFLOPs",
        "speed_gpu": "~2.5ms", "speed_cpu": "~70ms",
        "scenario": "轻量级，适合实时视频流",
        "classes": 80, "default_conf": 0.25,
    },
    "yolo26m": {
        "name": "YOLOv26m", "family": "yolo26", "type": "builtin",
        "params": "19.4M", "flops": "67.2 GFLOPs",
        "speed_gpu": "~5ms", "speed_cpu": "~180ms",
        "scenario": "精度与速度均衡的通用模型",
        "classes": 80, "default_conf": 0.25,
    },
    "yolo26l": {
        "name": "YOLOv26l", "family": "yolo26", "type": "builtin",
        "params": "34.3M", "flops": "138.4 GFLOPs",
        "speed_gpu": "~9ms", "speed_cpu": "~350ms",
        "scenario": "高精度检测，适合离线分析",
        "classes": 80, "default_conf": 0.25,
    },
    "yolo26x": {
        "name": "YOLOv26x", "family": "yolo26", "type": "builtin",
        "params": "57.8M", "flops": "227.6 GFLOPs",
        "speed_gpu": "~11ms", "speed_cpu": "~700ms",
        "scenario": "极致精度，适合科研与批量推理",
        "classes": 80, "default_conf": 0.25,
    },
    # === 自定义训练模型 ===
    "custom_chili_v26m": {
        "name": "辣椒成熟度-YOLOv26m", "family": "yolo26", "type": "custom",
        "path": "weights/chili_yolo26m_best.pt",
        "params": "19.4M", "flops": "67.2 GFLOPs",
        "speed_gpu": "~5ms", "speed_cpu": "~180ms",
        "classes": 5,
        "class_names": ["Disease", "Physical Damage", "Ripe", "Rot", "Unripe"],
        "scenario": "成熟度检测（病害/损伤/成熟/腐烂/未熟）",
        "default_conf": 0.25, "mAP50": 0.910,
    },
    "custom_pepper_v8n": {
        "name": "辣椒检测-YOLOv8n", "family": "yolov8", "type": "custom",
        "path": "weights/peppers_yolov8n_best.pt",
        "params": "6.3M", "flops": "8.7 GFLOPs",
        "classes": 4,
        "class_names": ["flower", "bell_pepper", "immature", "pedicle"],
        "scenario": "辣椒温室 YOLOv8n 基线模型",
        "default_conf": 0.25, "mAP50": 0.762,
    },
    "custom_pepper_v26n": {
        "name": "辣椒检测-YOLOv26n", "family": "yolo26", "type": "custom",
        "path": "weights/pepper_v26n_5cls_best.pt",
        "params": "2.5M", "flops": "5.8 GFLOPs",
        "classes": 5,
        "class_names": ["flower", "chili", "bell_pepper", "immature", "pedicle"],
        "scenario": "辣椒温室5类识别（花/青椒/彩椒/未熟/果柄）",
        "default_conf": 0.25, "mAP50": 0.585,
    },
    
}


def resolve_model(model_id_or_path: str) -> dict:
    """将注册表 ID 或文件路径解析为模型配置字典。"""
    if model_id_or_path in MODEL_REGISTRY:
        info = dict(MODEL_REGISTRY[model_id_or_path])
        info["id"] = model_id_or_path
        if info["type"] == "custom":
            info["path"] = str(Path(__file__).resolve().parent.parent / info["path"])
        else:
            info["path"] = str(Path(__file__).resolve().parent.parent / "weights" / (model_id_or_path + ".pt"))
        return info
    name = Path(model_id_or_path).stem
    return {
        "id": name, "name": name, "type": "custom",
        "path": model_id_or_path,
        "classes": len(CLASS_NAMES), "class_names": CLASS_NAMES,
        "default_conf": CONF_THRESH,
    }


class ModelManager:
    """线程安全的 YOLO 模型管理器，延迟加载模型（避免阻塞 Streamlit WebSocket）"""

    def __init__(self, model_id_or_path: str):
        self._lock = threading.Lock()
        self._info = resolve_model(model_id_or_path)
        path = self._info["path"]
        if not isinstance(path, str) or not Path(path).exists():
            raise FileNotFoundError(f"[ERR] 模型文件不存在: {path}")
        self._model = None  # 延迟加载，避免阻塞 Streamlit 初始连接

    @property
    def model(self):
        if self._model is None:
            from ultralytics import YOLO
            self._model = YOLO(self._info["path"])
            self._info["actual_classes"] = self._model.names
            print(f"[OK] 模型加载: {self._info.get('name', self._info['id'])}"
                  f" ({self._info['params']}, {self._info.get('flops', '?')})")
        return self._model

    @property
    def info(self) -> dict:
        return dict(self._info)

    @property
    def class_names(self) -> list:
        if self._model is not None:
            return self._info.get("class_names") or list(self._model.names.values())
        return self._info.get("class_names", [])

    @property
    def conf_thresh(self) -> float:
        return self._info.get("default_conf", CONF_THRESH)

    def switch(self, model_id_or_path: str) -> dict:
        """切换到新模型，失败时恢复旧模型"""
        new_info = resolve_model(model_id_or_path)
        from ultralytics import YOLO
        new_model = YOLO(new_info["path"])
        new_info["actual_classes"] = new_model.names
        with self._lock:
            old_model = self._model
            old_info = self._info
            self._model = new_model
            self._info = new_info
            del old_model
        name = new_info.get("name", new_info["id"])
        print(f"[OK] 模型切换: {name} ({new_info['params']}, {new_info.get('flops', '?')})")
        return {"success": True, "message": f"已切换到 {name}", "current_model": new_info}

    def get_info_safe(self) -> dict:
        with self._lock:
            return dict(self._info)
