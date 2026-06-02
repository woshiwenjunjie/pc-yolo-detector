"""预下载注册表中缺失的模型文件"""
from pathlib import Path
from ultralytics import YOLO

weights_dir = Path(__file__).resolve().parent.parent / "weights"
weights_dir.mkdir(exist_ok=True)

models = ["yolov8m", "yolov8l", "yolov8x", "yolo26s", "yolo26m", "yolo26l", "yolo26x"]
for m in models:
    path = weights_dir / (m + ".pt")
    print(f"[DL] {m}...", end=" ", flush=True)
    try:
        YOLO(str(path))
        print("OK")
    except Exception as e:
        print(f"ERR: {e}")
print("=== 全部完成 ===")
