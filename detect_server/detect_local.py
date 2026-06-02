"""本地图片检测模式"""
import time
from pathlib import Path
from . import IMG_SIZE, IOU_THRESH, DEVICE


def detect_local(manager, image_path):
    """本地图片检测 + 打印/保存结果"""
    import cv2; img = cv2.imread(image_path)
    if img is None:
        print(f"[ERR] 无法读取图片: {image_path}")
        return
    t0 = time.perf_counter()
    results = manager.model(img, conf=manager.conf_thresh, iou=IOU_THRESH, imgsz=IMG_SIZE, device=DEVICE)
    dt = (time.perf_counter() - t0) * 1000
    dets = results[0].boxes
    print(f"[OK] {Path(image_path).name} — {len(dets)} 个目标, {dt:.1f}ms")
    for box in dets:
        cls_id = int(box.cls[0])
        cls_name = manager.class_names[cls_id]
        conf = float(box.conf[0])
        print(f"  -> {cls_name}: {conf:.1%}")
    annotated = results[0].plot()
    out_path = Path(image_path).parent / f"detected_{Path(image_path).name}"
    try:
        cv2.imshow(f"检测结果 — {Path(image_path).name}", annotated)
        cv2.waitKey(0)
    except cv2.error:
        cv2.imwrite(str(out_path), annotated)
        print(f"[OK] 无 GUI 环境，结果已保存到: {out_path}")
