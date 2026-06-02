"""串口循环检测模式"""
import time
import struct
import numpy as np
from . import IMG_SIZE, IOU_THRESH, DEVICE


def detect_serial(manager, port, baud, show):
    """串口循环检测服务
    输入协议: AA BB | 4B length(little-endian) | JPEG (来自 ESP32 串口摄像头)
    输出协议: encode_results() 帧格式 (AA | func | 2B len | payload | CRC16 | 55)
    """
    import cv2; import serial
    ser = serial.Serial(port, baud, timeout=5)
    print(f"[OK] 串口已打开: {port} @ {baud}bps")
    info = manager.info
    print(f"[OK] 模型: {info.get('name', info['id'])} | device={DEVICE} | imgsz={IMG_SIZE}")
    frame_count = 0
    total_infer_ms = 0.0
    while True:
        b = ser.read(1)
        if b != b"\xAA":
            continue
        if ser.read(1) != b"\xBB":
            continue
        hdr = ser.read(4)
        length = struct.unpack("<I", hdr)[0]
        if length > 500 * 1024:
            print(f"[WARN] 帧过长: {length}, 跳过")
            continue
        img_data = ser.read(length)
        if len(img_data) < length:
            print(f"[WARN] 帧不完整: {len(img_data)}/{length}")
            continue
        img = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        t0 = time.perf_counter()
        results = manager.model(img, conf=manager.conf_thresh, iou=IOU_THRESH, imgsz=IMG_SIZE, device=DEVICE)
        dt = (time.perf_counter() - t0) * 1000
        frame_count += 1
        total_infer_ms += dt
        n_dets = len(results[0].boxes)
        print(f"[#{frame_count}] {n_dets} dets, {dt:.1f}ms "
              f"(avg: {total_infer_ms/frame_count:.1f}ms)")
        frame = encode_results(results)
        ser.write(frame)
        if show:
            annotated = results[0].plot()
            cv2.imshow("上位机检测", annotated)
            if cv2.waitKey(1) == ord("q"):
                break
