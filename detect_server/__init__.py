"""detect_server 包 — 公共常量和可复用的检测参数"""
import torch

CLASS_NAMES = ["flower", "chili", "bell_pepper", "immature", "pedicle"]
CLASS_CN = {"flower": "花", "chili": "青椒", "bell_pepper": "甜椒", "fruit": "甜椒",
            "immature": "未熟果", "pedicle": "果柄",
            "Disease": "病害", "Physical Damage": "机械损伤", "Ripe": "成熟果", "Rot": "腐烂果", "Unripe": "未熟果"}
CLASS_EMOJI = {"flower": "🌸", "chili": "🌶️", "bell_pepper": "🫑", "fruit": "🫑",
               "immature": "🟢", "pedicle": "🌱",
               "Disease": "🧬", "Physical Damage": "💥", "Ripe": "✅", "Rot": "🧫", "Unripe": "🟢"}

IMG_SIZE = 640
CONF_THRESH = 0.25
IOU_THRESH = 0.45

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
