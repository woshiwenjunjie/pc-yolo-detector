# 🌶️ PC YOLO Detector

> 辣椒温室大棚物联网系统的 PC 端视觉检测模块，基于 YOLO 深度学习模型，为 ESP32-S3 Master 提供 AI 推理能力。

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO-111F68?style=flat)](https://github.com/ultralytics/ultralytics)

---

## 📋 目录

- [功能特性](#-功能特性)
- [系统架构](#-系统架构)
- [快速开始](#-快速开始)
- [使用指南](#-使用指南)
- [模型支持](#-模型支持)
- [项目结构](#-项目结构)
- [关联项目](#-关联项目)

---

## ✨ 功能特性

| 检测模式 | 说明 | 技术亮点 |
|:--------:|------|----------|
| 📷 **图片检测** | 上传单张图片，实时画框标注 | OpenCV 纯画框，禁用 matplotlib 后台 |
| 🎬 **视频检测** | 上传视频文件，异步批量处理 | 后台线程 + 三段式进度轮询 + 30s 过期清理 |
| 📹 **摄像头检测** | 实时摄像头画面，WebSocket 推送 | 线程安全采集 + 跳帧控制 + 断线重连 |

**核心特性：**
- 🚀 **双进程隔离** — YOLO 推理在独立 FastAPI 进程，不阻塞 Streamlit 事件循环
- 📉 **带宽优化** — 客户端预缩小至 1920 长边再发送
- 🎨 **三态前端** — 空闲 → 检测中（进度条+取消）→ 完成（下载+重新检测）
- 🔧 **模型热切换** — 注册表懒加载，支持自定义/COCO 模型动态切换

---

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                      用户层 (Frontend)                       │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐  │
│  │  图片检测    │  │  视频检测    │  │     摄像头检测       │  │
│  │  (上传/拖拽) │  │  (进度轮询)  │  │  (WebSocket 实时帧)  │  │
│  └──────┬──────┘  └──────┬──────┘  └──────────┬──────────┘  │
│         └─────────────────┴────────────────────┘              │
│                         Streamlit (port 8501)                 │
└─────────────────────────────┬───────────────────────────────┘
                              │ HTTP/JSON
┌─────────────────────────────┴───────────────────────────────┐
│                    推理层 (Backend)                          │
│              FastAPI Model Server (port 8765)                │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐  │
│  │  图片推理    │  │  视频推理    │  │     摄像头推理       │  │
│  │  (同步)      │  │  (后台线程)  │  │  (守护线程+跳帧)     │  │
│  └──────┬──────┘  └──────┬──────┘  └──────────┬──────────┘  │
│         └─────────────────┴────────────────────┘              │
│              ┌─────────────────────────────┐                  │
│              │      Model Registry         │                  │
│              │  (懒加载 + 自动下载 + 缓存)   │                  │
│              └─────────────────────────────┘                  │
└─────────────────────────────────────────────────────────────┘
```

### 通信协议

| 链路 | 协议 | 数据格式 |
|------|------|----------|
| Streamlit ↔ FastAPI | HTTP REST | JSON / multipart |
| 摄像头实时流 | WebSocket | JSON base64 JPEG |

---

## 🚀 快速开始

### 环境要求

- Python 3.12+
- CUDA 12.4 (GPU 推理，可选)
- 8GB+ RAM

### 方式一：一键启动（推荐）

```bash
# Windows
run_oneclick.bat

# PowerShell
run_oneclick.ps1
```

### 方式二：手动启动

```bash
# 1. 创建虚拟环境
python -m venv .venv
.venv\Scripts\activate  # Windows

# 2. 安装依赖
pip install -r requirements.txt

# 3. 启动推理服务（终端1）
python -m detect_server.detect_http

# 4. 启动前端（终端2）
streamlit run app.py
```

### 访问地址

| 服务 | URL |
|------|-----|
| Streamlit 前端 | http://localhost:8501 |
| FastAPI 文档 | http://localhost:8765/docs |
| FastAPI 服务 | http://localhost:8765 |

---

## 📖 使用指南

### 图片检测

1. 在侧边栏选择 **"图片检测"** 模式
2. 拖拽或点击上传图片（支持 JPG/PNG）
3. 选择模型（默认 `custom_pepper_v26n`）
4. 调整置信度阈值（默认 0.25）
5. 点击 **"开始检测"**，结果实时显示

### 视频检测

1. 选择 **"视频检测"** 模式
2. 上传视频文件（支持 MP4/AVI/MOV）
3. 系统自动启动后台处理
4. 前端显示三段式进度条：
   - 🔄 解析中 → 📊 检测中 (N/M 帧) → ✅ 完成
5. 处理完成后可下载带标注的视频

### 摄像头检测

1. 选择 **"摄像头检测"** 模式
2. 点击 **"启动摄像头"**
3. 实时画面通过 WebSocket 推送至前端 Canvas
4. 支持功能：
   - 置信度滑块实时调节
   - 跳帧控制（1/2/3，降低 CPU 占用）
   - 一键截图保存

---

## 🧠 模型支持

### 已注册模型

| 模型 ID | 类型 | 类别数 | 大小 | 用途 |
|---------|:----:|:------:|:----:|------|
| `custom_pepper_v26n` | 自定义 | 5 | 5.4MB | **辣椒5类检测（默认）** |
| `custom_peppers_yolov8n` | 自定义 | 4 | 6.3MB | 彩椒4类检测 |
| `yolov8n` | 内置 | 80 | 6.3MB | COCO 通用轻量版 |
| `yolov8s` | 内置 | 80 | 22.5MB | COCO 通用标准版 |
| `yolov8m` | 内置 | 80 | 54.2MB | COCO 通用增强版 |
| `yolo26n` | 内置 | 80 | 5.4MB | COCO 通用（YOLOv26） |

### 辣椒5类检测详情

| 类别 | 说明 | 训练样本 |
|------|------|:--------:|
| `flower` | 辣椒花 | 123 |
| `chili` | 成熟辣椒 | 3,642 |
| `bell_pepper` | 彩椒 | 1,540 |
| `immature` | 未成熟辣椒 | 109 |
| `pedicle` | 辣椒梗 | 184 |

> **注意：** 模型权重文件（`.pt`）体积较大，未包含在仓库中。首次使用时会自动下载，或手动放置到 `weights/` 目录。

---

## 📁 项目结构

```
pc_yolo_detector/
├── app.py                          # Streamlit 前端主程序
├── requirements.txt                # Python 依赖
├── packages.txt                    # 系统依赖（apt）
├── run_oneclick.bat                # Windows 一键启动
├── run_oneclick.ps1                # PowerShell 一键启动
│
├── detect_server/                  # FastAPI 推理服务
│   ├── __init__.py
│   ├── detect_http.py              # HTTP API 主入口
│   ├── detect_client.py            # 客户端轮询逻辑
│   ├── camera.py                   # 摄像头采集引擎
│   ├── registry.py                 # 模型注册表
│   ├── detect_local.py             # 本地推理封装
│   ├── detect_serial.py            # 串口通信（MCU直连）
│   ├── discovery.py                # mDNS 服务发现
│   └── cli.py                      # 命令行接口
│
├── scripts/                        # 辅助脚本
│   ├── download_models.py          # 模型下载
│   └── start_server.py             # 服务启动
│
├── tests/                          # 测试
│   └── test_system.py              # 系统集成测试
│
├── assets/                         # 静态资源
│   └── camera_component.html       # 摄像头 HTML 组件
│
├── images/                         # 示例图片
│   └── default.jpg
│
├── weights/                        # 模型权重（.gitignore 忽略）
│   └── (自动下载或手动放置)
│
└── docs/                           # 设计文档
    ├── 2026-05-24-video-progress-ux-design.md
    ├── 2026-05-24-video-progress-ux-plan.md
    └── superpowers/
        ├── specs/2026-05-24-camera-detection-design.md
        └── plans/2026-05-24-camera-detection-implementation.md
```

---

## 🔌 API 端点

### 图片检测

```bash
# 上传图片检测
POST /detect
Content-Type: multipart/form-data

file: <图片文件>
model: "custom_pepper_v26n"  # 可选，默认第一个模型
conf: 0.25                    # 可选，置信度阈值
```

### 视频检测

```bash
# 启动视频检测任务
POST /detect_video/start
Content-Type: multipart/form-data

file: <视频文件>
model: "custom_pepper_v26n"
conf: 0.25

# 查询进度
GET /detect_video/progress/{task_id}

# 获取结果
GET /detect_video/result/{task_id}
```

### 摄像头控制

```bash
# 启动摄像头
POST /camera/start

# 停止摄像头
POST /camera/stop

# 查询状态
GET /camera/status

# WebSocket 实时帧流
WS /camera/ws
```

---

## 🛠️ 开发说明

### 添加自定义模型

在 `detect_server/registry.py` 中注册：

```python
register_model(ModelInfo(
    id="my_custom_model",
    name="My Custom Model",
    type=ModelType.CUSTOM,
    num_classes=3,
    path="weights/my_model.pt",
    auto_download_url="https://example.com/my_model.pt"
))
```

### 前端自定义样式

Streamlit 自定义 CSS 位于 `app.py` 的 `inject_custom_css()` 函数中，支持：
- Bento Grid 布局
- 进度条动画
- 响应式卡片

---

## 🔗 关联项目

| 项目 | 说明 | 地址 |
|------|------|------|
| **greenhouse-iot** | 完整温室大棚物联网系统（ESP32 固件 + 微信小程序） | [GitHub](https://github.com/woshiwenjunjie/greenhouse-iot) |
| pepper-unified-training | YOLO 模型训练项目（数据集 + 训练脚本） | 本地路径：`ai_severes/1-Projects/pepper-unified-training/` |

---

## 📄 许可证

[MIT License](LICENSE)

---

## 🙏 致谢

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) — 目标检测框架
- [Streamlit](https://streamlit.io/) — 数据应用前端框架
- [FastAPI](https://fastapi.tiangolo.com/) — 高性能 Web 框架

---

> 📧 问题反馈：请在 [Issues](https://github.com/woshiwenjunjie/pc-yolo-detector/issues) 页面提交
