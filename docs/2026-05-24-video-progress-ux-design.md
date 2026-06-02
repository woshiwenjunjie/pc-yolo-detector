# 视频进度条 + 前端 UX 设计方案

> 2026-05-24

## 问题

当前视频检测是阻塞式的：上传视频 → 等待服务端处理全部帧 → 返回完整视频。大视频（>30秒）无任何进度反馈，用户只能看着 spinner 空等。

## 方案：三阶段异步进度模式

### 架构

```
Streamlit                         ModelServer
  │  POST /detect_video/start        │
  │  ──────────────────────────────> │  后台线程开始处理
  │  {task_id, frames_total}         │
  │  <────────────────────────────── │
  │                                  │
  │  GET /detect_video/progress/{id} │  (每500ms轮询)
  │  ──────────────────────────────> │
  │  {status, progress, current,     │
  │   frames_total}                  │
  │  <────────────────────────────── │
  │                                  │
  │  GET /detect_video/result/{id}   │  处理完毕
  │  ──────────────────────────────> │
  │  video/mp4 bytes                 │
  │  <────────────────────────────── │
```

### 服务端（detect_http.py）

**新增数据结构：** `_video_tasks: dict[str, VideoTask]`
- `VideoTask`: frames_total, current_frame, status (processing/done/error), output_path, error_msg
- 后台处理线程更新进度
- 30秒无访问后清理

**新增端点：**
- `POST /detect_video/start` — 接受视频+confidence，启动后台线程，返回 task_id
- `GET /detect_video/progress/{task_id}` — 返回当前进度
- `GET /detect_video/result/{task_id}` — 返回处理完成的视频文件（或 404 if still processing）

**原端点：** `POST /detect_video` 保留或删除（建议删除—功能被新端点替代）

### 客户端（detect_client.py）

**新增方法：**
- `detect_video_start(video_bytes, confidence) -> dict` — POST /detect_video/start
- `detect_video_progress(task_id) -> dict` — GET /detect_video/progress/{task_id}
- `detect_video_result(task_id) -> bytes` — GET /detect_video/result/{task_id}

### 前端（app.py）

**视频检测 Tab 流程：**
1. 用户上传视频 → 显示视频预览
2. 点击"开始检测" → POST /start → 获得 task_id
3. 每 500ms 轮询 GET /progress → 更新进度条（current_frame / frames_total）
4. 状态变为 done → GET /result → 显示检测结果视频
5. 错误处理：progress 返回 error → 显示错误信息

### 进度显示 UI

```
┌─────────────────────────────────────┐
│ 检测进度                            │
│ ████████████████░░░░░░░ 240/360    │
│ 66% · 剩余约 12 秒                  │
└─────────────────────────────────────┘
```

使用 `st.progress()` 显示进度条 + 文字说明当前帧数。

## 前端 UX 改进方向

1. **CSS 美化：** Bento Grid 呼吸感，柔和阴影，微交互动效
2. **状态反馈：** 处理中→完成→错误 三态分离，Toast 通知
3. **一致性：** 图片/视频模式共享侧栏模型和参数，结果区域风格统一
4. **错误处理：** 服务器断开重连提醒，超时友好提示
5. **布局优化：** 移动端适配，间距呼吸感，灰度使用 Restrained palette
