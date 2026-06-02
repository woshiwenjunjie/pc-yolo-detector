# 视频进度条 + 前端 UX 实现计划

> 7 个 Task，顺序执行

## Task 1: 服务端 — 进度缓存 + 后台线程 + 3 端点
**修改文件：** `detect_server/detect_http.py`
**依赖：** 无
- 新增 `_video_tasks: dict[str, VideoTask]` 字典 + 30s 清理机制
- 新增 `POST /detect_video/start` — 接受视频，启动后台线程，返回 `{task_id, frames_total}`
- 新增 `GET /detect_video/progress/{task_id}` — 返回 `{status, progress, current_frame, frames_total}`
- 新增 `GET /detect_video/result/{task_id}` — 返回 video/mp4 或 404
- 原 `POST /detect_video` 保留（不破坏兼容性）
- 使用线程锁保护共享进度字典

## Task 2: 客户端 — 新增三阶段方法
**修改文件：** `detect_server/detect_client.py`
**依赖：** Task 1
- 新增 `detect_video_start(video_bytes, confidence) -> dict`
- 新增 `detect_video_progress(task_id) -> dict`
- 新增 `detect_video_result(task_id) -> bytes`
- 使用 `_post` / `_get` 复用现有连接池

## Task 3: 前端 — 视频检测轮询进度模式
**修改文件：** `app.py`
**依赖：** Task 2
- 替换 `client.detect_video()` 阻塞模式为三阶段轮询
- 上传视频 → 预览 → 开始检测 → 轮询进度条 → 显示结果
- 使用 `st.progress()` + 文字显示 `current_frame / frames_total`
- 使用 `st.empty()` 占位 + 定时器轮询
- 支持取消检测

## Task 4: UI 风格美化
**修改文件：** `app.py`（CSS 部分）
**依赖：** 无
- 增加 Bento Grid 卡片呼吸阴影效果
- 调整颜色 palette：绿色主调（#15803D）+ 琥珀色辅助
- 按钮统一样式（圆角 + 悬停 + 点击动效）
- 进度条样式自定义
- 结果区域 KPI 卡片 hover 动效增强

## Task 5: 错误处理增强
**修改文件：** `app.py`
**依赖：** 无
- 视频检测过程网络断开 → 停止轮询 + 弹错误提示
- 模型切换失败 → 详细错误（含服务器返回信息）
- 图片解码失败 → 友好提示
- 服务器未就绪 → 全局 banner + 禁用检测按钮
- 超时保护（`_get`/`_post` timeout 已设，前端加兜底）

## Task 6: 状态反馈改进
**修改文件：** `app.py`
**依赖：** 无
- 检测中 → 完成 → 错误 三态分离视觉反馈
- Toast/alert 替代纯文字（Streamlit error/warning/info）
- 视频检测完成后自动使下载按钮高亮
- 模型切换成功后显示确认

## Task 7: 布局与交互优化
**修改文件：** `app.py`
**依赖：** 无
- 图片/视频模式切换保持状态（切换回来不丢失上次结果）
- 侧栏固定宽度优化
- 小屏幕（<768px）响应式调整
- 按钮加载态（spinner/disabled）统一
- 结果区域图片/视频容器尺寸一致
