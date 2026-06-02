"""🌶️ 辣椒温室 YOLO 检测 — Bento Grid 版（双进程架构）"""
import base64
import time
import streamlit as st
import streamlit.components.v1 as components
from pathlib import Path
from collections import Counter
from detect_server import CLASS_CN, CLASS_EMOJI
from detect_server.registry import MODEL_REGISTRY
from detect_server.detect_client import DetectClient, ModelServerError

st.set_page_config(page_title="辣椒温室 YOLO 检测", page_icon="🌶️", layout="wide")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;500;600;700&family=Fira+Sans:wght@300;400;500;600;700&display=swap');

    * { font-family: 'Fira Sans', -apple-system, sans-serif; }
    code, pre { font-family: 'Fira Code', monospace; }

    .stApp {
        background: #F0FDF4;
        background-image: radial-gradient(ellipse at 20% 50%, rgba(21,128,61,0.03) 0%, transparent 50%),
                          radial-gradient(ellipse at 80% 20%, rgba(202,138,4,0.03) 0%, transparent 50%);
    }
    .st-emotion-cache-1y4p8pa { padding: 1.5rem 1rem; }
    h1, h2, h3 { color: #14532D !important; font-weight: 600; }

    .bento {
        background: white; border-radius: 20px; padding: 1.25rem;
        box-shadow: 0 4px 12px rgba(21,128,61,0.06);
        border: 1px solid rgba(21,128,61,0.08);
        transition: all .3s cubic-bezier(.4,0,.2,1);
    }
    .bento:hover {
        box-shadow: 0 12px 32px rgba(21,128,61,0.10);
        transform: translateY(-1px);
    }

    .model-item {
        background: white; border-radius: 14px; padding: .75rem 1rem;
        margin: .3rem 0; border: 1.5px solid transparent;
        cursor: pointer; transition: all .25s ease;
        display: flex; align-items: center; gap: 10px;
    }
    .model-item:hover {
        border-color: #22C55E; background: #F0FDF4;
        box-shadow: 0 2px 8px rgba(34,197,94,0.12);
    }
    .model-item:active { transform: scale(0.98); }
    .model-item.active { border-color: #15803D; background: #F0FDF4; }
    .model-item .tag {
        font-size: .65rem; padding: 1px 7px; border-radius: 99px;
        font-weight: 600; flex-shrink: 0;
    }
    .tag-builtin { background: #DCFCE7; color: #15803D; }
    .tag-custom { background: #FEF3C7; color: #92400E; }

    .row-item {
        display:flex; align-items:center; gap:10px;
        background:white; border-radius:12px; padding:.6rem 1rem;
        margin:4px 0; border:1px solid rgba(21,128,61,0.10);
        transition: all .2s ease;
    }
    .row-item:hover {
        background: #F0FDF4; border-color: #22C55E;
    }

    .kpi {
        background: white; border-radius: 16px; padding: 1rem;
        text-align: center; border: 1px solid rgba(21,128,61,0.10);
        transition: all .25s ease;
    }
    .kpi:hover {
        box-shadow: 0 4px 16px rgba(21,128,61,0.08);
        transform: translateY(-2px);
    }
    .kpi .num { font-size: 1.6rem; font-weight: 700; color: #15803D; }
    .kpi .lbl { font-size: .75rem; color: #6B7280; letter-spacing: .02em; }

    .badge-pill {
        display: inline-flex; align-items: center; gap: 4px;
        font-size: .72rem; padding: 2px 10px; border-radius: 99px;
        background: #F0FDF4; color: #15803D;
        border: 1px solid rgba(21,128,61,0.12);
    }

    .current-card {
        background: linear-gradient(135deg, #F0FDF4, #DCFCE7);
        border-radius: 16px; padding: .9rem;
        border: 1px solid rgba(21,128,61,0.12);
    }

    .stSlider > div > div > div { background: #15803D !important; }
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #22C55E, #15803D) !important;
        height: 8px !important;
        border-radius: 4px !important;
        transition: width 0.3s ease !important;
    }

    .result-card {
        background: #FAFAFA;
        border-radius: 20px; padding: 1.25rem;
        border: 1px solid #E5E7EB;
    }

    @keyframes pulse-dot {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.4; }
    }
    .pulse-dot {
        display: inline-block;
        animation: pulse-dot 1.2s ease-in-out infinite;
    }

    button:disabled {
        opacity: 0.5; cursor: not-allowed;
    }

    @media (max-width: 768px) {
        .st-emotion-cache-1y4p8pa { padding: 0.75rem 0.5rem; }
        .bento { padding: 0.75rem; border-radius: 14px; }
        h1 { font-size: 1.4rem !important; }
    }

    .stat-bar {
        height: 6px; border-radius: 3px; background: #E5E7EB; overflow: hidden;
        margin-top: 2px;
    }
    .stat-bar-fill {
        height: 100%; border-radius: 3px;
        background: linear-gradient(90deg, #22C55E, #15803D);
        transition: width .5s ease;
    }

    .stButton > button {
        border-radius: 12px !important;
        font-weight: 600 !important;
        transition: all .25s ease !important;
    }
    .stButton > button:active { transform: scale(0.97) !important; }

    .stRadio {
        background: white; border-radius: 14px; padding: 4px;
        border: 1px solid rgba(21,128,61,0.12);
        display: inline-flex; width: auto;
    }
    .stRadio > div {
        gap: 2px !important; display: flex !important;
        flex-direction: row !important;
    }
    .stRadio label {
        border-radius: 10px !important; padding: 5px 22px !important;
        transition: all .25s ease !important;
        background: transparent !important;
        color: #6B7280 !important; font-weight: 500 !important;
        font-size: .85rem !important;
        border: none !important;
        cursor: pointer;
    }
    .stRadio label:hover {
        background: #F0FDF4 !important; color: #15803D !important;
    }
    .stRadio label[data-selected="true"],
    .stRadio div[data-testid="stRadio"] label:has(input:checked) {
        background: #15803D !important; color: white !important;
        font-weight: 600 !important;
        box-shadow: 0 2px 8px rgba(21,128,61,0.20);
    }

    .st-emotion-cache-1aehpvj { border-radius: 12px; }

    #MainMenu {visibility: hidden;} footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ── Slot 渲染函数（右列可扩展面板） ──────────────────────

def _slot_thumbnail(img_bytes, img_name=None, file_size_kb=None):
    """原图缩略面板"""
    with st.expander("📷 原图对比", expanded=True):
        st.image(img_bytes, width='stretch')
        if img_name:
            label = img_name
            if file_size_kb:
                label += f"（{file_size_kb:.0f} KB）"
            st.caption(label)

def _slot_kpi(dets):
    """关键指标面板"""
    with st.expander("📊 关键指标", expanded=True):
        total = len(dets)
        avg_conf = sum(d["score"] for d in dets) / total if total else 0
        a, b = st.columns(2)
        a.metric("检测总数", total)
        b.metric("平均置信度", f"{avg_conf:.0%}")

def _slot_class_detail(dets):
    """分类明细面板（含进度条）"""
    with st.expander("📋 分类明细", expanded=True):
        counter = Counter(d.get("class_id") for d in dets)
        names = {d["class_id"]: d["label"] for d in dets}
        total = len(dets)
        for cid, cnt in counter.most_common():
            lb = names.get(cid, f"#{cid}")
            cn = CLASS_CN.get(lb, lb)
            emoji = CLASS_EMOJI.get(lb, "🔍")
            scores = [d["score"] for d in dets if d["class_id"] == cid]
            avg = sum(scores) / len(scores)
            pct = cnt / total
            st.markdown(
                f"""<div style="margin:8px 0;">
                <div style="display:flex;align-items:center;gap:8px;margin-bottom:3px;">
                    <span>{emoji}</span>
                    <span style="flex:1;font-weight:500;font-size:.9rem;">{cn}</span>
                    <strong style="font-size:.9rem;">{cnt}</strong>
                    <span class="badge-pill">{avg:.0%}</span>
                </div>
                <div class="stat-bar">
                    <div class="stat-bar-fill" style="width:{pct*100:.0f}%"></div>
                </div>
                </div>""",
                unsafe_allow_html=True,
            )

# ── 未来扩展插槽模板 ──
# def _slot_confidence_histogram(all_scores):
#     """置信度分布直方图"""
#     with st.expander("📈 置信度分布", expanded=False):
#         import plotly.express as px
#         fig = px.histogram(x=all_scores, nbins=10,
#                            labels={"x": "置信度", "y": "个数"},
#                            color_discrete_sequence=["#22C55E"])
#         fig.update_layout(margin=dict(l=10,r=10,t=10,b=10), height=200)
#         st.plotly_chart(fig, use_container_width=True)
#
# def _slot_batch_export(dets, img_name):
#     """批量操作"""
#     with st.expander("⚙️ 批量操作", expanded=False):
#         if st.button("导出 CSV 结果"):
#             ...

st.title("🌶️ 辣椒温室大棚 · AI 视觉检测")
st.markdown(
    '<p style="color:#86868B;margin:-.8rem 0 1.5rem 0;">'
    "上传图片，智能识别五种辣椒生长状态</p>",
    unsafe_allow_html=True,
)

# 全局 HTTP 客户端
client = DetectClient()

# 连接检查 + 当前模型信息
try:
    health = client.health()
    cur_id = health.get("current_model", "")
    ok = True
except ModelServerError:
    health = {}
    cur_id = ""
    ok = False
    st.error("⚠️ 模型服务器未就绪，部分功能不可用")

# 模型切换消息（上一轮 callback 存入）
if msg := st.session_state.pop("_model_msg", None):
    st.success(msg)

# ── 侧栏 ──
with st.sidebar:
    st.markdown("### 🎯 模型")

    for key, info in [(k, MODEL_REGISTRY[k]) for k in MODEL_REGISTRY if MODEL_REGISTRY[k]["type"] == "custom"]:
        is_active = cur_id == key
        st.markdown(
            f"""<div class="model-item{" active" if is_active else ""}"
                 style="background:#FEFCE8;border-color:#CA8A04;">
            <div style="flex:1;min-width:0;">
                <strong style="font-size:.9rem;">{info['name']}</strong>
                <span class="tag tag-custom">自训练</span>
                <div style="font-size:.72rem;color:#86868B;">
                    {info.get('params','')} · mAP{info.get('mAP50','?')}
                </div>
                <div style="font-size:.7rem;color:#92400E;">{info.get('scenario','')}</div>
            </div></div>""",
            unsafe_allow_html=True,
        )
        if not is_active and ok:
            if st.button("选择", key=f"m_{key}"):
                with st.spinner(f"切换模型 {info['name']}..."):
                    try:
                        client.switch_model(key)
                        st.session_state._model_msg = f"已切换到 {info['name']}"
                    except ModelServerError as e:
                        st.session_state._model_msg = None
                        st.error(str(e))
                st.session_state._model_rerun = True
        elif is_active:
            st.caption("✓ 使用中")

    st.markdown(
        '<div style="font-size:.72rem;color:#86868B;margin:.8rem 0 .2rem 0;">'
        "内置通用模型（COCO 80类）</div>",
        unsafe_allow_html=True,
    )
    for fam, meta in [("yolov8", "⚡"), ("yolo26", "🚀")]:
        items = [(k, v) for k, v in MODEL_REGISTRY.items()
                 if v["family"] == fam and v["type"] != "custom"]
        if not items:
            continue
        expanded = any(k == cur_id for k, _ in items)
        with st.expander(f"{meta} {fam.upper()}", expanded=expanded):
            for key, info in items:
                is_active = key == cur_id
                params = info.get("params", "")
                st.markdown(
                    f"""<div class="model-item{" active" if is_active else ""}">
                    <div style="flex:1;min-width:0;">
                        <strong style="font-size:.9rem;">{info['name']}</strong>
                        <span class="tag tag-builtin">通用</span>
                        <div style="font-size:.72rem;color:#86868B;">
                            {params} · {info.get('scenario','')}
                        </div>
                    </div></div>""",
                    unsafe_allow_html=True,
                )
                if not is_active and ok:
                    if st.button("选择", key=f"m_{key}"):
                        with st.spinner(f"切换模型 {info['name']}..."):
                            try:
                                client.switch_model(key)
                                st.session_state._model_msg = f"已切换到 {info['name']}"
                            except ModelServerError as e:
                                st.session_state._model_msg = None
                                st.error(str(e))
                        st.session_state._model_rerun = True
                else:
                    st.caption("✓ 使用中")

    st.markdown("---")
    st.markdown("### 🎛️ 参数")
    confidence = st.slider("置信度阈值", 5, 100, 40) / 100

    if ok:
        hi = health
        st.markdown("---")
        st.markdown(
            f"""<div class="current-card">
            <div style="font-size:.7rem;color:#6B7280;">当前模型</div>
            <div style="font-weight:600;color:#14532D;">{hi.get("name","?")}</div>
            <div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:6px;">
                <span class="badge-pill">{hi.get("params","?")}</span>
                <span class="badge-pill">{hi.get("flops","?")}</span>
                {f'<span class="badge-pill">mAP {hi["mAP50"]}</span>' if hi.get("mAP50") else ""}
            </div></div>""",
            unsafe_allow_html=True,
        )

# ── 模式切换 ──
mode = st.radio("选择模式", ["图片检测", "视频检测", "摄像头检测"], horizontal=True, label_visibility="collapsed")

# ── 图片模式 ──
if mode == "图片检测":
    if st.session_state.pop("camera_on", False):
        try:
            client.camera_stop()
        except ModelServerError:
            pass

    # ── 通栏上传器 ──
    source_img = st.file_uploader("上传图片", type=("jpg", "jpeg", "png", "bmp", "webp"),
                                  label_visibility="collapsed", key="uploader")
    if source_img is not None:
        st.session_state.img_bytes = source_img.getvalue()
        st.session_state.img_name = source_img.name
    elif "img_bytes" not in st.session_state:
        default_img = Path(__file__).parent / "images" / "default.jpg"
        if default_img.exists():
            st.session_state.img_bytes = default_img.read_bytes()
            st.session_state.img_name = "default.jpg"

    img_bytes = st.session_state.get("img_bytes")
    img_name = st.session_state.get("img_name", "")

    # ── 提前推理（两列共享结果） ──
    dets, annotated_b64, detect_error = [], None, None
    if img_bytes is not None and ok:
        with st.spinner("AI 分析中..."):
            try:
                result = client.detect(img_bytes, confidence)
                dets = result.get("detections", [])
                annotated_b64 = result.get("annotated", "")
            except ModelServerError as e:
                detect_error = str(e)

    if img_bytes is not None:
        col_main, col_side = st.columns([3, 2], gap="large")

        with col_main:
            st.markdown("""<div class="bento"><h3 style="margin:0 0 .5rem 0;">检测结果</h3>""",
                        unsafe_allow_html=True)
            if detect_error:
                st.error(f"检测失败: {detect_error}")
            elif annotated_b64:
                st.image(base64.b64decode(annotated_b64), width='stretch')
            elif not ok:
                st.warning("⚠️ 模型服务器离线，请连接后重试")
            elif dets is not None:
                st.info("等待检测...")
            st.markdown("</div>", unsafe_allow_html=True)

        with col_side:
            _slot_thumbnail(img_bytes, img_name, len(img_bytes) / 1024)
            if dets:
                _slot_kpi(dets)
                _slot_class_detail(dets)
            elif detect_error:
                st.error("检测出错")
            elif not ok:
                st.info("服务器离线")
            else:
                st.info("上传图片后自动检测")
    else:
        st.info("请上传一张图片")

# ── 视频模式 ──
elif mode == "视频检测":
    if st.session_state.pop("camera_on", False):
        try:
            client.camera_stop()
        except ModelServerError:
            pass
    st.markdown("""<div class="bento"><h3 style="margin:0 0 .5rem 0;">视频检测</h3>""",
                unsafe_allow_html=True)

    video_file = st.file_uploader("上传 MP4 视频", type=["mp4"],
                                  label_visibility="collapsed", key="video_uploader")

    if video_file is not None:
        prev_name = st.session_state.get("video_name")
        if prev_name is not None and prev_name != video_file.name:
            st.session_state.pop("video_result", None)
            st.session_state.pop("video_task_id", None)
        st.session_state.video_name = video_file.name
        st.session_state.video_bytes = video_file.getvalue()
    elif "video_bytes" in st.session_state:
        pass

    has_task = "video_task_id" in st.session_state
    has_result = st.session_state.get("video_result") is not None

    # ── State B: 检测中 ──
    if has_task:
        task_id = st.session_state.video_task_id
        try:
            prog = client.detect_video_progress(task_id)
            st.session_state._video_poll_retries = 0
            status = prog.get("status", "processing")
            current = prog.get("current_frame", 0)
            total = prog.get("frames_total", 1)
            pct = current / max(total, 1)

            st.markdown(
                '<div style="display:flex;align-items:center;gap:6px;margin-bottom:4px;">'
                '<span class="pulse-dot">⏳</span>'
                '<span style="font-size:.9rem;color:#15803D;font-weight:500;">检测中...</span></div>',
                unsafe_allow_html=True)
            st.progress(pct, text=f"{current} / {total} 帧 · {int(pct * 100)}%")

            if status == "done":
                try:
                    result_bytes = client.detect_video_result(task_id)
                except ModelServerError as e:
                    st.error(f"获取检测结果失败: {e}")
                    del st.session_state.video_task_id
                    st.rerun()
                st.session_state.video_result = result_bytes
                del st.session_state.video_task_id
                st.toast("✅ 视频检测完成！", icon="🎉")
                st.success("✅ 视频检测完成！")
                st.rerun()
            elif status == "error":
                st.error(f"检测失败: {prog.get('error_msg', '未知错误')}")
                del st.session_state.video_task_id
                st.rerun()
            else:
                if st.button("取消", use_container_width=True, key="cancel_video"):
                    del st.session_state.video_task_id
                    st.rerun()
                time.sleep(0.5)
                st.rerun()
        except ModelServerError as e:
            retries = st.session_state.get("_video_poll_retries", 0) + 1
            st.session_state._video_poll_retries = retries
            if retries < 3:
                st.warning(f"进度查询超时，重试中 ({retries}/3)...")
                time.sleep(1.0)
                st.rerun()
            else:
                st.error(f"检测失败: {e}")
                if "video_task_id" in st.session_state:
                    del st.session_state.video_task_id
                st.session_state.pop("_video_poll_retries", None)
                st.rerun()

    # ── State C: 检测完成 ──
    elif has_result:
        st.video(st.session_state.video_result)
        vname = st.session_state.get("video_name", "output.mp4")
        st.download_button(
            "📥 下载检测结果视频",
            data=st.session_state.video_result,
            file_name="detected_" + vname,
            mime="video/mp4",
            use_container_width=True,
            type="primary",
        )
        if st.button("重新检测", use_container_width=True):
            st.session_state.pop("video_result", None)
            st.rerun()

    # ── State A: 空闲 ──
    elif "video_bytes" in st.session_state:
        st.video(st.session_state.video_bytes)
        if not ok:
            st.caption("⚠️ 服务器离线，检测不可用")
        if st.button("🚀 开始检测", type="primary", use_container_width=True, disabled=not ok):
            try:
                result = client.detect_video_start(st.session_state.video_bytes, confidence)
                st.session_state.video_task_id = result["task_id"]
                st.rerun()
            except ModelServerError as e:
                st.error(f"检测失败: {e}")

    # ── 无视频 ──
    else:
        st.info("请上传一个 MP4 视频文件")

    st.markdown("</div>", unsafe_allow_html=True)

# ── 摄像头模式 ──
elif mode == "摄像头检测":
    colL, colR = st.columns([3, 1], gap="large")

    with colL:
        st.markdown("""<div class="bento"><h3 style="margin:0 0 .5rem 0;">实时检测</h3>""",
                    unsafe_allow_html=True)
        html_path = Path(__file__).parent / "assets" / "camera_component.html"
        if html_path.exists():
            html_content = html_path.read_text(encoding="utf-8")
            components.html(html_content, height=550)
        else:
            st.warning("camera_component.html 未找到")
        st.markdown("</div>", unsafe_allow_html=True)

    with colR:
        st.markdown("""<div class="bento"><h3 style="margin:0 0 .5rem 0;">控制</h3>""",
                    unsafe_allow_html=True)
        source = st.text_input("摄像头来源", value=st.session_state.get("camera_source", "0"),
                               help="数字=本地摄像头ID, rtsp://...=网络流")
        st.session_state.camera_source = source

        if not st.session_state.get("camera_on", False):
            if st.button("📷 打开摄像头", use_container_width=True, type="primary",
                         disabled=not ok):
                parsed = int(source) if source.isdigit() else source
                try:
                    result = client.camera_start(source=str(parsed), confidence=confidence, skip=2)
                    if result.get("success"):
                        st.session_state.camera_on = True
                        st.rerun()
                    else:
                        msg = result.get("error", "未知错误")
                        hints = result.get("hints", [])
                        err_text = f"打开摄像头失败: {msg}"
                        if hints:
                            hint_lines = "\n".join(f"- {h}" for h in hints)
                            err_text += f"\n\n排查建议:\n{hint_lines}"
                        st.error(err_text)
                except ModelServerError as e:
                    st.error(f"打开摄像头失败: {e}")
        else:
            cam_status = {}
            try:
                cam_status = client.camera_status()
            except ModelServerError:
                pass

            if cam_status.get("running"):
                st.success(f"● 检测中  FPS: {cam_status.get('fps', '—')}")
            else:
                st.warning("○ 已停止")

            if st.button("⏹ 关闭摄像头", use_container_width=True):
                try:
                    client.camera_stop()
                except ModelServerError as e:
                    st.error(f"关闭失败: {e}")
                st.session_state.camera_on = False
                st.rerun()

        st.markdown("</div>", unsafe_allow_html=True)

# ── KPI 行 ──
has_result = st.session_state.get("img_bytes") is not None or st.session_state.get("video_result") is not None
if has_result and ok:
    st.markdown("---")
    hi = health
    a, b, c, d = st.columns(4)
    with a:
        st.markdown(
            f'<div class="kpi"><div class="num">{hi.get("params","?")}</div>'
            '<div class="lbl">模型规模</div></div>', unsafe_allow_html=True)
    with b:
        flops = hi.get("flops", "?")
        st.markdown(
            f'<div class="kpi"><div class="num">{flops}</div>'
            '<div class="lbl">算力需求</div></div>', unsafe_allow_html=True)
    with c:
        n = len(hi.get("classes", []))
        st.markdown(
            f'<div class="kpi"><div class="num">{n}</div>'
            '<div class="lbl">识别类别</div></div>', unsafe_allow_html=True)
    with d:
        speed = hi.get("speed_gpu", "—")
        st.markdown(
            f'<div class="kpi"><div class="num">{speed}</div>'
            '<div class="lbl">推理速度</div></div>', unsafe_allow_html=True)

# 延迟 rerun（确保所有 widget 先完成渲染再触发，避免中断视频区状态）
if st.session_state.pop("_model_rerun", False):
    st.rerun()
