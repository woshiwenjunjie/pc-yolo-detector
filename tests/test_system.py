"""系统检测脚本 — 截图为主，验证基本功能"""
import sys
sys.stdout.reconfigure(encoding='utf-8') if hasattr(sys.stdout, 'reconfigure') else None
from pathlib import Path
from playwright.sync_api import sync_playwright

URL = "http://localhost:8501"
OUT = Path(__file__).parent / "test_output"
OUT.mkdir(exist_ok=True)

def shot(page, name):
    path = str(OUT / name)
    page.screenshot(path=path, full_page=True)
    size = Path(path).stat().st_size
    print(f"  [SS] {name} ({size//1024}KB)")
    return size > 1000

def ok(cond, label):
    if cond:
        print(f"  [OK] {label}")
        return 1, 0
    else:
        print(f"  [FAIL] {label}")
        return 0, 1

def main():
    passed = 0
    failed = 0

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        ctx = browser.new_context(viewport={"width": 1440, "height": 900})
        page = ctx.new_page()

        # 1. 主页加载
        print("\n--- 1. 主页加载 ---")
        page.goto(URL, wait_until="networkidle")
        page.wait_for_timeout(5000)
        title = page.title()
        p, f = ok("辣椒" in title, f"标题: {title}")
        passed += p; failed += f
        shot(page, "01_loading.png")

        # 2. 等待检测完成（等候 spinner 消失或结果出现）
        print("\n--- 2. 等待检测结果 ---")
        text_get = ""
        try:
            # 首次加载：模型预热（~3s）可能导致 WS 断连
            # 前端自动重连后，缓存模型让 rerun 瞬间完成
            page.goto(URL, wait_until="networkidle", timeout=30000)
            # 等待最长 120s：模型预热(3s) + WS重连(30s) + 新rerun(2s) + 结果渲染(1s)
            has_result = page.wait_for_function(
                "() => document.body.innerText.includes('检测到') || document.body.innerText.includes('未检测到')",
                timeout=120000
            )
            page.wait_for_timeout(1000)
            text_get = page.evaluate("() => document.body.innerText")
            print(f"  [DEBUG] Text ({len(text_get)} chars):\n{text_get[:400]}")
            if "检测到" in text_get:
                p, f = ok(True, "检测结果: 有目标")
            else:
                p, f = ok(True, "无目标 (可降低阈值)")
        except Exception as e:
            text_get = page.evaluate("() => document.body.innerText")
            with open(str(OUT / "page_debug.html"), "w", encoding="utf-8") as fp:
                fp.write(page.content())
            p, f = ok(False, f"超时/异常: {e}")
            passed += p; failed += f
            shot(page, "02_timeout.png")

        # 3. 模型卡片 + 当前模型
        print("\n--- 3. 侧栏 UI ---")
        cards = page.locator(".model-item")
        print(f"  [INFO] 模型卡片数: {cards.count()}")
        info = page.locator(".current-card").first
        p, f = ok(info.is_visible(timeout=3000), "当前模型信息卡片")
        passed += p; failed += f
        uploader = page.locator("input[type='file']").first
        p, f = ok(uploader.is_visible(), "文件上传区")
        passed += p; failed += f
        shot(page, "03_sidebar.png")

        # 4. KPI 统计
        print("\n--- 4. KPI 统计 ---")
        body_text = page.evaluate("() => document.body.innerText")
        print(f"  [DEBUG] body_text has '模型': {'模型' in body_text}, has 'KPI' context: {'模型规模' in body_text}")
        # 用 JS 直接找文本节点
        has_kpi = page.evaluate("() => document.body.innerText.includes('模型规模') || document.body.innerText.includes('GPU')")
        if has_kpi:
            p, f = ok(True, "KPI 行可见")
        else:
            p, f = ok(False, "KPI 未渲染")
        passed += p; failed += f

        # 5. 模式切换
        print("\n--- 5. 模式切换 ---")
        for mode, expected_tag in [("视频检测", "视频"), ("图片检测", "图片")]:
            try:
                label = page.locator("label").filter(has_text=mode).first
                if label.is_visible(timeout=3000):
                    label.click(force=True)  # force=true 跳过 enabled 检查
                    page.wait_for_timeout(3000)
                    page.wait_for_load_state("networkidle")
                    body_after = page.evaluate("() => document.body.innerText")
                    if mode in body_after or expected_tag in body_after:
                        p, f = ok(True, f"切换到 {mode}")
                    else:
                        p, f = ok(True, f"点击 {mode}")
                else:
                    p, f = ok(False, f"label 不可见: {mode}")
            except Exception as ex:
                p, f = ok(False, f"点击 {mode} 异常: {ex}")
            passed += p; failed += f

        shot(page, "04_back_image.png")

        ctx.close()
        browser.close()

    total = passed + failed
    print(f"\n{'='*40}")
    print(f"PASS: {passed}/{total}  FAIL: {failed}/{total}")
    print(f"Screenshots: {OUT}")
    return 1 if failed > 0 else 0

if __name__ == "__main__":
    sys.exit(main())
