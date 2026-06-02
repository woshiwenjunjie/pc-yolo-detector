"""CLI 入口 — 参数解析 + 模式派发"""
import argparse
from .registry import MODEL_REGISTRY, ModelManager
from .discovery import start_discovery
from .detect_local import detect_local
from .detect_serial import detect_serial
from .detect_http import create_app, run_server


def main():
    parser = argparse.ArgumentParser(description="上位机辣椒检测服务")
    parser.add_argument("--model", default="custom_pepper_v26n",
                        help="模型ID（注册表）或 .pt 文件路径")
    parser.add_argument("--list-models", action="store_true",
                        help="列出所有可用模型并退出")
    parser.add_argument("--port", default=None, help="串口 (如 COM3)")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--show", action="store_true", help="显示检测画面")
    parser.add_argument("--upload", default=None, help="本地图片检测")
    parser.add_argument("--http", action="store_true", help="启动 HTTP API 服务")
    parser.add_argument("--http-host", default="0.0.0.0")
    parser.add_argument("--http-port", type=int, default=5000)
    parser.add_argument("--device", default=None,
                        help="推理设备 (cuda:0 / cpu)，默认自动检测")
    args = parser.parse_args()

    if args.list_models:
        print("\n可用模型：")
        print(f"{'ID':<30} {'名称':<22} {'参数':<8} {'类型':<8} 场景")
        print("-" * 90)
        for mid, info in MODEL_REGISTRY.items():
            t = "内置" if info["type"] == "builtin" else "自定义"
            print(f"{mid:<30} {info['name']:<22} {info['params']:<8} {t:<8} {info['scenario']}")
        print()
        return

    from . import DEVICE as _dev
    if args.device:
        import detect_server; detect_server.DEVICE = args.device

    manager = ModelManager(args.model)

    if args.upload:
        detect_local(manager, args.upload)
    elif args.http:
        start_discovery(args.http_port)
        run_server(host=args.http_host, port=args.http_port, model_id=args.model)
    elif args.port:
        detect_serial(manager, args.port, args.baud, args.show)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
