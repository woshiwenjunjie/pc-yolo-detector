"""启动模型服务器，给 run_oneclick.bat 使用"""
import sys
import os
import socket

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from detect_server.detect_http import run_server


def _check_port_available(host: str, port: int) -> bool:
    """检查端口是否可用（未被占用）。

    Windows 上 TIME_WAIT 状态的端口可以通过 SO_REUSEADDR 重用，
    但 LISTENING 状态的端口才是真正的占用。
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.settimeout(1)
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def _try_bind_with_reuse(host: str, port: int) -> bool:
    """尝试 bind 端口，Windows 上处理 TIME_WAIT 重用。"""
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
        sock.close()
        return True
    except OSError:
        return False


if __name__ == "__main__":
    HOST = os.environ.get("MODEL_SERVER_HOST", "0.0.0.0")
    PORT = int(os.environ.get("MODEL_SERVER_PORT", "8765"))

    # 启动前检查端口是否被占用
    # 先用 127.0.0.1 快速探测（避开 0.0.0.0 的权限问题）
    if not _try_bind_with_reuse("127.0.0.1", PORT):
        print(f"[ERR] 端口 {PORT} 已被占用，请等待 30-60 秒后重试")
        print(f"[INFO] 或手动终止占用该端口的进程: netstat -ano | findstr :{PORT}")
        sys.exit(2)

    try:
        run_server(host=HOST, port=PORT)
    except SystemExit:
        raise
    except Exception as e:
        print(f"[ERR] 模型服务器异常退出: {e}")
        sys.exit(1)
