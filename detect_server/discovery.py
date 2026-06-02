"""UDP + mDNS 设备发现服务"""
import json
import socket
import threading


DISCOVERY_PORT = 5001
DISCOVERY_MAGIC = b"GREENHOUSE_DISCOVER"


def _get_local_ip() -> str:
    """获取本机局域网 IP"""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.254.254.254", 1))
        ip = s.getsockname()[0]
    except Exception:
        ip = "127.0.0.1"
    finally:
        s.close()
    return ip


def start_discovery(http_port: int):
    """启动 UDP 发现 + mDNS 注册（后台线程）"""
    from zeroconf import Zeroconf, ServiceInfo

    hostname = socket.gethostname()
    local_ip = _get_local_ip()

    info = ServiceInfo(
        "_greenhouse-ai._tcp.local.",
        f"{hostname}._greenhouse-ai._tcp.local.",
        addresses=[socket.inet_aton(local_ip)],
        port=http_port,
        properties={"type": "ai-server", "hostname": hostname},
    )
    zc = Zeroconf()
    zc.register_service(info)
    print(f"[DISC] mDNS registered: {hostname}._greenhouse-ai._tcp.local. -> {local_ip}:{http_port}")

    def _udp_responder():
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("0.0.0.0", DISCOVERY_PORT))
        sock.settimeout(1)
        print(f"[DISC] UDP discovery listening on port {DISCOVERY_PORT}")
        while True:
            try:
                data, addr = sock.recvfrom(1024)
                if data.strip() == DISCOVERY_MAGIC:
                    resp = json.dumps({
                        "type": "ai-server",
                        "ip": local_ip,
                        "port": http_port,
                        "hostname": hostname,
                    })
                    sock.sendto(resp.encode(), addr)
                    print(f"[DISC] Responded to discovery from {addr[0]}")
            except socket.timeout:
                continue
            except Exception as e:
                print(f"[DISC] Error: {e}")

    t = threading.Thread(target=_udp_responder, daemon=True)
    t.start()
