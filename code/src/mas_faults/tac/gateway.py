"""Narrow TAC service relays and a public-download proxy.

This trusted sidecar has no Docker socket or host mounts. It binds only inside
the per-run networks. Address resolution is pinned before opening a socket.
"""
from __future__ import annotations
import http.server
import ipaddress
import json
import select
import socket
import socketserver
import sys
import threading
import time
from urllib.parse import urlsplit
from .contracts import TACError, proxy_target


def relay(left: socket.socket, right: socket.socket, *, seconds: int = 900) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        ready, _, _ = select.select([left, right], [], [], min(5, deadline-time.monotonic()))
        for source in ready:
            data = source.recv(65536)
            if not data:
                return
            (right if source is left else left).sendall(data)


class ServiceServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self,*args,**kwargs):
        self.capacity = threading.BoundedSemaphore(32)
        super().__init__(*args,**kwargs)

    def process_request(self,request,address):
        request.settimeout(30)
        if not self.capacity.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request,address)
        except BaseException:
            self.capacity.release()
            raise

    def process_request_thread(self,*args):
        try:
            super().process_request_thread(*args)
        finally:
            self.capacity.release()


class ServiceRelay(socketserver.BaseRequestHandler):
    def handle(self):
        try:
            with socket.create_connection(self.server.destination, timeout=15) as remote:
                relay(self.request, remote)
        except (OSError, TimeoutError):
            return


class DownloadProxy(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass  # URLs may contain task/provider data; never log request headers.

    def target(self, host, port):
        if not isinstance(host,str) or host.lower().removesuffix(".") not in self.server.allowed_domains or port not in (80,443):
            raise TACError("proxy destination is not allowlisted")
        addresses = sorted({item[4][0] for item in socket.getaddrinfo(host,port,socket.AF_INET,socket.SOCK_STREAM)})
        address = proxy_target(host,port,self.server.allowed_domains,addresses)
        return socket.create_connection((address,port),timeout=20)

    def do_CONNECT(self):
        established = False
        try:
            if self.path.count(":") != 1:
                raise TACError("invalid CONNECT authority")
            host, raw_port = self.path.rsplit(":",1)
            port = int(raw_port)
            if port != 443:
                raise TACError("CONNECT supports HTTPS only")
            with self.target(host,port) as remote:
                self.send_response(200,"Connection established")
                self.end_headers()
                established = True
                relay(self.connection,remote)
        except (TACError,OSError,ValueError):
            self.close_connection = True
            if not established:
                try:
                    self.send_error(403,"Destination denied")
                except OSError:
                    pass

    def forward_download(self):
        try:
            url = urlsplit(self.path)
            if url.scheme != "http" or url.username or url.password or not url.hostname or (url.port or 80) != 80:
                raise TACError("invalid download URL")
            if self.headers.get("Content-Length") not in (None,"0") or self.headers.get("Transfer-Encoding"):
                raise TACError("download request body is not supported")
            with self.target(url.hostname,80) as remote:
                path = url.path or "/"
                if url.query:
                    path += "?"+url.query
                if any(char in path for char in "\r\n"):
                    raise TACError("invalid URL path")
                request = f"{self.command} {path} HTTP/1.1\r\nHost: {url.hostname}\r\nConnection: close\r\n"
                for name,value in self.headers.items():
                    if name.lower() not in {"host","connection","proxy-connection","proxy-authorization","transfer-encoding","content-length"}:
                        request += f"{name}: {value}\r\n"
                remote.sendall((request+"\r\n").encode("latin-1"))
                while True:
                    data = remote.recv(65536)
                    if not data:
                        break
                    self.connection.sendall(data)
                self.close_connection = True
        except (TACError,OSError,ValueError,UnicodeError):
            self.send_error(403,"Destination denied")
            self.close_connection = True

    do_GET = forward_download
    do_HEAD = forward_download


class ProxyServer(ServiceServer):
    def __init__(self,*args,**kwargs):
        self.server_name = "tac-download-proxy"
        self.server_port = args[0][1]
        super().__init__(*args,**kwargs)


class HostRelays:
    """Host-owned relays bind only the new Docker bridge IP, on random ports.

    This avoids touching host firewall/DNS settings and keeps existing service
    ports available. Only the isolated gateway container is allowed to reach
    these listener ports by its network-namespace policy.
    """
    def __init__(self,bind_ip,services,domains):
        self.servers = []
        self.mapping = {}
        for port,(host,target_port) in services.items():
            server = ServiceServer((bind_ip,0),ServiceRelay)
            server.destination = (host,target_port)
            self.mapping[port] = server.server_address[1]
            self.servers.append(server)
        proxy = ProxyServer((bind_ip,0),DownloadProxy)
        proxy.allowed_domains = tuple(name.lower().removesuffix(".") for name in domains)
        self.mapping[3128] = proxy.server_address[1]
        self.servers.append(proxy)
        for server in self.servers:
            threading.Thread(target=server.serve_forever,daemon=True).start()

    def close(self):
        for server in self.servers:
            server.shutdown()
            server.server_close()


def main() -> None:
    configuration = json.load(open(sys.argv[1]))
    servers = []
    for item in configuration["services"]:
        address = ipaddress.ip_address(item["host"])
        port, target = item["port"], item["target_port"]
        if type(port) is not int or type(target) is not int or not 1 <= port <= 65535 or not 1 <= target <= 65535:
            raise TACError("invalid service relay")
        server = ServiceServer(("0.0.0.0",port),ServiceRelay)
        server.destination = (str(address),target)
        servers.append(server)
    if not configuration.get("relay_only"):
        proxy = ProxyServer(("0.0.0.0",3128),DownloadProxy)
        proxy.allowed_domains = tuple(configuration["download_domains"])
        servers.append(proxy)
    for server in servers:
        threading.Thread(target=server.serve_forever,daemon=True).start()
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
