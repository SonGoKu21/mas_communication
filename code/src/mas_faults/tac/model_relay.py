"""Per-run, host-owned model relay; provider credentials never enter TAC images."""
from __future__ import annotations
import hmac
import http.server
import json
import threading
import urllib.error
import urllib.request
from .gateway import ProxyServer


class ModelHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def do_POST(self):
        if self.path != "/v1/chat/completions" or not hmac.compare_digest(
                self.headers.get("Authorization",""),"Bearer "+self.server.token):
            self.send_error(403)
            return
        try:
            length = int(self.headers.get("Content-Length","0"))
            if not 0 < length <= 8_388_608 or self.headers.get("Transfer-Encoding"):
                raise ValueError("invalid model request")
            body = self.rfile.read(length)
            payload = json.loads(body)
            if not isinstance(payload,dict) or payload.get("stream"):
                raise ValueError("unsupported model request")
            request = urllib.request.Request(self.server.backend_url,data=body,
                        headers={"Content-Type":"application/json","Authorization":"Bearer "+self.server.api_key})
            try:
                with urllib.request.urlopen(request,timeout=180) as response:
                    status,data = response.status,response.read(8_388_609)
            except urllib.error.HTTPError as response:
                status,data = response.code,response.read(8_388_609)
            if len(data)>8_388_608:
                raise ValueError("model response too large")
            self.send_response(status)
            self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (ValueError,OSError,urllib.error.URLError):
            self.send_error(502,"Model backend unavailable")


class ModelRelay:
    def __init__(self,bind_ip,token,base_url,api_key):
        base = base_url.rstrip("/")
        self.server = ProxyServer((bind_ip,0),ModelHandler)
        self.server.token = token
        self.server.api_key = api_key or "local"
        self.server.backend_url = base+("" if base.endswith("/v1") else "/v1")+"/chat/completions"
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever,daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()
