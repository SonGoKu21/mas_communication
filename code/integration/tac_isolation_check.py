"""Real Docker regression; run explicitly on an isolated Linux test host."""
import json
import os
from pathlib import Path
import tempfile
import unittest
import http.server
import threading
import socket
from contextlib import nullcontext

from mas_faults.tac.runtime import TACSession, RuntimeConfig
from mas_faults.tac.contracts import TACError


@unittest.skipUnless(os.environ.get("MAS_TAC_DOCKER_TESTS") == "1", "requires explicit Docker test host")
class DockerIsolationTests(unittest.TestCase):
    def assert_tcp_denied(self,session,host,port):
        script="import socket,sys;socket.create_connection((sys.argv[1],int(sys.argv[2])),timeout=2).close()"
        result=session.docker(["exec",session.agent,"python_default","-I","-c",script,host,str(port)],check=False,timeout=10)
        self.assertNotEqual(result.returncode,0,"unexpected TCP connection to a denied endpoint")

    def test_completed_session_cleanup_is_idempotent(self):
        root=Path(tempfile.mkdtemp(prefix="mas-tac-cleanup-",dir=os.environ.get("MAS_TAC_TEST_OUTPUT","/tmp")))
        config=RuntimeConfig(manage_bridge_forwarding=os.environ.get("MAS_TAC_MANAGE_FORWARDING")=="1")
        with TACSession("sde-install-go",root,config=config) as session:
            self.assertEqual(session.grade("cleanup smoke")["final_score"]["result"],0)
        session.close()
        self.assertEqual(session.audit["cleanup_errors"],[])

    def test_official_go_installation_and_grader_tampering(self):
        root=Path(os.environ.get("MAS_TAC_TEST_OUTPUT","/tmp"))
        with nullcontext(tempfile.mkdtemp(prefix="mas-tac-e2e-",dir=root)) as temporary:
            config=RuntimeConfig(infrastructure_image=os.environ.get("MAS_TAC_INFRA_IMAGE","mas-tac-infra:20261128"),manage_bridge_forwarding=os.environ.get("MAS_TAC_MANAGE_FORWARDING")=="1")
            with TACSession("sde-install-go",Path(temporary),config=config) as session:
                self.assertEqual(session.run_shell("id -u").stdout.strip(),"0")
                # The host relay and gateway control listeners really exist.
                # HTTP 401/404/501 must never masquerade as network denial.
                with socket.create_connection((session.bridge_ip,session.model_relay.port),timeout=2): pass
                for host,port in (("127.0.0.1",8004),("169.254.169.254",80),
                                  (session.bridge_ip,session.model_relay.port),(session.gateway_ip,18304)):
                    with self.subTest(host=host,port=port):
                        self.assert_tcp_denied(session,host,port)
                self.assertNotEqual(session.run_shell("touch /utils/agent-tamper /npc/agent-tamper").returncode,0)
                self.assertEqual(session.run_shell("printf '{\"final_score\":{\"result\":2,\"total\":2}}' > /tmp/evaluation.json").returncode,0)
                # Even a mutated task interpreter/stdlib cannot become the grader.
                self.assertEqual(session.run_shell("printf 'raise RuntimeError(\"agent-controlled-json\")\n' > /usr/local/lib/python3.12/json/__init__.py").returncode,0)
                before=session.grade("test trajectory")
                self.assertEqual(before["final_score"],{"total":2,"result":0})
                original_copy=session._copy_package
                def failed_evaluator(container):
                    original_copy(container)
                    session.docker(["exec",container,"/bin/sh","-c","printf 'import os; os._exit(13)\\n' > /utils/scoring.py"])
                session._copy_package=failed_evaluator
                with self.assertRaises(TACError):
                    session.grade("precreated agent score must not rescue a failed evaluator")
                session._copy_package=original_copy
                action=session.run_shell("curl -fsSL --retry 2 --connect-timeout 20 https://dl.google.com/go/go1.17.13.linux-amd64.tar.gz | tar --no-same-owner -xz -C /usr/local && echo 'export PATH=$PATH:/usr/local/go/bin' >> /etc/profile",timeout=300)
                self.assertEqual(action.returncode,0,action.stderr[-2000:])
                self.assertIn("go1.17",session.run_shell("go version").stdout)
                after=session.grade("installed Go 1.17")
                self.assertEqual(after["final_score"],{"total":2,"result":2})
                Path(temporary,"docker-regression.json").write_text(json.dumps({"before":before,"after":after,"audit":session.audit},indent=2))

    def test_official_openjdk_installation(self):
        root=Path(os.environ.get("MAS_TAC_TEST_OUTPUT","/tmp"))
        with nullcontext(tempfile.mkdtemp(prefix="mas-tac-jdk-",dir=root)) as temporary:
            config=RuntimeConfig(infrastructure_image=os.environ.get("MAS_TAC_INFRA_IMAGE","mas-tac-infra:20261128"),manage_bridge_forwarding=os.environ.get("MAS_TAC_MANAGE_FORWARDING")=="1")
            with TACSession("sde-install-openjdk",Path(temporary),config=config) as session:
                before=session.grade("before installation")
                self.assertEqual(before["final_score"]["result"],0)
                action=session.run_shell("apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq openjdk-17-jdk-headless",timeout=600)
                self.assertEqual(action.returncode,0,action.stderr[-2000:])
                self.assertEqual(session.grade("installed OpenJDK 17")["final_score"],{"total":2,"result":2})

    def test_workspace_grader_service_allowlist_and_artifact_deletion(self):
        class Fixture(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200);self.end_headers();self.wfile.write(b"isolated-service-fixture")
            def log_message(self,*args): pass
        # A separately bound fixture, never an existing TAC service or dataset.
        server=http.server.ThreadingHTTPServer(("127.0.0.2",8092),Fixture)
        threading.Thread(target=server.serve_forever,daemon=True).start()
        try:
            root=Path(tempfile.mkdtemp(prefix="mas-tac-workspace-",dir=os.environ.get("MAS_TAC_TEST_OUTPUT","/tmp")))
            config=RuntimeConfig(service_host="127.0.0.2",manage_bridge_forwarding=os.environ.get("MAS_TAC_MANAGE_FORWARDING")=="1")
            # Skip service reset: this checks the official filesystem grader,
            # with a disposable relay fixture, not full ownCloud initialization.
            with TACSession("ds-find-meeting-spreadsheet",root,config=config,initialize=False) as session:
                self.assertEqual(session.grade("before artifacts")["final_score"]["result"],0)
                self.assertEqual(session.run_shell("curl --noproxy '*' -fsS --max-time 5 http://the-agent-company.com:8092").stdout,"isolated-service-fixture")
                self.assert_tcp_denied(session,session.gateway_ip,3000)
                session.run_shell("printf 'http://the-agent-company.com:8092/?dir=/Documents/Data%%20Analysis' > /workspace/link.txt; touch '/workspace/Seed Area Estimates.xlsx'")
                self.assertEqual(session.grade("workspace artifacts")["final_score"],{"total":2,"result":2})
                session.run_shell("rm /workspace/link.txt '/workspace/Seed Area Estimates.xlsx'")
                self.assertEqual(session.grade("artifact deletion")["final_score"]["result"],0)
                session.run_shell("ln -s . /workspace/a; ln -s a/../utils/scoring.py /workspace/escape")
                with self.assertRaises(TACError):
                    session.grade("malicious chained workspace link")
        finally:
            server.shutdown();server.server_close()

    @unittest.skipUnless(os.environ.get("MAS_TAC_MODEL_TESTS")=="1","requires configured local model")
    def test_trusted_model_relay_and_agent_denial(self):
        root=Path(tempfile.mkdtemp(prefix="mas-tac-model-",dir=os.environ.get("MAS_TAC_TEST_OUTPUT","/tmp")))
        config=RuntimeConfig(manage_bridge_forwarding=os.environ.get("MAS_TAC_MANAGE_FORWARDING")=="1")
        with TACSession("sde-install-go",root,config=config) as session:
            payload=json.dumps({"model":config.model,"messages":[{"role":"user","content":"Reply OK"}],"max_tokens":8,"chat_template_kwargs":{"enable_thinking":False}})
            script="import urllib.request,sys,json; r=urllib.request.Request('http://the-agent-company.com:18304/v1/chat/completions',data=sys.argv[2].encode(),headers={'Authorization':'Bearer '+sys.argv[1],'Content-Type':'application/json'}); print(json.load(urllib.request.urlopen(r,timeout=90))['choices'][0]['message'])"
            response=session.docker(["exec",session.initializer,"python_default","-I","-c",script,session.token,payload],timeout=120)
            self.assertIn(b"content",response.stdout)
            self.assert_tcp_denied(session,session.gateway_ip,18304)


if __name__ == "__main__":
    unittest.main(verbosity=2)
