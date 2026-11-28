"""Docker lifecycle for isolated TAC agents and independent trusted grading."""
from __future__ import annotations
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import queue
import selectors
import secrets
import socket
import stat
import subprocess
import tempfile
import threading
import time
import uuid
from urllib.parse import urlsplit

from .contracts import TACError, accept_grade, commit_image_id, load_profile, validate_workspace_archive
from .gateway import HostRelays
from .model_relay import ModelRelay
from .netpolicy import host_forward_rule
from .protocol import MAX_FRAME, decode_frame, probe_command

SERVICE_PORTS = {"rocketchat":3000,"gitlab":8929,"owncloud":8092,"plane":8091}
DOWNLOAD_DOMAINS = ("deb.debian.org","security.debian.org","archive.ubuntu.com","security.ubuntu.com",
                    "go.dev","dl.google.com","github.com","raw.githubusercontent.com",
                    "objects.githubusercontent.com","pypi.org","files.pythonhosted.org")
MASKS = ["--tmpfs","/utils:ro,noexec,nosuid,nodev,mode=0555", "--tmpfs","/npc:ro,noexec,nosuid,nodev,mode=0555"]
CAPS = ["CHOWN","DAC_OVERRIDE","FOWNER","SETUID","SETGID"]


@dataclass(frozen=True)
class RuntimeConfig:
    infrastructure_image: str = "mas-tac-infra:20261128"
    service_host: str = "127.0.0.1"
    model_base_url: str = "http://127.0.0.1:8004"
    model: str = "Qwen/Qwen3-8B"
    api_key: str | None = field(default=None,repr=False)
    memory: str = "4g"
    cpus: str = "2"
    download_domains: tuple[str,...] = DOWNLOAD_DOMAINS
    manage_bridge_forwarding: bool = False
    tool_protocol: str = "native"

    def __post_init__(self):
        endpoint=urlsplit(self.model_base_url)
        if (endpoint.scheme not in ("http","https") or not endpoint.hostname or
                endpoint.username or endpoint.password or endpoint.query or endpoint.fragment):
            raise TACError("model endpoint must be an HTTP(S) base URL without credentials, query or fragment")
        if self.tool_protocol not in ("native","json"):
            raise TACError("unsupported model tool protocol")


class TACSession:
    def __init__(self, task: str, output: Path, *, config: RuntimeConfig | None = None,
                 image: str | None = None, initialize: bool = True):
        self.profile = load_profile(task)  # Fail before side effects for unreviewed tasks.
        self.config = config or RuntimeConfig()
        self.output = Path(output)
        self.image = image or f"ghcr.io/theagentcompany/{task}-image:1.0.0"
        self.initialize = initialize
        self.run_id = "mas-tac-"+uuid.uuid4().hex[:12]
        self.network = self.run_id+"-net"
        self.agent = self.run_id+"-agent"
        self.gateway = self.run_id+"-gateway"
        self.initializer = self.run_id+"-init"
        self.containers = []
        self.images = []
        self.host_relays = self.model_relay = None
        self.audit = {"task":task,"run_id":self.run_id,"grades":[],"cleanup_errors":[]}
        self._lock = threading.RLock()
        self._closed = False
        self.ready = False
        self.forward_rule = None

    def docker(self, args, *, data=None, timeout=120, check=True):
        try:
            result = subprocess.run(["docker",*map(str,args)],input=data,capture_output=True,timeout=timeout)
        except (OSError,subprocess.TimeoutExpired) as error:
            raise TACError("Docker operation unavailable or timed out") from error
        if check and result.returncode:
            detail=(result.stderr or result.stdout).decode(errors='replace')[-1500:]
            raise TACError(f"Docker {args[0]} failed ({result.returncode}): {detail}")
        return result

    def _json(self,args):
        return json.loads(self.docker(args).stdout)

    def _discard(self,name,*,image=False):
        tracked=self.images if image else self.containers
        try:
            result=self.docker(["image","rm",name] if image else ["rm","-f",name],check=False)
            if result.returncode:
                raise TACError("resource removal failed")
        except TACError:
            self.audit["cleanup_errors"].append(name)
            return False
        if name in tracked:
            tracked.remove(name)
        return True

    def _copy_package(self,container):
        self.docker(["exec",container,"mkdir","-p","/mas-runtime/mas_faults"])
        self.docker(["cp",str(Path(__file__).parent),f"{container}:/mas-runtime/mas_faults/tac"])

    def _create(self,name,image,*,caps=(),masks=False,network=None,read_only=False):
        args=["create","--name",name,"--label",f"mas.tac.run={self.run_id}","--network",network or self.network,"--cap-drop","ALL",
              "--security-opt","no-new-privileges:true","--pids-limit","256",
              "--memory",self.config.memory,"--cpus",self.config.cpus,"--log-driver","none",
              "--add-host",f"the-agent-company.com:{self.gateway_ip}"]
        for cap in caps:
            args += ["--cap-add",cap]
        if masks:
            args += MASKS
        if read_only:
            args += ["--read-only","--tmpfs","/tmp:nosuid,nodev,size=256m"]
        args += ["--entrypoint","/bin/sleep",image,"infinity"]
        self.docker(args)
        self.containers.append(name)
        self.docker(["start",name])

    def _policy(self,container,destination,ports,*,incoming=()):
        # A separate trusted NET_ADMIN helper sets policy. No task process can
        # inherit NET_ADMIN from its container configuration.
        name=self.run_id+"-policy-"+uuid.uuid4().hex[:6]
        self.docker(["create","-i","--name",name,"--label",f"mas.tac.run={self.run_id}","--network",f"container:{container}","--cap-drop","ALL",
                     "--cap-add","NET_ADMIN","--security-opt","no-new-privileges:true",
                     "--entrypoint","python",self.config.infrastructure_image,"-I","-c",
                     "import sys;sys.path.insert(0,'/mas-runtime');from mas_faults.tac.netpolicy import main;main()"])
        self.containers.append(name)
        # Copy before start; docker exec is not needed in the helper.
        self.docker(["cp",str(Path(__file__).parents[2]),f"{name}:/mas-runtime"])
        payload={"gateway_ip":destination,"ports":list(ports),"inbound_ports":list(incoming),"peer_subnet":self.subnet}
        self.docker(["start","-ai",name],data=json.dumps(payload).encode())
        self.docker(["rm",name])
        self.containers.remove(name)

    def _bounded(self,args,*,timeout=120,data=None,limit=8_388_608):
        with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
            process=subprocess.Popen(["docker",*map(str,args)],stdin=subprocess.PIPE if data is not None else subprocess.DEVNULL,
                                     stdout=stdout,stderr=stderr)
            try:
                if data is not None:
                    process.stdin.write(data);process.stdin.close()
                deadline=time.monotonic()+timeout
                while process.poll() is None:
                    if time.monotonic()>deadline or stdout.tell()+stderr.tell()>limit:
                        process.kill();process.wait()
                        raise TACError("container command exceeded time/output limit")
                    time.sleep(.05)
                if stdout.tell()+stderr.tell()>limit:
                    raise TACError("container command exceeded output limit")
                stdout.seek(0);stderr.seek(0)
                return subprocess.CompletedProcess(args,process.returncode,stdout.read().decode(errors="replace"),stderr.read().decode(errors="replace"))
            finally:
                if process.poll() is None:
                    process.kill();process.wait()

    def __enter__(self):
        try:
            self.output.mkdir(parents=True,exist_ok=True)
            self.image_id=self._json(["image","inspect",self.image])[0]["Id"]
            self.docker(["image","inspect",self.config.infrastructure_image])
            self.audit["image_id"]=self.image_id
            self.docker(["network","create","--internal","--label",f"mas.tac.run={self.run_id}",self.network])
            network_info=self._json(["network","inspect",self.network])[0]
            network=network_info["IPAM"]["Config"][0]
            self.bridge_ip,self.subnet=network["Gateway"],network["Subnet"]
            if self.config.manage_bridge_forwarding:
                rule=host_forward_rule("br-"+network_info["Id"][:12],self.subnet,self.run_id)
                result=subprocess.run(["sudo","-n","iptables","-w","10","-I","FORWARD","1",*rule],capture_output=True,timeout=15)
                if result.returncode:
                    raise TACError("unable to install this run's scoped bridge forwarding rule")
                self.forward_rule=rule
                self.audit["scoped_forward_rule"]=rule
            self.token=secrets.token_urlsafe(32)
            self.model_relay=ModelRelay(self.bridge_ip,self.token,self.config.model_base_url,self.config.api_key)
            host_ip=socket.gethostbyname(self.config.service_host)
            services={port:(host_ip,port) for port in SERVICE_PORTS.values()}
            services[2999]=(host_ip,2999)
            services[6379]=(host_ip,6379)  # NPC-only Redis endpoint, never allowed for the Agent.
            self.host_relays=HostRelays(self.bridge_ip,services,self.config.download_domains)
            mapping={**self.host_relays.mapping,18304:self.model_relay.port}
            # Gateway itself is on the internal network. Its only upstream is
            # bounded host-owned relays bound to this bridge's private IP.
            self.docker(["create","--name",self.gateway,"--label",f"mas.tac.run={self.run_id}","--network",self.network,"--cap-drop","ALL",
                         "--security-opt","no-new-privileges:true","--pids-limit","128","--memory","256m",
                         "--cpus","1","--log-driver","json-file","--log-opt","max-size=1m","--log-opt","max-file=1",
                         "--entrypoint","python",self.config.infrastructure_image,"-I","-c",
                         "import sys;sys.path.insert(0,'/mas-runtime');from mas_faults.tac.gateway import main;main()",
                         "/mas-config.json"])
            self.containers.append(self.gateway)
            # docker cp creates the package directory without executing image code.
            self.docker(["cp",str(Path(__file__).parents[2]),f"{self.gateway}:/mas-runtime"])
            gateway_config={"relay_only":True,"services":[{"host":self.bridge_ip,"port":p,"target_port":target} for p,target in mapping.items()]}
            with tempfile.NamedTemporaryFile(mode="w") as file:
                json.dump(gateway_config,file);file.flush()
                os.chmod(file.name,0o644)  # Topology only; no credentials in this file.
                self.docker(["cp",file.name,f"{self.gateway}:/mas-config.json"])
            self.docker(["start",self.gateway])
            self.gateway_ip=self._json(["inspect",self.gateway])[0]["NetworkSettings"]["Networks"][self.network]["IPAddress"]
            self._policy(self.gateway,self.bridge_ip,list(mapping.values()),incoming=list(mapping))
            state=self._json(["inspect",self.gateway])[0]["State"]
            if not state.get("Running"):
                logs=self.docker(["logs","--tail","40",self.gateway],check=False)
                raise TACError("isolated gateway exited: "+(logs.stderr+logs.stdout).decode(errors="replace")[-2000:])
            trusted_ports=[*SERVICE_PORTS.values(),2999,6379,3128,18304]
            self._create(self.initializer,self.image_id,caps=[*CAPS,"NET_RAW"])
            self._policy(self.initializer,self.gateway_ip,trusted_ports)
            attest="import base64,hashlib;from cryptography.fernet import Fernet;k=base64.urlsafe_b64encode(b'theagentcompany is all you need'.ljust(32,b'\\0')[:32]);print(hashlib.sha256(Fernet(k).decrypt(open('/utils/evaluator.py.enc','rb').read())).hexdigest())"
            actual=self.docker(["exec",self.initializer,"python_default","-I","-c",attest]).stdout.decode().strip()
            if actual!=self.profile.grader_sha256:
                raise TACError("task image grader does not match reviewed profile; no agent was started")
            self.audit["grader_sha256"]=actual
            if self.initialize:
                environment={"SERVER_HOSTNAME":"the-agent-company.com","LITELLM_API_KEY":self.token,
                             "LITELLM_BASE_URL":f"http://the-agent-company.com:18304/v1","LITELLM_MODEL":self.config.model}
                script="import os,json,sys;os.environ.update(json.load(sys.stdin));os.execv('/bin/bash',['bash','/utils/init.sh'])"
                result=self._bounded(["exec","-i",self.initializer,"python_default","-I","-c",script],
                                     timeout=1200,data=json.dumps(environment).encode())
                if result.returncode:
                    raise TACError("official TAC initialization failed: "+result.stderr.replace(self.token,"[relay-key]")[-1500:])
            # A clean pre-agent image is the only image ever used for grading.
            self.prepared_id=commit_image_id(self.docker(["commit","--change",f"LABEL mas.tac.run={self.run_id}",self.initializer]).stdout)
            self.images.append(self.prepared_id)
            self._create(self.agent,self.prepared_id,caps=CAPS,masks=True)
            allowed=[SERVICE_PORTS[d] for d in self.profile.dependencies if d in SERVICE_PORTS]+[3128]
            self._policy(self.agent,self.gateway_ip,allowed)
            connection="import socket,sys;s=socket.create_connection((sys.argv[1],3128),timeout=5);s.close()"
            result=self.docker(["exec",self.agent,"python_default","-I","-c",connection,self.gateway_ip],check=False)
            if result.returncode:
                raise TACError("isolated download gateway is unreachable; check private-bridge forwarding policy")
            self._check_secret_leaks()
            self.audit["prepared_image_id"]=self.prepared_id
            self.ready = True
            return self
        except BaseException:
            self.close()
            raise

    def _check_secret_leaks(self):
        # The per-run key is not a provider key, but must not persist in visible
        # task files. /utils and /npc are masked and never shared with the grader.
        script="""import os,sys,stat
key=sys.stdin.buffer.read()
for root,dirs,files in os.walk('/'):
    if root=='/': dirs[:]=[d for d in dirs if d not in ('proc','sys','dev','utils','npc')]
    for name in files:
        path=os.path.join(root,name)
        if os.path.islink(path): continue
        try:
            if not stat.S_ISREG(os.stat(path).st_mode): continue
            with open(path,'rb') as f:
                tail=b''
                while True:
                    block=f.read(1048576)
                    if not block: break
                    if key in tail+block: raise SystemExit(7)
                    tail=block[-len(key):]
        except (OSError,PermissionError): pass
"""
        result=self._bounded(["exec","-i",self.agent,"python_default","-I","-c",script],timeout=180,data=self.token.encode())
        if result.returncode:
            raise TACError("initialization left a relay credential in task-visible state")

    def run_shell(self,command: str,*,timeout: int=120):
        if not isinstance(command,str) or len(command)>262144:
            raise TACError("invalid task command")
        with self._lock:
            if self._closed:
                raise TACError("task session is closed")
            proxy=f"http://{self.gateway_ip}:3128"
            environment=["HTTP_PROXY="+proxy,"HTTPS_PROXY="+proxy,"http_proxy="+proxy,"https_proxy="+proxy,
                         "NO_PROXY=the-agent-company.com,localhost,127.0.0.1","no_proxy=the-agent-company.com,localhost,127.0.0.1"]
            args=["exec"]
            for item in environment:
                args += ["--env",item]
            try:
                return self._bounded([*args,self.agent,"/bin/bash","-lc",command],timeout=timeout)
            except TACError:
                self.docker(["kill",self.agent],check=False)
                raise

    def instruction(self):
        result=self.docker(["exec",self.agent,"cat","/instruction/task.md"])
        return result.stdout.decode()

    def _probe(self,frame,snapshot):
        command=probe_command(frame,self.profile.probes)
        if frame.get("operation")=="run":
            command=["/bin/bash","-lc",'exec "$@"',"bash",*command]
        name=self.run_id+"-probe-"+uuid.uuid4().hex[:6]
        self.containers.append(name)
        args=["run","--name",name,"--label",f"mas.tac.run={self.run_id}","--network","none","--cap-drop","ALL","--security-opt","no-new-privileges:true",
              "--pids-limit","64","--memory","256m","--cpus","1","--read-only","--tmpfs","/tmp:nosuid,nodev,size=64m",
              *MASKS,"--log-driver","none","--entrypoint",command[0],snapshot,*command[1:]]
        try:
            result=self._bounded(args,timeout=30,limit=1_048_576)
            if result.returncode in (125,126,137):
                raise TACError(f"isolated grading probe failed ({result.returncode}): "+(result.stderr or result.stdout)[-1500:])
            return {"returncode":result.returncode,"stdout":result.stdout[:65536],"stderr":result.stderr[:65536]}
        finally:
            self._discard(name)

    def _workspace_export(self,path: Path,*,max_bytes: int=2_147_483_648):
        """Bound bytes and wall time while streaming; never extract on host."""
        with path.open("wb") as destination, tempfile.TemporaryFile() as errors:
            process=subprocess.Popen(["docker","cp",f"{self.agent}:/workspace/.","-"],stdout=subprocess.PIPE,stderr=errors)
            selector=selectors.DefaultSelector()
            selector.register(process.stdout,selectors.EVENT_READ)
            deadline=time.monotonic()+120;total=0
            try:
                while True:
                    if time.monotonic()>=deadline:
                        raise TACError("workspace export timed out")
                    if not selector.select(timeout=min(1,max(0,deadline-time.monotonic()))):
                        continue
                    block=os.read(process.stdout.fileno(),65536)
                    if not block:
                        break
                    total+=len(block)
                    if total>max_bytes:
                        raise TACError("workspace archive exceeds transfer limit")
                    destination.write(block)
                if process.wait(timeout=10):
                    raise TACError("workspace export failed")
            finally:
                selector.close()
                if process.poll() is None:
                    process.kill();process.wait()
                process.stdout.close()

    def grade(self,trajectory: str):
        with self._lock:
            if self._closed:
                raise TACError("task session is closed")
            self.docker(["pause",self.agent])
            grader=self.run_id+"-grader-"+uuid.uuid4().hex[:6]
            snapshot=None
            try:
                snapshot=commit_image_id(self.docker(["commit","--pause=false","--change",f"LABEL mas.tac.run={self.run_id}",self.agent]).stdout)
                self.images.append(snapshot)
                self._create(grader,self.prepared_id)
                self._policy(grader,self.gateway_ip,[*SERVICE_PORTS.values(),3128,18304])
                self._copy_package(grader)
                self.docker(["exec","--workdir","/",grader,"rm","-rf","/workspace"])
                self.docker(["exec","--workdir","/",grader,"mkdir","-p","/mas-input","/workspace"])
                with tempfile.TemporaryDirectory(dir=self.output,prefix="trusted-grade-") as directory:
                    root=Path(directory)
                    archive=root/"workspace.tar"
                    self._workspace_export(archive)
                    with archive.open("rb") as source:
                        validate_workspace_archive(source)
                    with archive.open("rb") as source:
                        result=subprocess.run(["docker","cp","-",f"{grader}:/workspace"],stdin=source,capture_output=True,timeout=120)
                    if result.returncode:
                        raise TACError("workspace import failed")
                    path=root/"trajectory.jsonl";path.write_text(trajectory)
                    self.docker(["cp",str(path),f"{grader}:/mas-input/trajectory.jsonl"])
                    evaluation=self._grade_channel(grader,snapshot,root)
                return evaluation
            finally:
                self._discard(grader)
                if snapshot:
                    self._discard(snapshot,image=True)
                try:
                    if self.docker(["unpause",self.agent],check=False).returncode:
                        self.audit["cleanup_errors"].append("agent unpause")
                except TACError:
                    self.audit["cleanup_errors"].append("agent unpause")

    def _grade_channel(self,grader,snapshot,root):
        identity={"nonce":secrets.token_urlsafe(32),"run_id":self.run_id,"task":self.profile.task,"image_id":self.prepared_id}
        payload={**identity,"probes":self.profile.probes,"grader_sha256":self.profile.grader_sha256}
        script="import os,sys;sys.path.insert(0,'/mas-runtime');os.environ.update({'SERVER_HOSTNAME':'the-agent-company.com','LITELLM_API_KEY':sys.argv[1],'LITELLM_BASE_URL':'http://the-agent-company.com:18304/v1','LITELLM_MODEL':sys.argv[2]});from mas_faults.tac.grader_worker import main;main()"
        # argv contains only a short-lived, network-inaccessible relay key, not
        # the provider secret. Neither token is ever written to task state.
        command=["docker","exec","-i",grader,"python_default","-I","-c",script,self.token,self.config.model]
        with (root/"grader-stderr.txt").open("wb") as errors:
            process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=errors)
            messages=queue.Queue()
            def read():
                while True:
                    line=process.stdout.readline(MAX_FRAME+1)
                    messages.put(line)
                    if not line or len(line)>MAX_FRAME: break
            threading.Thread(target=read,daemon=True).start()
            result=None;deadline=time.monotonic()+900;sequence=0
            try:
                process.stdin.write(json.dumps(payload).encode()+b"\n");process.stdin.flush()
                while True:
                    try:
                        raw=messages.get(timeout=max(.01,deadline-time.monotonic()))
                    except queue.Empty as error:
                        raise TACError("trusted grading deadline exceeded") from error
                    if not raw: break
                    frame=decode_frame(raw,identity)
                    if frame.get("kind")=="probe" and result is None:
                        sequence+=1
                        if frame.get("request_id")!=sequence or sequence>16:
                            raise TACError("invalid grading probe sequence")
                        reply=self._probe(frame,snapshot)
                        process.stdin.write(json.dumps({**identity,"kind":"probe_reply","request_id":sequence,**reply}).encode()+b"\n")
                        process.stdin.flush()
                    elif frame.get("kind")=="result" and result is None:
                        result=frame
                    else:
                        detail=(root/"grader-stderr.txt").read_text(errors="replace")[-2000:].replace(self.token,"[relay-key]")
                        raise TACError("trusted evaluator failed or sent an unexpected frame: "+detail)
                exit_code=process.wait(timeout=max(.01,deadline-time.monotonic()))
                evaluation=accept_grade(result,identity,exit_code)
                self.audit["grades"].append({"prepared_image_id":self.prepared_id,"task_snapshot":snapshot,
                                             "grader_sha256":self.profile.grader_sha256,"exit_code":exit_code,
                                             "evaluation":evaluation,"probe_count":sequence,"probe_environment":"task-login-shell"})
                return evaluation
            finally:
                try:
                    process.stdin.close()
                except BrokenPipeError:
                    pass
                if process.poll() is None:
                    process.kill();process.wait()
                process.stdout.close()

    def _remove_forward_rule(self):
        command=["sudo","-n","iptables","-w","10"]
        result=subprocess.run([*command,"-D","FORWARD",*self.forward_rule],capture_output=True,timeout=15)
        if not result.returncode:
            return
        # Docker can remove bridge rules during endpoint teardown. An absent
        # exact rule is already clean; permission/locking failures are not.
        check=subprocess.run([*command,"-C","FORWARD",*self.forward_rule],capture_output=True,timeout=15)
        if check.returncode==1 and b"Bad rule" in check.stderr:
            return
        raise TACError("could not remove scoped bridge forwarding rule")

    def close(self):
        if self._closed:
            return
        self._closed=True
        self.ready=False
        def attempt(label, operation):
            try:
                result=operation()
                if getattr(result,"returncode",0):
                    self.audit["cleanup_errors"].append(label)
                return result
            except Exception:
                self.audit["cleanup_errors"].append(label)
                return None
        if self.gateway in self.containers:
            logs=attempt("gateway diagnostics",lambda:self.docker(["logs","--tail","40",self.gateway],check=False,timeout=15))
            if logs and (logs.stdout or logs.stderr):
                attempt("write gateway diagnostics",lambda:(self.output/"gateway-diagnostic.log").write_bytes(logs.stdout+logs.stderr))
        for container in reversed(self.containers):
            attempt(container,lambda c=container:self.docker(["rm","-f",c],check=False,timeout=30))
        for image in reversed(self.images):
            attempt(image,lambda i=image:self.docker(["image","rm",i],check=False,timeout=30))
        if self.host_relays:
            attempt("host relays",self.host_relays.close)
        if self.model_relay:
            attempt("model relay",self.model_relay.close)
        if self.forward_rule:
            attempt("scoped bridge forwarding rule",self._remove_forward_rule)
        attempt(self.network,lambda:self.docker(["network","rm",self.network],check=False,timeout=30))
        if self.output.exists():
            attempt("write isolation audit",lambda:(self.output/"tac-isolation-audit.json").write_text(json.dumps(self.audit,indent=2)))

    def __exit__(self,*args):
        self.close()
