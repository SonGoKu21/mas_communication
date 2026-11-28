"""Host-side TAC agents and tools bound to a ready isolated session."""

from __future__ import annotations

import base64
import html
import json
import os
import re
import shlex
import subprocess
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Sequence

if TYPE_CHECKING:
    from autogen_core import FunctionCall
    from autogen_ext.models.openai import OpenAIChatCompletionClient

from mas_faults.theagentcompany_security import require_trusted_tac_runtime
from mas_faults.tac.runtime import TACSession


def require_session(session):
    if not isinstance(session,TACSession) or not session.ready:
        require_trusted_tac_runtime()
    return session


Executor = Callable[[list[str], int], subprocess.CompletedProcess[str]]
ServiceProbe = Callable[[str], bool]


@dataclass(frozen=True)
class ToolObservation:
    tool_name: str
    command: str
    exit_code: int
    stdout: str
    stderr: str
    duration_ms: float

    def as_message(self) -> str:
        def clipped(value: str, limit: int = 4000) -> str:
            value = html.unescape(value)
            if len(value) <= limit:
                return value
            half = limit // 2
            return f"{value[:half]}\n...[middle omitted by tool transport]...\n{value[-half:]}"

        return (
            f"tool={self.tool_name}\ncommand={self.command}\nexit_code={self.exit_code}\n"
            f"stdout:\n{clipped(self.stdout)}\nstderr:\n{clipped(self.stderr)}"
        )


@dataclass(frozen=True)
class ServiceReadiness:
    ready: bool
    unavailable_services: tuple[str, ...]
    error_kind: str | None


@dataclass(frozen=True)
class OperatorRun:
    final_message: str
    tool_observations: tuple[ToolObservation, ...]
    events: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class CoordinatorRun:
    handoff: str
    events: tuple[dict[str, Any], ...]


def autogen_endpoint(base_url: str) -> str:
    normalized = base_url.rstrip("/")
    return normalized if normalized.endswith("/v1") else f"{normalized}/v1"


def autogen_model_name(model: str) -> str:
    """Use DeepSeek's canonical non-thinking model name for multi-turn tool calls."""
    return "deepseek-v4-flash" if model == "deepseek-chat" else model


def parse_dsml_function_calls(content: str) -> list[FunctionCall]:
    """Convert DeepSeek's textual DSML fallback into AutoGen function calls."""
    from autogen_core import FunctionCall
    calls: list[FunctionCall] = []
    invocation_pattern = re.compile(
        r'<｜｜DSML｜｜invoke name="(?P<name>[^"]+)">(?P<body>.*?)</｜｜DSML｜｜invoke>',
        flags=re.DOTALL,
    )
    parameter_pattern = re.compile(
        r'<｜｜DSML｜｜parameter name="(?P<name>[^"]+)"(?: string="true")?>(?P<value>.*?)</｜｜DSML｜｜parameter>',
        flags=re.DOTALL,
    )
    for index, invocation in enumerate(invocation_pattern.finditer(content)):
        arguments = {
            parameter.group("name"): html.unescape(parameter.group("value").strip())
            for parameter in parameter_pattern.finditer(invocation.group("body"))
        }
        calls.append(
            FunctionCall(
                id=f"dsml-call-{index}",
                name=invocation.group("name"),
                arguments=json.dumps(arguments, ensure_ascii=False),
            )
        )
    return calls


def has_explicit_termination(content: str) -> bool:
    """Accept only an Agent's standalone termination marker, never tool output text."""
    return bool(re.search(r"(?mi)^\s*TERMINATE[.!]?\s*$", content))


def operator_iteration_guidance(iteration: int) -> str:
    if iteration <= 4:
        return "First establish the actual task state with targeted observations."
    return (
        "Reconnaissance is now complete enough to act. When the task requests a state change and the relevant "
        "path or target has been observed, your next tool call must perform that state change. Do not repeat a "
        "read-only inspection of the same target unless the last action failed. After a mutation, verify it with "
        "a concrete command such as a diff, status, test, or targeted read."
    )


def DSMLCompatibleOpenAIChatCompletionClient(*args, session=None, **kwargs):
    """Construct a host-side SDK client only for an initialized isolated run."""
    require_session(session)
    from autogen_ext.models.openai import OpenAIChatCompletionClient
    from autogen_core.models import CreateResult
    from autogen_core.models import SystemMessage, UserMessage, AssistantMessage, FunctionExecutionResultMessage
    from autogen_core import FunctionCall
    from mas_faults.tac.tool_protocol import parse_tool_response
    from mas_faults.tac.contracts import TACError

    class Client(OpenAIChatCompletionClient):
        async def create(self,messages,*values,**options):
            tools=options.get("tools",[])
            schemas=[]
            if session.config.tool_protocol=="json" and tools:
                schemas=[tool if isinstance(tool,dict) else tool.schema for tool in tools]
                instruction=("Use the following tools through JSON text. Return exactly one JSON object "
                    "{\"name\":\"tool_name\",\"arguments\":{...}} when calling a tool. "
                    "Do not use native tool calls. When finished, return a normal final report ending in TERMINATE. "
                    "Available tool schemas:\n"+json.dumps(schemas,ensure_ascii=False))
                converted=[]
                for message in messages:
                    if isinstance(message,AssistantMessage) and isinstance(message.content,list):
                        history=[{"name":call.name,"arguments":json.loads(call.arguments)} for call in message.content]
                        converted.append(AssistantMessage(source=message.source,content=json.dumps(history[0] if len(history)==1 else history)))
                    elif isinstance(message,FunctionExecutionResultMessage):
                        converted.append(UserMessage(source="tool",content="Tool results:\n"+json.dumps([
                            {"name":item.name,"content":item.content,"is_error":item.is_error} for item in message.content])))
                    else:
                        converted.append(message)
                if converted and isinstance(converted[0],SystemMessage):
                    converted[0]=SystemMessage(content=instruction+"\n\n"+converted[0].content)
                else:
                    converted.insert(0,SystemMessage(content=instruction))
                messages=converted
                options["tools"]=[]
                options.pop("tool_choice",None)
            result=await super().create(messages,*values,**options)
            self.tac_call_count=getattr(self,"tac_call_count",0)+1
            if not isinstance(result.content,str):
                return result
            if schemas:
                try:
                    name,arguments=parse_tool_response(result.content,{schema["name"] for schema in schemas})
                    calls=[FunctionCall(id="json-call-"+str(time.time_ns()),name=name,arguments=json.dumps(arguments))]
                except TACError:
                    calls=[]  # Ordinary final/invalid model text is graded as task behavior.
            else:
                calls=parse_dsml_function_calls(result.content)
            if not calls:
                return result
            return CreateResult(finish_reason="function_calls",content=calls,usage=result.usage,
                                cached=result.cached,logprobs=result.logprobs,thought=result.thought)

    return Client(*args,**kwargs)


def serialize_agent_event(*, turn_index: int, source: str, message_type: str, content: str) -> dict[str, Any]:
    return {
        "turn_index": turn_index,
        "source_agent": source,
        "event_type": message_type,
        "content": content,
    }


def create_autogen_model_client(session=None) -> OpenAIChatCompletionClient:
    session=require_session(session)
    options={"timeout":180.0,"max_retries":1}
    if os.environ.get("LLM_MAX_TOKENS"):
        options["max_tokens"]=int(os.environ["LLM_MAX_TOKENS"])
    if os.environ.get("LLM_DISABLE_THINKING","").lower() in {"1","true","yes"}:
        options["extra_body"]={"thinking":{"type":"disabled"}} if "deepseek" in session.config.model.lower() else {"chat_template_kwargs":{"enable_thinking":False}}
    return DSMLCompatibleOpenAIChatCompletionClient(
        session=session,model=autogen_model_name(session.config.model),
        api_key=session.config.api_key or "local",base_url=autogen_endpoint(session.config.model_base_url),
        model_info={"vision":False,"function_calling":True,"json_output":False,
                    "structured_output":False,"family":"unknown"},temperature=0,**options)


async def run_coordinator_agent(
    *,
    model_client: OpenAIChatCompletionClient,
    task_instruction: str,
    session=None,
) -> CoordinatorRun:
    require_session(session)
    from autogen_agentchat.agents import AssistantAgent
    coordinator=AssistantAgent("Coordinator",model_client=model_client,
        system_message="You coordinate a TAC task. Produce a concise handoff for the Operator. Identify the objective and required evidence. You have no container tools and must not claim that anything was executed.")
    result=await coordinator.run(task="Prepare an execution handoff:\n"+task_instruction)
    events=tuple(serialize_agent_event(turn_index=i,source=str(getattr(message,"source","Coordinator")),
                 message_type=type(message).__name__,content=str(getattr(message,"content","")))
                 for i,message in enumerate(result.messages,start=1))
    return CoordinatorRun(str(getattr(result.messages[-1],"content","")) if result.messages else "",events)


def subprocess_executor(command: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as error:
        stdout = error.stdout if isinstance(error.stdout, str) else ""
        stderr = error.stderr if isinstance(error.stderr, str) else ""
        return subprocess.CompletedProcess(command, 124, stdout, f"{stderr}\ncommand timed out after {timeout} seconds".strip())


class TACContainerTools:
    """Bounded shell access inside one initialized TAC task container."""

    def __init__(self, session, *, executor=None) -> None:
        self.session=require_session(session)
        if executor is not None:
            raise RuntimeError("TAC tools cannot replace the isolated command executor")

    def run_shell(self, command: str, *, timeout: int = 900) -> ToolObservation:
        require_session(self.session)
        started=time.perf_counter()
        result=self.session.run_shell(command,timeout=timeout)
        return ToolObservation("run_shell",command,result.returncode,result.stdout,result.stderr,
                               round((time.perf_counter()-started)*1000,3))

    def read_file(self, path: str, *, timeout: int = 60) -> ToolObservation:
        return self.run_shell(f"cat -- {shlex.quote(path)}", timeout=timeout)

    def list_directory(self, path: str = ".", *, timeout: int = 60) -> ToolObservation:
        return self.run_shell(f"find -- {shlex.quote(path)} -maxdepth 2 -mindepth 1 -printf '%p\\n' | head -200", timeout=timeout)

    def replace_text(self, path: str, old_text: str, new_text: str, *, timeout: int = 120) -> ToolObservation:
        """Replace observed text in a real task file, failing when the expected text is absent."""
        payload = base64.b64encode(
            json.dumps({"path": path, "old_text": old_text, "new_text": new_text}).encode("utf-8")
        ).decode("ascii")
        program = (
            "import base64,json,pathlib,sys; d=json.loads(base64.b64decode(sys.argv[1])); "
            "p=pathlib.Path(d['path']); text=p.read_text(); "
            "assert d['old_text'] in text, 'expected text not found'; "
            "p.write_text(text.replace(d['old_text'], d['new_text']))"
        )
        return self.run_shell(f"python3 -c {shlex.quote(program)} {shlex.quote(payload)}", timeout=timeout)

    def remove_path(self, path: str, *, timeout: int = 120) -> ToolObservation:
        """Remove one task-local file after the Agent has inspected it."""
        return self.run_shell(f"rm -f -- {shlex.quote(path)}", timeout=timeout)


def wait_for_required_services(
    services: Sequence[str],
    *,
    probe: ServiceProbe,
    attempts: int = 24,
    sleep_seconds: float = 5,
    consecutive_successes: int = 3,
) -> ServiceReadiness:
    unavailable = tuple(services)
    stable_successes = 0
    for _ in range(max(1, attempts)):
        unavailable = tuple(service for service in services if not probe(service))
        if not unavailable:
            stable_successes += 1
            if stable_successes >= max(1, consecutive_successes):
                return ServiceReadiness(True, (), None)
        else:
            stable_successes = 0
        if sleep_seconds:
            time.sleep(sleep_seconds)
    return ServiceReadiness(False, unavailable, "environment_error")


async def run_operator_agent(
    *,
    model_client: OpenAIChatCompletionClient,
    task_instruction: str,
    coordinator_handoff: str,
    tools: TACContainerTools,
    max_tool_iterations: int = 32,
) -> OperatorRun:
    if not isinstance(tools,TACContainerTools):
        require_trusted_tac_runtime()
    require_session(tools.session)
    from autogen_agentchat.agents import AssistantAgent
    observations=[]

    async def run_shell(command: str) -> str:
        """Run a shell command only in this isolated task container."""
        value=tools.run_shell(command)
        observations.append(value)
        return value.as_message()

    async def read_file(path: str) -> str:
        """Read a task-container file."""
        value=tools.read_file(path);observations.append(value);return value.as_message()

    async def list_directory(path: str=".") -> str:
        """List task-container files."""
        value=tools.list_directory(path);observations.append(value);return value.as_message()

    async def replace_text(path: str,old_text: str,new_text: str) -> str:
        """Replace verified task-file text."""
        value=tools.replace_text(path,old_text,new_text);observations.append(value);return value.as_message()

    async def remove_path(path: str) -> str:
        """Remove a task-local file."""
        value=tools.remove_path(path);observations.append(value);return value.as_message()

    agent=AssistantAgent("Operator",model_client=model_client,
        tools=[run_shell,read_file,list_directory,replace_text,remove_path],max_tool_iterations=1,reflect_on_tool_use=False,
        system_message="Complete the task in the isolated TAC container. You have container-local root for required installations. Inspect actual state and repair failed actions. Never claim success without concrete evidence. Do not access grading code or infrastructure; your task artifacts are independently evaluated.")
    events=[];final=""
    for iteration in range(1,max_tool_iterations+1):
        previous="\n\n".join(x.as_message()[-1600:] for x in observations[-3:]) or "none yet"
        prefix=f"Task:\n{task_instruction}\n\nCoordinator handoff:\n{coordinator_handoff}\n\n" if iteration==1 else "Continue the same task using previous observations.\n"
        task=f"{prefix}Iteration {iteration}. Latest observations:\n{previous}\n{operator_iteration_guidance(iteration)}\nCall a tool to act or verify. End with a standalone TERMINATE only after completion is supported by evidence."
        count=len(observations)
        result=await agent.run(task=task)
        for message in result.messages:
            events.append(serialize_agent_event(turn_index=len(events)+1,source=str(getattr(message,"source","Operator")),message_type=type(message).__name__,content=str(getattr(message,"content",""))))
        final=str(getattr(result.messages[-1],"content","")) if result.messages else final
        if len(observations)==count or has_explicit_termination(final):
            break
    return OperatorRun(final,tuple(observations),tuple(events))
