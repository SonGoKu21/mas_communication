"""Online TAC experiments using the isolated runtime and fresh trusted grades."""
from __future__ import annotations
import argparse
import asyncio
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from urllib.parse import urlsplit
import uuid

from mas_faults.llm_client import OpenAICompatibleHTTPClient, get_api_key, get_base_url, get_model, get_provider
from mas_faults.theagentcompany_real import TaskEvidence, build_agent_prompt, intercept_task_evidence, evaluate_task_evidence
from mas_faults.theagentcompany_security import task_success_from_evaluation
from .contracts import TACError, load_profile
from .runtime import RuntimeConfig, TACSession


def make_client(config):
    host=urlsplit(config.model_base_url).hostname
    if not config.api_key and host not in ("localhost","127.0.0.1","::1"):
        raise TACError("LLM_API_KEY is required for a non-loopback model endpoint")
    provider="local" if host in ("localhost","127.0.0.1","::1") else get_provider()
    return OpenAICompatibleHTTPClient(api_key=config.api_key or "local",base_url=config.model_base_url,
                                      model=config.model,provider=provider,timeout_seconds=180)


def run_baseline(client,task,output,config):
    from mas_faults.theagentcompany_communication_real import normalize_operator_command
    load_profile(task)
    output.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    with TACSession(task,output,config=config) as session:
        instruction=session.instruction()
        command=normalize_operator_command(client.complete(build_agent_prompt(instruction)))
        action=session.run_shell(command,timeout=900)
        trajectory={"trace_id":"trace-"+uuid.uuid4().hex,"run_id":session.run_id,"task":task,
                    "agent":config.model,"instruction":instruction,"command":command,
                    "exit_code":action.returncode,"stdout":action.stdout[-4000:],"stderr":action.stderr[-4000:]}
        serialized=json.dumps(trajectory,ensure_ascii=False)+"\n"
        (output/"trajectory.jsonl").write_text(serialized)
        evaluation=session.grade(serialized)
        successful=task_success_from_evaluation(evaluation,evaluator_exit_code=0,copy_exit_code=0)
        row={**trajectory,"timestamp":datetime.now(timezone.utc).isoformat(),"benchmark":"TheAgentCompany",
             "dependencies":list(session.profile.dependencies),"model":config.model,"provider":client.model_info.provider,
             "initialization_exit_code":0,"action_exit_code":action.returncode,"evaluator_exit_code":0,
             "result_retrieval_exit_code":0,"evaluation_status":"completed","evaluation":evaluation,
             "agent_command":command,"final_task_success":successful,"official_task_success":successful,
             "latency_ms":round((time.perf_counter()-started)*1000,3),"isolation_session_id":session.run_id}
    (output/"evaluation.json").write_text(json.dumps(evaluation,indent=2))
    (output/"theagentcompany_runs.jsonl").write_text(json.dumps(row,ensure_ascii=False)+"\n")
    (output/"theagentcompany_summary.json").write_text(json.dumps(row,ensure_ascii=False,indent=2)+"\n")
    return row


def run_communication(client,*,task,condition,output,config,stale=None,repeat_index=1,max_tool_iterations=32):
    from mas_faults.theagentcompany_autogen_runtime import (
        TACContainerTools,create_autogen_model_client,run_coordinator_agent,run_operator_agent)
    from mas_faults.theagentcompany_communication_real import (
        build_task_verifier_prompt,parse_verifier_output,write_event,write_interception_events)
    load_profile(task)
    output.mkdir(parents=True,exist_ok=True)
    run_id=f"tac-{task}-{condition}-r{repeat_index}"
    trace_id="trace-"+uuid.uuid4().hex
    events=output/"theagentcompany_causal_events.jsonl"
    started=time.perf_counter()
    calls,prompt,completion=client.call_count,client.prompt_tokens,client.completion_tokens
    write_event(events,trace_id=trace_id,run_id=run_id,task_slug=task,condition=condition,layer="A",
                event_type="workflow_started",component="Coordinator",status="started",effect="TheAgentCompany MAS started",label="pre_injection",evidence={})
    with TACSession(task,output/("session-"+uuid.uuid4().hex[:12]),config=config) as session:
        instruction=session.instruction()
        async def agents():
            model_client=create_autogen_model_client(session)
            try:
                coordinator=await run_coordinator_agent(model_client=model_client,task_instruction=instruction,session=session)
                operator=await run_operator_agent(model_client=model_client,task_instruction=instruction,
                    coordinator_handoff=coordinator.handoff,tools=TACContainerTools(session),max_tool_iterations=max_tool_iterations)
                usage=model_client.total_usage()
                return coordinator,operator,{"calls":getattr(model_client,"tac_call_count",0),
                    "prompt_tokens":usage.prompt_tokens,"completion_tokens":usage.completion_tokens}
            finally:
                await model_client.close()
        coordinator,operator,agent_usage=asyncio.run(agents())
        agent_events=[{"agent":"Coordinator",**x} for x in coordinator.events]+[{"agent":"Operator",**x} for x in operator.events]
        observations=[x.__dict__ for x in operator.tool_observations]
        command="\n\n".join(x.command for x in operator.tool_observations)
        action_exit=operator.tool_observations[-1].exit_code if operator.tool_observations else 1
        for event in agent_events:
            write_event(events,trace_id=trace_id,run_id=run_id,task_slug=task,condition=condition,layer="A",
                        event_type="agent_message",component=event["agent"],status="observed",effect=event["event_type"],
                        label="pre_injection",evidence=event)
        trajectory={"trace_id":trace_id,"run_id":run_id,"task":task,"agent":config.model,"instruction":instruction,
                    "coordinator_handoff":coordinator.handoff,"operator_raw_output":operator.final_message,
                    "command":command,"exit_code":action_exit,"agent_events":agent_events,"tool_observations":observations}
        path=output/f"{run_id}-trajectory.jsonl"
        path.write_text(json.dumps(trajectory,ensure_ascii=False)+"\n")
        evaluation=session.grade(path.read_text())
        runtime_id=session.run_id
    original=TaskEvidence(task,task_success_from_evaluation(evaluation,evaluator_exit_code=0,copy_exit_code=0),
                          evaluation,json.dumps(evaluation,ensure_ascii=False))
    intercepted=intercept_task_evidence(original,condition,stale)
    write_interception_events(events,trace_id,run_id,task,condition,intercepted)
    verifier=parse_verifier_output(client.complete(build_task_verifier_prompt(task,intercepted.delivered)))
    outcome=evaluate_task_evidence(condition,intercepted.delivered,verifier,original)
    for consequence in outcome["observed_M_consequence"]:
        if consequence!="none":
            write_event(events,trace_id=trace_id,run_id=run_id,task_slug=task,condition=condition,layer="M",
                        event_type="m_consequence_observed",component="task_evaluator",status="observed",effect=consequence,
                        label="propagated",evidence={"mas_consequence":consequence})
    write_event(events,trace_id=trace_id,run_id=run_id,task_slug=task,condition=condition,layer="M",
                event_type="final_consequence",component="task_evaluator",status="preserved" if outcome["final_task_success"] else "failed",
                effect=outcome["benchmark_consequence"],label="pre_injection" if condition=="clean" else "propagated",evidence={"task_success":outcome["final_task_success"]})
    row={**trajectory,"benchmark":"TheAgentCompany","task_slug":task,"condition":condition,"model":config.model,
         "provider":client.model_info.provider,"fault_id":"none" if condition=="clean" else "fault-"+run_id,
         "fault_applied":intercepted.fault_applied,"source_agent":"Operator","target_agent":"Verifier",
         "original_message":original.__dict__,"delivered_message":None if intercepted.delivered is None else intercepted.delivered.__dict__,
         "operator_command":command,"initialization_exit_code":0,"action_exit_code":action_exit,
         "evaluator_exit_code":0,"result_retrieval_exit_code":0,"evaluation_status":"completed",
         "official_task_success":original.passed,"official_evaluation":evaluation,"verifier_output":verifier,**outcome,
         "latency_ms":round((time.perf_counter()-started)*1000,3),"repeat_index":repeat_index,
         "api_call_count":client.call_count-calls+agent_usage["calls"],
         "prompt_tokens":client.prompt_tokens-prompt+agent_usage["prompt_tokens"],
         "completion_tokens":client.completion_tokens-completion+agent_usage["completion_tokens"],
         "agent_model_usage":agent_usage,"isolation_session_id":runtime_id}
    row["total_tokens"]=row["prompt_tokens"]+row["completion_tokens"]
    (output/f"{run_id}-evaluation.json").write_text(json.dumps(evaluation,indent=2))
    return row,original


def main(mode=None):
    parser=argparse.ArgumentParser(description="Run TAC with isolated task execution and trusted independent grading")
    parser.add_argument("--mode",choices=["baseline","communication"],default=mode or "communication")
    parser.add_argument("--task",default="sde-install-go")
    parser.add_argument("--tasks",nargs="+",default=["sde-install-openjdk"])
    parser.add_argument("--conditions",nargs="+",choices=["clean","a1_moderate_delay","a1_deadline_delay","a5_omission","a8_truncation","a12_stale_replay"],default=["clean","a1_moderate_delay","a1_deadline_delay","a5_omission","a8_truncation"])
    parser.add_argument("--repeats",type=int,default=1)
    parser.add_argument("--repeat-start",type=int,default=1)
    parser.add_argument("--output-dir",required=True)
    parser.add_argument("--workspace-root",help="Legacy metadata location; task assets are now pinned inside the official image")
    parser.add_argument("--base-url",default=get_base_url())
    parser.add_argument("--model",default=get_model())
    parser.add_argument("--infrastructure-image",default="mas-tac-infra:20261128")
    parser.add_argument("--service-host",default="127.0.0.1")
    parser.add_argument("--manage-bridge-forwarding",action="store_true")
    parser.add_argument("--max-tool-iterations",type=int,default=32)
    parser.add_argument("--tool-protocol",choices=["native","json"],default="native")
    parser.add_argument("--stale-evidence-jsonl")
    args=parser.parse_args()
    tasks=[args.task] if args.mode=="baseline" else args.tasks
    try:
        for task in tasks:
            load_profile(task)
        if not 1<=args.repeats<=1000 or args.repeat_start<1 or not 1<=args.max_tool_iterations<=100:
            raise TACError("invalid repeat/tool-iteration bounds")
        config=RuntimeConfig(infrastructure_image=args.infrastructure_image,service_host=args.service_host,
                             model_base_url=args.base_url,model=args.model,api_key=get_api_key(),
                             manage_bridge_forwarding=args.manage_bridge_forwarding,tool_protocol=args.tool_protocol)
        client=make_client(config)
        output=Path(args.output_dir)
        if output.exists():
            raise TACError("output directory already exists; choose a fresh experiment directory")
        output.mkdir(parents=True)
        if args.mode=="baseline":
            print(json.dumps(run_baseline(client,args.task,output,config),ensure_ascii=False))
            return
        from mas_faults.theagentcompany_communication_real import (
            build_experiment_config,load_stale_task_evidence,summarize_runs,render_summary_markdown)
        configuration=build_experiment_config(tasks,args.conditions,args.repeats,args.model,client.model_info.provider,
                                               stale_evidence_jsonl=args.stale_evidence_jsonl)
        configuration["runtime"]="isolated-tac-v2"
        configuration["infrastructure_image"]=args.infrastructure_image
        configuration["tool_protocol"]=args.tool_protocol
        (output/"experiment_config.json").write_text(json.dumps(configuration,indent=2))
        stale_reference=load_stale_task_evidence(Path(args.stale_evidence_jsonl)) if args.stale_evidence_jsonl else None
        stale=None;rows=[]
        for task in tasks:
            for repeat in range(args.repeat_start,args.repeat_start+args.repeats):
                for condition in args.conditions:
                    try:
                        row,evidence=run_communication(client,task=task,condition=condition,output=output,config=config,
                            stale=stale_reference if condition=="a12_stale_replay" and stale_reference else stale,
                            repeat_index=repeat,max_tool_iterations=args.max_tool_iterations)
                        stale=evidence
                    except Exception as error:
                        message=str(error)[-2000:] if isinstance(error,TACError) else "Model or workflow execution failed"
                        if config.api_key:
                            message=message.replace(config.api_key,"[provider-key]")
                        row={"benchmark":"TheAgentCompany","task_slug":task,"condition":condition,"repeat_index":repeat,
                             "evaluation_status":"error","error_type":type(error).__name__,"error":message,
                             "official_task_success":None,"final_task_success":None}
                    rows.append(row)
                    with (output/"theagentcompany_runs.jsonl").open("a") as file:
                        file.write(json.dumps(row,ensure_ascii=False)+"\n")
        summary=summarize_runs(rows)
        fields=sorted({key for row in rows for key in row})
        with (output/"theagentcompany_runs.csv").open("w",newline="") as file:
            writer=csv.DictWriter(file,fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({key:json.dumps(value,ensure_ascii=False) if isinstance(value,(dict,list)) else value for key,value in row.items()})
        (output/"theagentcompany_summary.json").write_text(json.dumps(summary,indent=2))
        (output/"theagentcompany_summary.md").write_text(render_summary_markdown(summary))
        print(json.dumps(summary))
        if summary["invalid_runs"]:
            raise SystemExit(2)
    except TACError as error:
        parser.exit(2,"TAC isolation error: "+str(error)+"\n")


if __name__ == "__main__":
    main()
