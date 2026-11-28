"""JSON tool transport for text-only OpenAI-compatible model servers."""
from __future__ import annotations
import json
from .contracts import TACError


def parse_tool_response(content: str, allowed: set[str]) -> tuple[str,dict]:
    text=content.strip()
    if text.startswith("```json\n") and text.endswith("```"):
        text=text[8:-3].strip()
    try:
        data=json.loads(text)
    except (ValueError,TypeError) as error:
        raise TACError("model did not return a JSON tool call") from error
    if isinstance(data,list) and len(data)==1:
        data=data[0]
    if isinstance(data,dict) and isinstance(data.get("arguments"),str):
        try:
            data["arguments"]=json.loads(data["arguments"])
        except ValueError as error:
            raise TACError("invalid encoded tool arguments") from error
    if not isinstance(data,dict) or not isinstance(data.get("name"),str) or data["name"] not in allowed or not isinstance(data.get("arguments"),dict):
        raise TACError("model selected an invalid tool or arguments")
    return data["name"],data["arguments"]
