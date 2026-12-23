"""Parse completed ATEM blocks without treating raw string parameters as XML."""
import json
import re

from ..muse_messages import MESSAGE, TOOL
from ..protocal.openai_protocol import (
    DeltaFunctionCall, DeltaMessage, DeltaToolCall, ExtractedToolCallInformation, FunctionCall, ToolCall,
)
from ..tool_schema import convert_text_value, get_value
from .abstract_tool_parser import ToolParser, ToolParserManager, random_tool_call_id


_START = "<atem:function_calls>"
_END = "</atem:function_calls>"
_INVOKE = re.compile(r'<atem:invoke\s+name="([^"]+)">(.*?)</atem:invoke>', re.S)
_PARAMETER = re.compile(r'<atem:parameter\s+name="([^"]+)">(.*?)</atem:parameter>', re.S)


def _calls(message, request):
    recipient, sep, block = message.partition(MESSAGE)
    block = block.lstrip()
    if not sep or not block.startswith(_START):
        return []
    block = block[len(_START):]
    schemas = {}
    for tool in get_value(request, "tools") or ():
        fn = get_value(tool, "function", tool)
        schemas[get_value(fn, "name")] = get_value(fn, "parameters") or {}
    calls, offset = [], 0
    for invocation in _INVOKE.finditer(block):
        if block[offset:invocation.start()].strip():
            return []
        name, body = invocation.groups()
        if name != recipient or (schemas and name not in schemas):
            return []
        root = schemas.get(name, {})
        props = get_value(root, "properties") or {}
        args, cursor = {}, 0
        for param in _PARAMETER.finditer(body):
            key, text = param.groups()
            if body[cursor:param.start()].strip() or key in args:
                return []
            args[key] = convert_text_value(text, props.get(key), root)
            cursor = param.end()
        if body[cursor:].strip():
            return []
        calls.append(FunctionCall(name=name, arguments=json.dumps(args, ensure_ascii=False)))
        offset = invocation.end()
    return calls if not block[offset:].strip() else []


@ToolParserManager.register_module("muse_glimmer")
class MuseGlimmerToolParser(ToolParser):
    tool_call_start_token = TOOL

    def __init__(self, tokenizer):
        super().__init__(tokenizer)
        self.pending = ""
        self.index = 0

    @property
    def incomplete_tool_call(self):
        return self.pending.startswith(TOOL)

    def _consume(self, text, request, final=False):
        text = self.pending + text
        self.pending = ""
        content, functions = [], []
        while text:
            prefix, start, body = text.partition(TOOL)
            if not start:
                if not final:
                    for n in range(min(len(text), len(TOOL) - 1), 0, -1):
                        if TOOL.startswith(text[-n:]):
                            prefix, self.pending = text[:-n], text[-n:]
                            break
                content.append(prefix)
                break
            content.append(prefix)
            block, end, text = body.partition(_END)
            if not end:
                self.pending = start + body
                break
            functions.extend(_calls(block, request))
        return "".join(content) or None, functions

    def extract_tool_calls(self, model_output, request):
        self.pending = ""
        content, functions = self._consume(model_output, request, final=True)
        calls = [ToolCall(function=fn) for fn in functions]
        return ExtractedToolCallInformation(tools_called=bool(calls), tool_calls=calls, content=content)

    def extract_tool_calls_streaming(self, previous_text, current_text, delta_text, previous_token_ids,
                                     current_token_ids, delta_token_ids, request):
        content, functions = self._consume(delta_text, request)
        calls = []
        for fn in functions:
            calls.append(DeltaToolCall(index=self.index, type="function", id=random_tool_call_id(),
                                      function=DeltaFunctionCall(name=fn.name, arguments=fn.arguments)))
            self.index += 1
        return DeltaMessage(content=content, tool_calls=calls) if content or calls else None
