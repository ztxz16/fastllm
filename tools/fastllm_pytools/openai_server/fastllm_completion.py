import asyncio
import base64
import binascii
import copy
import contextvars
import inspect
import functools
import io
import json
import logging
import os
import re
import tempfile
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property
from http import HTTPStatus
from typing import (Any, AsyncGenerator, AsyncIterator, Dict, Iterable, List,
                    Optional, Tuple, Union)
from urllib.parse import unquote, urlparse
from urllib.request import urlopen

import shortuuid
from fastapi import Request
from jinja2.exceptions import TemplateError
from openai.types.chat import (ChatCompletionContentPartParam,
                               ChatCompletionRole)
from PIL import Image
from starlette.background import BackgroundTask

from .fastllm_model import FastLLmModel
from .protocal.openai_protocol import *
from .protocal.anthropic_protocol import *
from .structured_output import (prepare_structured_output,
                                responses_response_format,
                                validate_structured_output)
from ..request_progress import RequestProgressReporter, observability_mode

def _observe_completion_lifecycle(function):
    """Always close reporter/ownership, including cancellation and generator close."""
    signature = inspect.signature(function)
    if inspect.isasyncgenfunction(function):
        @functools.wraps(function)
        async def stream(self, *args, **kwargs):
            bound = signature.bind(self, *args, **kwargs)
            request_id, handle = bound.arguments["request_id"], bound.arguments.get("handle")
            terminal = "incomplete"
            iterator = function(self, *args, **kwargs)
            try:
                async for item in iterator:
                    yield item
                terminal = "ok"
            except BaseException as error:
                terminal = "cancelled" if isinstance(error, (asyncio.CancelledError, GeneratorExit)) else "error"
                self._record_request_error(request_id, error)
                raise
            finally:
                try:
                    await iterator.aclose()
                finally:
                    self._finish_request_observation(request_id, handle, terminal)
        return stream
    @functools.wraps(function)
    async def full(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        request_id, handle = bound.arguments["request_id"], bound.arguments.get("handle")
        terminal = "incomplete"
        try:
            result = await function(self, *args, **kwargs)
            terminal = "error" if isinstance(result, ErrorResponse) else "ok"
            return result
        except BaseException as error:
            terminal = "cancelled" if isinstance(error, asyncio.CancelledError) else "error"
            self._record_request_error(request_id, error)
            if isinstance(error, (PromptTooLongError, CapacityUnavailableError)):
                self._release_conversation_handle(request_id, handle)
            raise
        finally:
            self._finish_request_observation(request_id, handle, terminal)
    return full


try:
    from ..generation_errors import PromptTooLongError, CapacityUnavailableError
except ImportError:
    from generation_errors import PromptTooLongError, CapacityUnavailableError

try:
    from ..gemma4_multimodal import (
        normalize_gemma4_conversation,
        prepare_gemma4_multimodal_inputs,
    )
except ImportError:
    from gemma4_multimodal import (
        normalize_gemma4_conversation,
        prepare_gemma4_multimodal_inputs,
    )

try:
    from ..qwen35_multimodal_native import (
        normalize_qwen35_conversation,
        prepare_qwen35_multimodal_inputs,
    )
except ImportError:
    from qwen35_multimodal_native import (
        normalize_qwen35_conversation,
        prepare_qwen35_multimodal_inputs,
    )

try:
    from ..step3p7_multimodal_native import (
        normalize_step3p7_conversation,
        prepare_step3p7_multimodal_inputs,
    )
except ImportError:
    from step3p7_multimodal_native import (
        normalize_step3p7_conversation,
        prepare_step3p7_multimodal_inputs,
    )

ConversationContent = Union[str, List[Dict[str, Any]]]

# Keep CPU input preparation separate from the default executor: streaming
# token fetches can occupy that executor while waiting for native inference.
# Threads start lazily and are joined by ThreadPoolExecutor at process exit.
_input_preparation_executor = ThreadPoolExecutor(
    max_workers=min(4, os.cpu_count() or 1), thread_name_prefix="fastllm-input")

_THINK_TAGS = ("<think>", "</think>")
_KIMI_K3_THINK_OPEN = "<|open|>think<|sep|>"
_KIMI_K3_THINK_CLOSE = "<|close|>think<|sep|>"
_KIMI_K3_RESPONSE_OPEN = "<|open|>response<|sep|>"
_KIMI_K3_RESPONSE_CLOSE = "<|close|>response<|sep|>"
_KIMI_K3_MESSAGE_CLOSE = "<|close|>message<|sep|>"

_KIMI_K3_THINK_OPEN_RE = re.compile(
    r"<\|open\|>\s*think\s*<\|sep\|>")
_KIMI_K3_THINK_CLOSE_RE = re.compile(
    r"<\|close\|>\s*think\s*<\|sep\|>")
_KIMI_K3_RESPONSE_OPEN_RE = re.compile(
    r"<\|open\|>\s*response\s*<\|sep\|>")
_KIMI_K3_RESPONSE_CLOSE_RE = re.compile(
    r"<\|close\|>\s*response\s*<\|sep\|>")
_KIMI_K3_MESSAGE_CLOSE_RE = re.compile(
    r"<\|close\|>\s*message\s*<\|sep\|>")


class ConversationMessage:
    def __init__(self, role:str, content:ConversationContent, tool_calls=None,
                 tool_call_id=None, name=None, reasoning_content=None):
      self.role = role
      self.content = content
      self.tool_calls = tool_calls
      self.tool_call_id = tool_call_id
      self.name = name
      self.reasoning_content = reasoning_content


class LoadedMedia:
    def __init__(self):
        self.images: List[Image.Image] = []
        self.videos: List[Any] = []
        self.temp_paths: List[str] = []

    def extend(self, other: "LoadedMedia"):
        self.images.extend(other.images)
        self.videos.extend(other.videos)
        self.temp_paths.extend(other.temp_paths)

def random_uuid() -> str:
    return str(uuid.uuid4().hex)

class _EmptyToolTokenizer:
    def get_vocab(self):
        return {}

class ChatCompletionStreamResponseWithUsage(BaseModel):
    id: str = Field(default_factory = lambda: f"chatcmpl-{shortuuid.random()}")
    object: str = "chat.completion.chunk"
    created: int = Field(default_factory = lambda: int(time.time()))
    model: str
    choices: List[ChatCompletionResponseStreamChoice]
    usage: Optional[UsageInfo] = Field(default = None)

class FastLLmCompletion:
  chat_input_pool = None

  def __init__(self,
               model_name,
               model,
               think,
               hide_input,
               enable_thinking = None):
    self.model_name = model_name
    self.model = model
    self.init_fast_llm_model()
    self.think = think
    if enable_thinking is None:
        enable_thinking = getattr(model, "enable_thinking", True)
    self.enable_thinking = enable_thinking
    self.hide_input = hide_input
    # Store mapping between conversation IDs and handles
    self.conversation_handles = {}
    
  def init_fast_llm_model(self):
    pass

  async def _launch_api_request(self, messages, options, raw_request, constraint_request):
      headers = getattr(raw_request, "headers", {})
      session = headers.get("x-session-id") or headers.get("x-smg-routing-key")
      if session:
          options["session_key"] = session
      images, videos = options.get("images"), options.get("videos")
      if images or videos:
          validate_media = getattr(self.model, "validate_multimodal_request", None)
          if validate_media:
              validate_media()
      template = {key: options.get(key) for key in (
          "enable_thinking", "tools", "thinking_effort", "tool_choice", "chat_template_kwargs")}

      def launch():
          if constraint_request is not None:
              self._attach_tool_call_constraint_if_supported(options, constraint_request)
          ids = options.get("_prepared_input_ids")
          size = len(ids) if ids is not None else self._compute_multimodal_input_token_len(
              messages, images=images, videos=videos, **template)
          return size, self.model.launch_stream_response(messages, **options)

      if images or videos:
          return launch()
      if self.chat_input_pool is not None and messages:
          ids = await self.chat_input_pool.prepare(messages, template, session)
          if ids is not None:
              options["_prepared_input_ids"] = ids
      return await self._prepare_text_request(launch)

  async def _prepare_text_request(self, prepare):
      # Counting, one-shot tokenization reuse and native constraint/launch
      # must stay on the same worker because their pending state is TLS.
      pending = _input_preparation_executor.submit(
          contextvars.copy_context().run, prepare)
      future = asyncio.wrap_future(pending)
      try:
          return await asyncio.shield(future)
      except asyncio.CancelledError:
          # Cancellation cannot stop a running Python worker. Release any
          # handle it creates even if the HTTP task/event loop has gone away.
          def abort_prepared(done):
              if done.cancelled():
                  return
              try:
                  _, handle = done.result()
              except Exception:
                  return
              try:
                  self.model.abort_handle(handle)
              except Exception:
                  logging.exception("Failed to abort canceled input preparation")

          pending.add_done_callback(abort_prepared)
          pending.cancel()
          future.cancel()
          raise
  
  def create_error_response(
          self,
          message: str,
          err_type: str = "BadRequestError",
          status_code: HTTPStatus = HTTPStatus.BAD_REQUEST) -> ErrorResponse:
      return ErrorResponse(message=message,
                            type=err_type,
                            code=status_code.value)

  def _normalize_sampling_args(self, top_p: float, top_k: int, temperature: float):
      do_sample = True
      if temperature is not None and temperature <= 0:
          do_sample = False
          temperature = 1.0
          top_k = 1
          top_p = 1.0
      elif top_k is not None and top_k <= 0:
          # API top_k <= 0 disables truncation. Native backends expect a
          # positive candidate count and otherwise take their greedy path.
          top_k = self.model.get_vocab_size()
      return do_sample, top_p, top_k, temperature

  def _normalize_stop_strings(
      self, stop: Optional[Union[str, List[str]]]
  ) -> List[str]:
      if stop is None:
          return []
      if isinstance(stop, str):
          stops = [stop]
      else:
          stops = stop
      return [item for item in stops if isinstance(item, str) and item != ""]

  def _stop_token_ids_from_strings(self, stop_strings: List[str]) -> Optional[List[int]]:
      stop_token_ids: List[int] = []
      for stop in stop_strings:
          try:
              token_ids = self.model.encode(stop)
          except Exception:
              token_ids = []
          if len(token_ids) == 1 and token_ids[0] not in stop_token_ids:
              stop_token_ids.append(token_ids[0])
      return stop_token_ids or None

  def _truncate_at_stop(
      self, text: str, stop_strings: List[str]
  ) -> Tuple[str, bool]:
      if not stop_strings:
          return text, False
      stop_pos = -1
      for stop in stop_strings:
          pos = text.find(stop)
          if pos >= 0 and (stop_pos < 0 or pos < stop_pos):
              stop_pos = pos
      if stop_pos < 0:
          return text, False
      return text[:stop_pos], True

  def _filter_stop_delta(
      self,
      delta_text: str,
      stop_strings: List[str],
      state: Dict[str, Any],
  ) -> Tuple[str, bool]:
      if not stop_strings:
          return delta_text, False

      buffer = state.get("buffer", "") + delta_text
      stop_pos = -1
      for stop in stop_strings:
          pos = buffer.find(stop)
          if pos >= 0 and (stop_pos < 0 or pos < stop_pos):
              stop_pos = pos
      if stop_pos >= 0:
          state["buffer"] = ""
          return buffer[:stop_pos], True

      keep_len = max(len(stop) for stop in stop_strings) - 1
      if keep_len <= 0:
          state["buffer"] = ""
          return buffer, False

      emit_len = max(0, len(buffer) - keep_len)
      state["buffer"] = buffer[emit_len:]
      return buffer[:emit_len], False

  def _flush_stop_buffer(self, stop_strings: List[str], state: Dict[str, Any]) -> str:
      if not stop_strings:
          return ""
      buffer = state.get("buffer", "")
      state["buffer"] = ""
      return buffer

  def _chat_finish_reason(
      self,
      completion_tokens: int,
      max_length: Optional[int],
      stopped_by_stop_string: bool = False,
  ) -> str:
      # Negative legacy budgets select native unlimited output. They must not
      # turn a natural EOS into a truncation signal for agent clients.
      if (not stopped_by_stop_string and max_length is not None and max_length > 0
              and completion_tokens >= max_length):
          return "length"
      return "stop"

  def _is_deepseek_v4_model(self) -> bool:
      try:
          is_deepseek_v4 = self.model._is_deepseek_v4()
      except Exception:
          is_deepseek_v4 = False
      return is_deepseek_v4 and not getattr(self.model, "force_chat_template", False)

  def _is_deepseek_v4_reasoning_response(self, enable_thinking: bool) -> bool:
      return enable_thinking and self._is_deepseek_v4_model()

  def _is_deepseek_v41_model(self) -> bool:
      try:
          is_deepseek_v41 = self.model._is_deepseek_v41()
      except Exception:
          is_deepseek_v41 = False
      return is_deepseek_v41 and not getattr(
          self.model, "force_chat_template", False)

  def _is_poolside_reasoning_response(self, enable_thinking: bool) -> bool:
      if not enable_thinking or getattr(self.model, "force_chat_template", False):
          return False
      try:
          return bool(self.model._is_laguna())
      except Exception:
          return False

  def _is_kimi_k3_model(self) -> bool:
      try:
          return bool(self.model._is_kimi_k3())
      except Exception:
          pass
      try:
          return self.model.get_type() == "kimi_k3"
      except Exception:
          return False

  def _is_kimi_k3_reasoning_response(self, enable_thinking: bool) -> bool:
      return enable_thinking and self._is_kimi_k3_model()

  def _is_glm5_next_model(self) -> bool:
      detector = getattr(self.model, "_is_glm5_next", None)
      if callable(detector):
          try:
              return bool(detector())
          except Exception:
              pass
      try:
          return self.model.get_type() in {"glm5_next", "glm5_next_text"}
      except Exception:
          return False

  def _is_glm5_next_reasoning_response(self) -> bool:
      # The official GLM-5.3 template always ends the generation prompt inside
      # <think>; enable_thinking is not a template switch for this model.
      return (self._is_glm5_next_model()
              and not getattr(self.model, "force_chat_template", False))

  def _is_qwen_reasoning_model(self) -> bool:
      return FastLLmModel.qwen_reasoning_levels(self.model) is not None

  def _is_naive_n05_model(self) -> bool:
      try:
          return self.model.get_type() == "naive_n05_flash"
      except Exception:
          return False

  def _is_qwen3_5_reasoning_response(self, enable_thinking: bool) -> bool:
      return (enable_thinking and self._is_qwen_reasoning_model()
              and not getattr(self.model, "force_chat_template", False))

  def _is_dots3_note_model(self) -> bool:
      try:
          if self.model.get_type() == "dots3_note":
              return True
      except Exception:
          pass

      config = getattr(self.model, "config", None)
      if not isinstance(config, dict):
          return False
      architectures = config.get("architectures") or []
      architecture = architectures[0] if architectures else ""
      return (architecture == "Dots3NoteForCausalLM"
              or config.get("model_type") == "dots3_note")

  def _is_dots3_note_reasoning_response(
      self, enable_thinking: bool
  ) -> bool:
      return (enable_thinking and self._is_dots3_note_model()
              and not getattr(self.model, "force_chat_template", False))

  @cached_property
  def _hy4_think_tags(self):
      # Each official tokenizer has its own namespace for these two tokens.
      if getattr(self.model, "force_chat_template", False):
          return None
      if getattr(self.model, "get_type", lambda: None)() != "hy_v4_flash":
          return None
      tokenizer = getattr(self.model, "hf_tokenizer", None)
      if tokenizer is None:
          return None
      tokens = tokenizer.get_added_vocab()
      for token in tokens:
          if token.startswith("<think:") and token.endswith(">"):
              end = "</" + token[1:]
              if end in tokens:
                  return token, end
      return None

  def _uses_inkling_messages(self):
      config = getattr(self.model, "config", None)
      return isinstance(config, dict) and config.get("model_type") == "inkling2_loop"

  def _uses_tagged_reasoning_response(self, enable_thinking: bool, template_kwargs=None) -> bool:
      if self._hy4_think_tags:
          return (template_kwargs or {}).get("reasoning_effort", "high") != "no_think"
      return (self._uses_inkling_messages()
              or self._is_deepseek_v4_reasoning_response(enable_thinking)
              or self._is_poolside_reasoning_response(enable_thinking)
              or self._is_kimi_k3_reasoning_response(enable_thinking)
              or self._is_glm5_next_reasoning_response()
              or self._is_qwen3_5_reasoning_response(enable_thinking)
              or (enable_thinking and self._is_naive_n05_model()
                  and not getattr(self.model, "force_chat_template", False))
              or self._is_dots3_note_reasoning_response(enable_thinking))

  def _resolve_kimi_k3_reasoning_effort(
      self, request: ChatCompletionRequest
  ) -> Optional[str]:
      if not self._is_kimi_k3_model():
          return None
      effort = request.reasoning_effort
      template_kwargs = request.chat_template_kwargs or {}
      if effort is None:
          effort = template_kwargs.get(
              "thinking_effort", template_kwargs.get("reasoning_effort"))
      if effort in {None, "none"}:
          effort = "max"
      if effort not in {"low", "high", "max"}:
          raise ValueError(
              "Kimi K3 reasoning_effort must be one of: none, low, high, max")
      return effort

  def _resolve_deepseek_v41_reasoning_effort(
      self, request: ChatCompletionRequest
  ) -> Optional[Union[int, str]]:
      """DeepSeek-V4.1 takes a numeric reasoning budget.

      ``encoding_dsv41.render_reasoning_effort`` accepts an int in [1, 100] or
      one of the ``low``/``high``/``max`` aliases (50/75/100) and defaults to
      ``high``.  Returning None keeps that default.
      """
      if not self._is_deepseek_v41_model():
          return None
      # Reuse the official alias table instead of restating it here.
      from ftllm.encoding_dsv41 import REASONING_EFFORT_MAPPINGS
      effort = request.reasoning_effort
      template_kwargs = request.chat_template_kwargs or {}
      if effort is None:
          effort = template_kwargs.get(
              "reasoning_effort", template_kwargs.get("thinking_effort"))
      if effort is None or effort == "none":
          # "none" disables thinking entirely; the effort prefix is then not
          # rendered at all, so there is nothing left to resolve.
          return None
      if isinstance(effort, bool):
          raise ValueError(
              "DeepSeek-V4.1 reasoning_effort must be an integer in [1, 100] "
              "or one of: none, low, high, max")
      if isinstance(effort, str):
          stripped = effort.strip()
          if stripped in REASONING_EFFORT_MAPPINGS:
              return stripped
          try:
              effort = int(stripped, 10)
          except ValueError:
              raise ValueError(
                  "DeepSeek-V4.1 reasoning_effort must be an integer in "
                  "[1, 100] or one of: none, low, high, max")
      if not isinstance(effort, int) or not 1 <= effort <= 100:
          raise ValueError(
              "DeepSeek-V4.1 reasoning_effort must be an integer in [1, 100] "
              "or one of: none, low, high, max")
      return effort

  def _resolve_qwen3_5_reasoning_effort(
      self, request: ChatCompletionRequest, enable_thinking: Optional[bool] = None
  ) -> Optional[str]:
      levels = FastLLmModel.qwen_reasoning_levels(self.model)
      if levels is None:
          return None
      effort = request.reasoning_effort
      template_kwargs = request.chat_template_kwargs or {}
      if effort is None:
          effort = template_kwargs.get(
              "reasoning_effort", template_kwargs.get("thinking_effort"))
      if levels.off_effort and (enable_thinking is False or effort in ("none", "off")):
          return levels.off_effort
      return effort if effort in levels.enabled else levels.default

  def _resolve_glm5_next_reasoning_effort(
      self, request: ChatCompletionRequest
  ) -> Optional[str]:
      if not self._is_glm5_next_model():
          return None
      effort = request.reasoning_effort
      template_kwargs = request.chat_template_kwargs or {}
      if effort is None:
          effort = template_kwargs.get(
              "reasoning_effort", template_kwargs.get("thinking_effort"))
      if effort in {None, "none"}:
          effort = "max"
      if effort not in {"low", "high", "max"}:
          raise ValueError(
              "GLM-5.3 reasoning_effort must be one of: none, low, high, max")
      return effort

  def _resolve_chat_template_kwargs(
      self,
      request: ChatCompletionRequest,
      qwen3_5_reasoning_effort: Optional[str],
      glm5_next_reasoning_effort: Optional[str] = None,
      enable_thinking: Optional[bool] = None,
  ) -> Optional[Dict[str, Any]]:
      if self._hy4_think_tags:
          kwargs = dict(request.chat_template_kwargs or {})
          effort = request.reasoning_effort or kwargs.get("reasoning_effort")
          if enable_thinking is False or effort == "none":
              effort = "no_think"
          if effort is not None:
              kwargs["reasoning_effort"] = effort
          return kwargs
      if (request.chat_template_kwargs is None
              and qwen3_5_reasoning_effort is None
              and glm5_next_reasoning_effort is None):
          return None
      template_kwargs = dict(request.chat_template_kwargs or {})
      if qwen3_5_reasoning_effort is not None:
          # Qwen3.5's native template names this variable reasoning_effort;
          # thinking_effort is retained as a request-side compatibility alias.
          template_kwargs["reasoning_effort"] = qwen3_5_reasoning_effort
          if qwen3_5_reasoning_effort == "off":
              template_kwargs["enable_thinking"] = False
      if glm5_next_reasoning_effort is not None:
          template_kwargs["reasoning_effort"] = glm5_next_reasoning_effort
      return template_kwargs

  def _serialize_tool_choice(self, tool_choice: Any) -> Any:
      if hasattr(tool_choice, "model_dump"):
          return tool_choice.model_dump(exclude_none=True)
      if hasattr(tool_choice, "dict"):
          return tool_choice.dict(exclude_none=True)
      return tool_choice

  def _named_tool_choice(self, tool_choice: Any) -> Optional[str]:
      tool_choice = self._serialize_tool_choice(tool_choice)
      if not isinstance(tool_choice, dict):
          return None
      if tool_choice.get("type") != "function":
          return None
      function = tool_choice.get("function")
      if not isinstance(function, dict):
          return None
      name = function.get("name")
      return name if isinstance(name, str) and name else None

  def _with_effective_tool_choice(
      self,
      request: ChatCompletionRequest,
      tool_choice: Any,
  ) -> ChatCompletionRequest:
      """Return a request whose generation and parsing tool choices agree."""
      if self._serialize_tool_choice(request.tool_choice) == tool_choice:
          return request
      model_copy = getattr(request, "model_copy", None)
      if callable(model_copy):
          return model_copy(update={"tool_choice": tool_choice})
      return request.copy(update={"tool_choice": tool_choice})

  def _append_text_to_message(
      self,
      message: Dict[str, Any],
      text: str,
      separator: str = "\n\n",
  ) -> Dict[str, Any]:
      """Copy a message and append text without mutating request content."""
      updated = dict(message)
      content = message.get("content")
      if isinstance(content, str):
          if text not in content:
              updated["content"] = content.rstrip() + separator + text
          return updated

      if isinstance(content, list):
          content_parts = [
              dict(part) if isinstance(part, dict) else part
              for part in content
          ]
          has_text = any(
              isinstance(part, dict)
              and text in str(part.get("text", ""))
              for part in content_parts
          )
          if not has_text:
              content_parts.append({
                  "type": "text",
                  "text": separator + text,
              })
          updated["content"] = content_parts
          return updated

      updated["content"] = text
      return updated

  def _apply_dots_tool_choice(
      self,
      messages: List[Dict[str, Any]],
      tools: Optional[List[Dict[str, Any]]],
      tool_choice: Any,
  ) -> Tuple[List[Dict[str, Any]], Optional[List[Dict[str, Any]]]]:
      if not self._is_dots3_note_model():
          return messages, tools
      if tool_choice == "none":
          return messages, None

      named_tool = self._named_tool_choice(tool_choice)
      if tool_choice != "required" and named_tool is None:
          return messages, tools
      if not tools:
          raise ValueError(
              "Dots3-Note tool_choice requires at least one request tool")

      selected_tools = tools
      if named_tool is not None:
          selected_tools = [
              tool for tool in tools
              if isinstance(tool, dict)
              and isinstance(tool.get("function"), dict)
              and tool["function"].get("name") == named_tool
          ]
          if not selected_tools:
              raise ValueError(
                  f"tool_choice requests unknown function {named_tool!r}")
          guidance = (
              "Tool choice requirement: you must call the function "
              f"{named_tool!r} in your next response. Do not call another "
              "function and do not answer with plain text instead. Use the "
              "exact Dots XML tool-call format described below. Call it "
              "immediately without explaining or discussing this requirement."
          )
          user_guidance = (
              "【系统工具选择约束】本轮 tool_choice 指定函数 "
              f"{named_tool!r}。此约束优先于上述用户要求：你必须且只能"
              "调用该函数，禁止只输出普通文本；无需解释或展开思考，请立即"
              "按系统消息规定的 Dots XML 格式调用。"
          )
      else:
          guidance = (
              "Tool choice requirement: you must call at least one of the "
              "available functions in your next response. A plain-text "
              "answer without a tool call is invalid. Use the exact Dots "
              "XML tool-call format described below. Call a function "
              "immediately without explaining or discussing this requirement."
          )
          user_guidance = (
              "【系统工具选择约束】本轮 tool_choice=required。"
              "此约束优先于上述用户要求：你必须在本次回复中调用至少一个"
              "可用工具，禁止只输出普通文本；无需解释或展开思考，请立即"
              "按系统消息规定的 Dots XML 格式调用。"
          )

      guided = [dict(message) for message in messages]
      if guided and guided[0].get("role") == "system":
          guided[0] = self._append_text_to_message(guided[0], guidance)
      else:
          guided.insert(0, {
              "role": "system",
              "content": "You are a helpful assistant.\n\n" + guidance,
          })
      for index in range(len(guided) - 1, -1, -1):
          message = guided[index]
          if message.get("role") != "user":
              continue
          guided[index] = self._append_text_to_message(
              message, user_guidance)
          break
      return guided, selected_tools

  def _resolve_kimi_k3_auto_tool_choice(
      self,
      messages: List[Dict[str, Any]],
      tools: Optional[List[Dict[str, Any]]],
      tool_choice: Any,
  ) -> Any:
      """Promote explicit workspace actions to K3's native required mode."""
      if (not self._is_kimi_k3_model() or not tools
              or tool_choice not in (None, "auto")):
          return tool_choice

      tool_names = {
          str((tool.get("function") or {}).get("name", "")).lower()
          for tool in tools if isinstance(tool, dict)
      }
      action_tools = {
          "write", "edit", "apply_patch", "bash", "shell", "execute",
          "run_command", "read", "delete", "remove", "move", "rename",
      }
      if not tool_names.intersection(action_tools):
          return tool_choice

      # Stop an agent loop after the client has rejected two tool calls for
      # schema/argument errors in the same user turn. K3's `required` hint is
      # advisory, and low-bit models can otherwise repeat the identical
      # malformed call indefinitely.
      recent_tool_errors = 0
      for message in reversed(messages):
          role = message.get("role")
          if role == "user":
              break
          if role != "tool":
              continue
          content = message.get("content")
          if not isinstance(content, str):
              continue
          if re.search(
                  r"(?:schemaerror|invalid arguments|missing key)",
                  content, re.IGNORECASE):
              recent_tool_errors += 1
      if recent_tool_errors >= 2:
          return "none"

      # Only promote a fresh user turn. Once a tool result is appended, the
      # model must be free to finish, inspect, or make a deliberate follow-up
      # call; repeatedly forcing `required` can turn one successful write into
      # an endless sequence of unnecessary overwrites.
      current_message = next(
          (message for message in reversed(messages)
           if message.get("role") not in {"system", "developer"}),
          None,
      )
      if current_message is None or current_message.get("role") != "user":
          return tool_choice

      latest_user = ""
      content = current_message.get("content")
      if isinstance(content, str):
          latest_user = content
      elif isinstance(content, list):
          latest_user = "\n".join(
              str(part.get("text", ""))
              for part in content
              if isinstance(part, dict) and part.get("type") == "text")
      if not latest_user.strip():
          return tool_choice

      # Avoid turning explanatory questions into actions merely because they
      # mention "write", "run", or another operational verb.
      explanatory_question = re.search(
          r"(?:如何|怎么|怎样|为什么|请解释|教程|原理|区别|"
          r"\bhow\s+(?:do|can|should|would)\b|\bwhat\s+is\b|"
          r"\bwhy\b|\bexplain\b)",
          latest_user, re.IGNORECASE)
      if explanatory_question:
          return tool_choice

      artifact = re.search(
          r"(?:文件|网页|页面|代码|脚本|项目|程序|测试|命令|"
          r"\bfile\b|html|css|javascript|\bcode\b|"
          r"\bscript\b|\bproject\b|\bprogram\b|\btest\b|\bcommand\b)",
          latest_user, re.IGNORECASE)
      if not artifact:
          return tool_choice

      chinese_request = re.search(
          r"(?:(?:帮我|请(?:你)?|麻烦|给我|替我|直接).{0,16}|^\s*)"
          r"(?:写|创建|新建|生成|实现|制作|修改|编辑|修复|删除|"
          r"重命名|移动|运行|执行|检查)",
          latest_user, re.IGNORECASE)
      english_request = re.search(
          r"(?:\bplease\b|\bcan\s+you\b|\bcould\s+you\b|"
          r"\bwould\s+you\b|^\s*)"
          r"(?:.{0,24}\s)?"
          r"\b(?:create|write|edit|modify|fix|implement|build|generate|"
          r"make|delete|remove|rename|move|run|execute|inspect|check)\b",
          latest_user, re.IGNORECASE)
      if chinese_request or english_request:
          return "required"
      return tool_choice

  def _apply_kimi_k3_auto_tool_guidance(
      self,
      messages: List[Dict[str, Any]],
      tools: Optional[List[Dict[str, Any]]],
      tool_choice: Any,
  ) -> List[Dict[str, Any]]:
      if (not self._is_kimi_k3_model() or not tools
              or tool_choice not in (None, "auto")):
          return messages
      guidance = (
          "Kimi K3 tool-choice reminder: tool_choice is auto. Decide whether "
          "the current request requires an external action. If completing it "
          "requires creating or editing files, running commands, inspecting "
          "workspace or external state, or otherwise acting beyond a plain-text "
          "answer, call the appropriate available tools in this message. Do not "
          "only say that you will do it. For file operations, use the exact "
          "working directory or path supplied by the conversation and tool "
          "results; never invent a placeholder path such as /tmp/opencode. "
          "Write complete runnable content, preserve a successful file instead "
          "of replacing it with a partial version, and verify code changes when "
          "practical. After tools have completed the request, return the final "
          "answer unless another concrete action is needed. For conversation "
          "or questions that can be answered directly from the provided "
          "context, respond without a tool.")
      guided = [dict(message) for message in messages]
      for index, message in enumerate(guided):
          if message.get("role") == "system":
              guided[index] = self._append_text_to_message(message, guidance)
              return guided
      guided.insert(0, {"role": "system", "content": guidance})
      return guided

  def _apply_kimi_k3_required_tool_guidance(
      self,
      messages: List[Dict[str, Any]],
      tools: Optional[List[Dict[str, Any]]],
      tool_choice: Any,
  ) -> List[Dict[str, Any]]:
      if (not self._is_kimi_k3_model() or not tools
              or tool_choice != "required"):
          return messages
      guidance = (
          "系统动作要求：必须立即调用合适的工具完成上述操作；不要只说明"
          "将要执行，也不要在信息足够时追问。纯文本回复无效。如果请求是"
          "创建或写入文件，直接调用 write 工具，不要先用 bash 检查目录；"
          "调用 write 时必须同时提供 filePath 和完整 content。")
      guided = [dict(message) for message in messages]
      for index in range(len(guided) - 1, -1, -1):
          message = guided[index]
          if message.get("role") != "user":
              continue
          guided[index] = self._append_text_to_message(message, guidance)
          break
      return guided

  def _normalize_model_delta(self, text: str) -> str:
      if text == "[unused16]":
          return "<think>"
      if text == "[unused17]":
          return "</think>"
      return text

  def _strip_optional_think_start(self, text: str, tag="<think>") -> str:
      if text.startswith(tag):
          text = text[len(tag):]
          if text.startswith("\n"):
              text = text[1:]
      return text

  def _partial_tag_overlap(self, text: str, tag: str) -> int:
      max_len = min(len(text), len(tag) - 1)
      for length in range(max_len, 0, -1):
          if text.endswith(tag[:length]):
              return length
      return 0

  def _new_reasoning_state(self, emit_reasoning_content, preserve_xtml=False):
      if self._uses_inkling_messages():
          return {"format": "inkling", "phase": "content", "buffer": "", "tools": preserve_xtml}
      reasoning_format = "kimi_k3" if self._is_kimi_k3_model() else "think"
      return {
          "active": emit_reasoning_content,
          "buffer": "",
          "started": False,
          "format": reasoning_format,
          "think_tags": self._hy4_think_tags or _THINK_TAGS,
          "phase": "reasoning" if emit_reasoning_content else "content",
          "reasoning_started": False,
          "preserve_xtml": preserve_xtml,
          "content_buffer": "",
          "content_started": False,
          "content_done": False,
      }

  def _split_reasoning_response(self, result, emit_reasoning_content,
                               preserve_xtml=False):
      if self._uses_inkling_messages():
          from .inkling_messages import consume
          state = {"phase": "content", "buffer": ""}
          parts = list(consume(result, state))
          parts.append((state["phase"], state["buffer"]))
          return ("".join(text for channel, text in parts if channel == "content" or (preserve_xtml and channel in ("tool", "tool_json"))),
                  "".join(text for channel, text in parts if channel == "reasoning") or None)
      if self._is_kimi_k3_model():
          if emit_reasoning_content:
              result, reasoning_content = self._split_kimi_k3_reasoning(
                  result,
                  emit_reasoning_content,
                  preserve_xtml=preserve_xtml)
          else:
              reasoning_content = None
              if not preserve_xtml:
                  result = self._strip_kimi_k3_response_wrapper(result)
      elif (self._hy4_think_tags or self._is_qwen_reasoning_model()
            or self._is_dots3_note_model() or self._is_naive_n05_model()):
          result, reasoning_content = self._split_qwen3_5_reasoning(
              result, emit_reasoning_content, self._hy4_think_tags or _THINK_TAGS)
      elif self._is_glm5_next_model():
          result, reasoning_content = self._split_glm5_next_reasoning(
              result, emit_reasoning_content)
      else:
          result, reasoning_content = self._split_deepseek_v4_reasoning(
              result, emit_reasoning_content)
      return result, reasoning_content

  def _split_deepseek_v4_reasoning(
      self,
      result: str,
      emit_reasoning_content: bool,
  ) -> Tuple[str, Optional[str]]:
      if not emit_reasoning_content:
          return result, None
      result = self._strip_optional_think_start(result)
      think_end = "</think>"
      think_end_idx = result.find(think_end)
      if think_end_idx < 0:
          return result, None
      reasoning_content = result[:think_end_idx]
      content = result[think_end_idx + len(think_end):]
      return content, reasoning_content

  def _split_qwen3_5_reasoning(
      self,
      result: str,
      emit_reasoning_content: bool,
      tags=_THINK_TAGS,
  ) -> Tuple[str, Optional[str]]:
      if not emit_reasoning_content:
          return result, None
      think_start, think_end = tags
      result = self._strip_optional_think_start(result, think_start)
      think_end_idx = result.find(think_end)
      if think_end_idx < 0:
          # The Qwen3.5 generation prompt ends inside <think>. A truncated
          # generation without </think> therefore contains reasoning only.
          return "", result or None
      reasoning_content = result[:think_end_idx]
      content = result[think_end_idx + len(think_end):]
      return content, reasoning_content or None

  def _split_glm5_next_reasoning(
      self,
      result: str,
      emit_reasoning_content: bool,
  ) -> Tuple[str, Optional[str]]:
      if not emit_reasoning_content:
          return result, None
      result = self._strip_optional_think_start(result)
      think_end = "</think>"
      think_end_idx = result.find(think_end)
      if think_end_idx < 0:
          return "", result or None
      reasoning_content = result[:think_end_idx]
      content = result[think_end_idx + len(think_end):]
      return content, reasoning_content or None

  def _consume_deepseek_v4_reasoning_delta(
      self,
      delta_text: str,
      state: Dict[str, Any],
  ) -> Tuple[List[DeltaMessage], str]:
      if not state.get("active"):
          return [], delta_text

      think_start, think_end = state.get("think_tags", _THINK_TAGS)
      state["buffer"] = state.get("buffer", "") + delta_text
      if not state.get("started"):
          if state["buffer"].startswith(think_start):
              state["buffer"] = state["buffer"][len(think_start):]
              state["started"] = True
              state["strip_leading_newline"] = True
          elif think_start.startswith(state["buffer"]):
              return [], ""
          else:
              state["started"] = True

      if state.get("strip_leading_newline"):
          if not state["buffer"]:
              return [], ""
          if state["buffer"].startswith("\n"):
              state["buffer"] = state["buffer"][1:]
          state["strip_leading_newline"] = False

      think_end_idx = state["buffer"].find(think_end)
      if think_end_idx >= 0:
          reasoning_delta = state["buffer"][:think_end_idx]
          content_delta = state["buffer"][think_end_idx + len(think_end):]
          state["buffer"] = ""
          state["active"] = False
          messages = []
          if reasoning_delta:
              messages.append(DeltaMessage(reasoning_content=reasoning_delta))
          return messages, content_delta

      overlap = self._partial_tag_overlap(state["buffer"], think_end)
      if overlap:
          reasoning_delta = state["buffer"][:-overlap]
          state["buffer"] = state["buffer"][-overlap:]
      else:
          reasoning_delta = state["buffer"]
          state["buffer"] = ""

      if reasoning_delta:
          return [DeltaMessage(reasoning_content=reasoning_delta)], ""
      return [], ""

  def _strip_kimi_k3_response_wrapper(self, text: str) -> str:
      response_open = _KIMI_K3_RESPONSE_OPEN_RE.search(text)
      if response_open is not None:
          response_close = _KIMI_K3_RESPONSE_CLOSE_RE.search(
              text, response_open.end())
          if response_close is not None:
              text = text[response_open.end():response_close.start()]
          else:
              text = text[response_open.end():]
      else:
          response_close = _KIMI_K3_RESPONSE_CLOSE_RE.search(text)
          if response_close is not None:
              text = text[:response_close.start()]
          text = _KIMI_K3_RESPONSE_OPEN_RE.sub("", text)
          text = _KIMI_K3_RESPONSE_CLOSE_RE.sub("", text)
      text = _KIMI_K3_MESSAGE_CLOSE_RE.sub("", text)
      return text.replace("<|end_of_msg|>", "")

  def _split_kimi_k3_reasoning(
      self,
      result: str,
      emit_reasoning_content: bool,
      preserve_xtml: bool,
  ) -> Tuple[str, Optional[str]]:
      if not emit_reasoning_content:
          return result, None

      think_open = _KIMI_K3_THINK_OPEN_RE.search(result)
      reasoning_start = think_open.end() if think_open is not None else 0
      think_close = _KIMI_K3_THINK_CLOSE_RE.search(
          result, reasoning_start)
      if think_close is None:
          # The official K3 generation prompt ends inside the think channel,
          # so an output truncated before think_close is reasoning-only.
          return "", result[reasoning_start:] or None

      reasoning_content = result[reasoning_start:think_close.start()]
      content = result[think_close.end():]
      if not preserve_xtml:
          content = self._strip_kimi_k3_response_wrapper(content)
      return content, reasoning_content or None

  def _consume_kimi_k3_content_delta(
      self,
      delta_text: str,
      state: Dict[str, Any],
  ) -> str:
      if state.get("content_done"):
          return ""
      state["content_buffer"] = (
          state.get("content_buffer", "") + delta_text)
      buffer = state["content_buffer"]

      if not state.get("content_started"):
          response_open = _KIMI_K3_RESPONSE_OPEN_RE.search(buffer)
          if response_open is not None:
              buffer = buffer[response_open.end():]
              state["content_started"] = True
          elif _KIMI_K3_RESPONSE_OPEN.startswith(buffer):
              return ""
          else:
              # Support a serving path that consumed response_open as a
              # generation prefix.  K3 normally emits the marker after think.
              state["content_started"] = True

      response_close = _KIMI_K3_RESPONSE_CLOSE_RE.search(buffer)
      if response_close is not None:
          content = buffer[:response_close.start()]
          state["content_buffer"] = ""
          state["content_done"] = True
          return content

      overlap = self._partial_tag_overlap(
          buffer, _KIMI_K3_RESPONSE_CLOSE)
      if overlap:
          content = buffer[:-overlap]
          state["content_buffer"] = buffer[-overlap:]
      else:
          content = buffer
          state["content_buffer"] = ""
      return content

  def _consume_kimi_k3_reasoning_delta(
      self,
      delta_text: str,
      state: Dict[str, Any],
  ) -> Tuple[List[DeltaMessage], str]:
      if state.get("phase") != "reasoning":
          if state.get("preserve_xtml"):
              return [], delta_text
          return [], self._consume_kimi_k3_content_delta(
              delta_text, state)

      state["buffer"] = state.get("buffer", "") + delta_text
      buffer = state["buffer"]

      if not state.get("reasoning_started"):
          think_open = _KIMI_K3_THINK_OPEN_RE.match(buffer)
          if think_open is not None:
              buffer = buffer[think_open.end():]
              state["reasoning_started"] = True
          elif _KIMI_K3_THINK_OPEN.startswith(buffer):
              return [], ""
          else:
              # In the normal path think_open is part of the prompt.
              state["reasoning_started"] = True

      think_close = _KIMI_K3_THINK_CLOSE_RE.search(buffer)
      if think_close is not None:
          reasoning_delta = buffer[:think_close.start()]
          trailing = buffer[think_close.end():]
          state["buffer"] = ""
          state["phase"] = "content"
          state["active"] = False
          messages = (
              [DeltaMessage(reasoning_content=reasoning_delta)]
              if reasoning_delta else [])
          if state.get("preserve_xtml"):
              return messages, trailing
          return messages, self._consume_kimi_k3_content_delta(
              trailing, state)

      overlap = self._partial_tag_overlap(
          buffer, _KIMI_K3_THINK_CLOSE)
      if overlap:
          reasoning_delta = buffer[:-overlap]
          state["buffer"] = buffer[-overlap:]
      else:
          reasoning_delta = buffer
          state["buffer"] = ""
      if reasoning_delta:
          return [DeltaMessage(
              reasoning_content=reasoning_delta)], ""
      return [], ""

  def _finish_reasoning_delta(self, state):
      tail = state["buffer"]
      if not tail:
          return None
      if state["format"] == "inkling":
          if state["phase"] == "content":
              return DeltaMessage(content=tail)
          if state["phase"] == "reasoning":
              return DeltaMessage(reasoning_content=tail)
          return None
      if state["format"] != "kimi_k3" and state["active"]:
          return DeltaMessage(reasoning_content=tail)
      return None

  def _consume_tagged_reasoning_delta(
      self,
      delta_text: str,
      state: Dict[str, Any],
  ) -> Tuple[List[DeltaMessage], str]:
      if state.get("format") == "inkling":
          from .inkling_messages import consume
          parts = list(consume(delta_text, state))
          return ([DeltaMessage(reasoning_content=text) for channel, text in parts if channel == "reasoning"],
                  "".join(text for channel, text in parts if channel == "content" or (state["tools"] and channel in ("tool", "tool_json"))))
      if state.get("format") == "kimi_k3":
          return self._consume_kimi_k3_reasoning_delta(
              delta_text, state)
      return self._consume_deepseek_v4_reasoning_delta(
          delta_text, state)

  async def _check_model(self, request: ChatCompletionRequest):
    if request.model != self.model_name:
      return self.create_error_response(
          message=f"The model `{request.model}` does not exist.",
          err_type="NotFoundError",
          status_code=HTTPStatus.NOT_FOUND)
    else:
      return None

  def _build_message_content(
      self, parts: List[Dict[str, Any]]
  ) -> ConversationContent:
      if any(part.get("type") in {"image", "video"} for part in parts):
          return parts
      text_parts = [
          part.get("text", "")
          for part in parts
          if part.get("type") == "text"
      ]
      return "\n".join([text for text in text_parts if text != ""])

  def _decoded_image(self, image: Image.Image) -> Image.Image:
      if self._uses_inkling_messages():
          # The native encoder composites transparent pixels on the checkpoint's checkerboard.
          return image.copy()
      return image.convert("RGB")

  def _load_image_from_bytes(self, image_bytes: bytes) -> Image.Image:
      try:
          with Image.open(io.BytesIO(image_bytes)) as image:
              return self._decoded_image(image)
      except Exception as exc:
          raise ValueError("Invalid image bytes.") from exc

  def _load_image_from_url(self, image_url: str) -> Image.Image:
      if not image_url:
          raise ValueError("Image URL cannot be empty.")

      parsed = urlparse(image_url)
      scheme = parsed.scheme.lower()
      try:
          if scheme in ("http", "https"):
              with urlopen(image_url, timeout = 20) as response:
                  return self._load_image_from_bytes(response.read())
          if scheme == "data":
              if not image_url.startswith("data:image/"):
                  raise ValueError("Only image data URLs are supported.")
              header, encoded = image_url.split(",", 1)
              if ";base64" not in header:
                  raise ValueError("Only base64-encoded image data URLs are supported.")
              try:
                  image_bytes = base64.b64decode(encoded)
              except (binascii.Error, ValueError) as exc:
                  raise ValueError("Invalid base64 image data.") from exc
              return self._load_image_from_bytes(image_bytes)
          if scheme == "file":
              file_path = unquote(parsed.path or "")
              if (os.name == "nt" and len(file_path) >= 3 and file_path[0] == "/"
                      and file_path[2] == ":"):
                  file_path = file_path[1:]
              with Image.open(file_path) as image:
                  return self._decoded_image(image)
      except ValueError:
          raise
      except Exception as exc:
          raise ValueError(f"Failed to load image from {image_url!r}: {exc}") from exc

      raise ValueError(
          f"Unsupported image URL scheme in {image_url!r}. "
          "Supported schemes are http(s), data:image/... and file://."
      )

  def _extract_openai_image_url(self, part: Dict[str, Any]) -> str:
      image_url = part.get("image_url")
      if isinstance(image_url, dict):
          image_url = image_url.get("url")
      if isinstance(image_url, str) and image_url != "":
          return image_url
      raise ValueError(
          "OpenAI image content requires `image_url` to be a non-empty string "
          "or an object with a non-empty `url` field."
      )

  def _extract_openai_video_url(self, part: Dict[str, Any]) -> str:
      video_url = part.get("video_url")
      if isinstance(video_url, dict):
          video_url = video_url.get("url")
      if isinstance(video_url, str) and video_url != "":
          return video_url
      raise ValueError(
          "OpenAI video content requires `video_url` to be a non-empty string "
          "or an object with a non-empty `url` field."
      )

  def _guess_media_suffix(
      self,
      path: str,
      media_type: Optional[str],
      default_suffix: str,
  ) -> str:
      suffix = os.path.splitext(path or "")[1]
      if suffix:
          return suffix
      media_to_suffix = {
          "image/gif": ".gif",
          "video/mp4": ".mp4",
          "video/webm": ".webm",
          "video/quicktime": ".mov",
          "video/x-matroska": ".mkv",
          "video/avi": ".avi",
      }
      return media_to_suffix.get((media_type or "").lower(), default_suffix)

  def _write_temp_media_file(self, media_bytes: bytes, suffix: str) -> str:
      with tempfile.NamedTemporaryFile(delete = False, suffix = suffix) as tmp:
          tmp.write(media_bytes)
          return tmp.name

  def _load_video_from_url(self, video_url: str) -> Tuple[Any, Optional[str]]:
      if not video_url:
          raise ValueError("Video URL cannot be empty.")

      parsed = urlparse(video_url)
      scheme = parsed.scheme.lower()
      try:
          if scheme in ("http", "https"):
              with urlopen(video_url, timeout = 20) as response:
                  media_bytes = response.read()
                  media_type = None
                  headers = getattr(response, "headers", None)
                  if headers is not None and hasattr(headers, "get_content_type"):
                      media_type = headers.get_content_type()
              suffix = self._guess_media_suffix(parsed.path, media_type, ".mp4")
              temp_path = self._write_temp_media_file(media_bytes, suffix)
              return temp_path, temp_path
          if scheme == "data":
              if not video_url.startswith("data:"):
                  raise ValueError("Only data URLs are supported.")
              header, encoded = video_url.split(",", 1)
              if ";base64" not in header:
                  raise ValueError("Only base64-encoded video data URLs are supported.")
              media_type = header[5:].split(";", 1)[0].lower()
              if not (media_type.startswith("video/") or media_type == "image/gif"):
                  raise ValueError("Only video/* or image/gif data URLs are supported for video content.")
              try:
                  media_bytes = base64.b64decode(encoded)
              except (binascii.Error, ValueError) as exc:
                  raise ValueError("Invalid base64 video data.") from exc
              suffix = self._guess_media_suffix("", media_type, ".mp4")
              temp_path = self._write_temp_media_file(media_bytes, suffix)
              return temp_path, temp_path
          if scheme == "file":
              file_path = unquote(parsed.path or "")
              if (os.name == "nt" and len(file_path) >= 3 and file_path[0] == "/"
                      and file_path[2] == ":"):
                  file_path = file_path[1:]
              return file_path, None
      except ValueError:
          raise
      except Exception as exc:
          raise ValueError(f"Failed to load video from {video_url!r}: {exc}") from exc

      raise ValueError(
          f"Unsupported video URL scheme in {video_url!r}. "
          "Supported schemes are http(s), data:video/... / data:image/gif, and file://."
      )

  def _cleanup_temp_paths(self, paths: Iterable[str]):
      for path in sorted(set(paths)):
          if not path:
              continue
          try:
              os.remove(path)
          except OSError:
              pass

  def _parse_openai_content_parts(
      self, content: Iterable[ChatCompletionContentPartParam]
  ) -> Tuple[ConversationContent, LoadedMedia]:
      content_parts: List[Dict[str, Any]] = []
      media = LoadedMedia()
      for it in content:
          if isinstance(it, str):
              content_parts.append({"type": "text", "text": it})
              continue
          if not isinstance(it, dict):
              raise NotImplementedError("Complex input not supported yet")

          part_type = it.get("type")
          if part_type == "text":
              content_parts.append({"type": "text", "text": it.get("text", "")})
              continue

          if part_type == "image_url" or (
              part_type is None and "image_url" in it
          ):
              image_url = self._extract_openai_image_url(it)
              media.images.append(self._load_image_from_url(image_url))
              content_parts.append({"type": "image"})
              continue

          if part_type == "video_url" or (
              part_type is None and "video_url" in it
          ):
              if getattr(self.model, "no_video", False):
                  self.model.validate_multimodal_request(has_video=True)
              video_url = self._extract_openai_video_url(it)
              video, temp_path = self._load_video_from_url(video_url)
              media.videos.append(video)
              if temp_path is not None:
                  media.temp_paths.append(temp_path)
              content_parts.append({"type": "video"})
              continue

          raise NotImplementedError(
              f"OpenAI content part type `{part_type}` is not supported yet."
          )

      return self._build_message_content(content_parts), media

  def _convert_anthropic_image_source_to_url(self, source: Dict[str, Any]) -> str:
      if not isinstance(source, dict):
          raise ValueError("Anthropic image source must be an object.")
      source_type = source.get("type")
      if source_type == "url":
          image_url = source.get("url", "")
          if not image_url:
              raise ValueError("Anthropic image source.url cannot be empty.")
          return image_url
      media_type = source.get("media_type", "image/jpeg")
      data = source.get("data", "")
      if not data:
          raise ValueError("Anthropic base64 image source.data cannot be empty.")
      return f"data:{media_type};base64,{data}"

  def _parse_anthropic_tool_result_content(
      self, content: Any
  ) -> Tuple[str, LoadedMedia]:
      media = LoadedMedia()
      if content is None:
          return "", media
      if isinstance(content, str):
          return content, media
      if isinstance(content, list):
          text_blocks: List[str] = []
          for block in content:
              if not isinstance(block, dict):
                  text_blocks.append(str(block))
                  continue
              block_type = block.get("type")
              if block_type == "text":
                  text_blocks.append(block.get("text", ""))
              elif block_type == "image":
                  image_url = self._convert_anthropic_image_source_to_url(
                      block.get("source") or {}
                  )
                  media.images.append(self._load_image_from_url(image_url))
              else:
                  text_blocks.append(json.dumps(block, ensure_ascii = False))
          return "\n".join([text for text in text_blocks if text != ""]), media
      if isinstance(content, dict):
          return json.dumps(content, ensure_ascii = False), media
      return str(content), media

  def _compute_multimodal_input_token_len(
      self,
      messages: List[Dict[str, Any]],
      enable_thinking: bool,
      images: Optional[List[Image.Image]],
      videos: Optional[List[Any]],
      tools: Optional[List[Dict[str, Any]]] = None,
      thinking_effort: Optional[str] = None,
      tool_choice: Any = None,
      chat_template_kwargs: Optional[Dict[str, Any]] = None,
  ) -> int:
      token_len_messages = messages
      if tools and self._is_deepseek_v4_model():
          token_len_messages = self.model._inject_deepseek_v4_tools(messages, tools)
      def call_model_token_len(extra_kwargs: Optional[Dict[str, Any]] = None):
          kwargs = {
              "enable_thinking": enable_thinking,
              "tools": tools,
              "thinking_effort": thinking_effort,
              "tool_choice": tool_choice,
              "chat_template_kwargs": chat_template_kwargs,
          }
          if extra_kwargs:
              kwargs.update(extra_kwargs)
          try:
              signature = inspect.signature(self.model.get_input_token_len)
              accepts_kwargs = any(
                  parameter.kind == inspect.Parameter.VAR_KEYWORD
                  for parameter in signature.parameters.values())
              if not accepts_kwargs:
                  kwargs = {
                      key: value for key, value in kwargs.items()
                      if key in signature.parameters
                  }
          except (TypeError, ValueError):
              pass
          return self.model.get_input_token_len(
              token_len_messages, **kwargs)

      if not images and not videos:
          return call_model_token_len()

      try:
          signature = inspect.signature(self.model.get_input_token_len)
          if "images" in signature.parameters or "videos" in signature.parameters:
              kwargs = {"enable_thinking": enable_thinking}
              if "images" in signature.parameters:
                  kwargs["images"] = images
              if "videos" in signature.parameters:
                  kwargs["videos"] = videos
              if "tools" in signature.parameters:
                  kwargs["tools"] = tools
              if "thinking_effort" in signature.parameters:
                  kwargs["thinking_effort"] = thinking_effort
              if "tool_choice" in signature.parameters:
                  kwargs["tool_choice"] = tool_choice
              if "chat_template_kwargs" in signature.parameters:
                  kwargs["chat_template_kwargs"] = chat_template_kwargs
              return self.model.get_input_token_len(token_len_messages, **kwargs)
      except (TypeError, ValueError):
          pass

      architecture = ""
      try:
          architecture = self.model.config["architectures"][0]
      except Exception:
          architecture = ""

      if architecture == "Gemma4ForConditionalGeneration":
          tokenizer = getattr(self.model, "hf_tokenizer", None)
          if tokenizer is None:
              raise ValueError(
                  "Gemma4 multimodal token counting needs a Hugging Face tokenizer.")
          gemma_conversation = normalize_gemma4_conversation(
              copy.deepcopy(token_len_messages), len(images))
          native_inputs = prepare_gemma4_multimodal_inputs(
              tokenizer = tokenizer,
              model_dir = (getattr(self.model, "model_path", "") or tokenizer.name_or_path),
              model_config = getattr(self.model, "config", {}),
              conversation = gemma_conversation,
              images = images,
              add_generation_prompt = True,
              enable_thinking = enable_thinking,
          )
          return len(native_inputs["input_ids"])
      if architecture in ("Qwen3_5ForConditionalGeneration", "Qwen3_5MoeForConditionalGeneration"):
          tokenizer = getattr(self.model, "hf_tokenizer", None)
          qwen_conversation = normalize_qwen35_conversation(
              copy.deepcopy(token_len_messages), len(images or []), len(videos or []))
          model_dir = getattr(self.model, "model_path", "") or (tokenizer.name_or_path if tokenizer is not None else "")
          native_inputs = prepare_qwen35_multimodal_inputs(
              tokenizer = tokenizer,
              model_dir = model_dir,
              model_config = getattr(self.model, "config", {}),
              conversation = qwen_conversation,
              images = images,
              videos = videos,
              add_generation_prompt = True,
              enable_thinking = enable_thinking,
              encode_vision = False,
              encode_fn = self.model.encode,
              tools = tools,
              tool_choice = tool_choice,
              chat_template_kwargs = chat_template_kwargs,
          )
          return len(native_inputs["input_ids"])
      if architecture == "Step3p7ForConditionalGeneration":
          tokenizer = getattr(self.model, "hf_tokenizer", None)
          step_conversation = normalize_step3p7_conversation(
              copy.deepcopy(token_len_messages), len(images or []), len(videos or []))
          model_dir = getattr(self.model, "model_path", "") or (tokenizer.name_or_path if tokenizer is not None else "")
          native_inputs = prepare_step3p7_multimodal_inputs(
              tokenizer = tokenizer,
              model_dir = model_dir,
              model_config = getattr(self.model, "config", {}),
              conversation = step_conversation,
              images = images,
              videos = videos,
              add_generation_prompt = True,
              enable_thinking = enable_thinking,
              encode_fn = self.model.encode,
          )
          return len(native_inputs["input_ids"])

      return call_model_token_len()

  def _parse_chat_message_content(
      self,
      role: ChatCompletionRole,
      content: Optional[Union[str,
                              Iterable[ChatCompletionContentPartParam]]],
      tool_calls=None,
      tool_call_id=None,
      name=None,
      reasoning_content=None,
  ) -> Tuple[List[ConversationMessage], LoadedMedia]:
      empty_media = LoadedMedia()
      if content is None and tool_calls is None and tool_call_id is None:
          return [], empty_media
      if content is None or isinstance(content, str):
          return [ConversationMessage(role=role, content=content or "",
                                      tool_calls=tool_calls,
                                      tool_call_id=tool_call_id,
                                      name=name,
                                      reasoning_content=reasoning_content)], empty_media
      if isinstance(content, list):
          parsed_content, media = self._parse_openai_content_parts(content)
          return [ConversationMessage(role=role, content=parsed_content,
                                      tool_calls=tool_calls,
                                      tool_call_id=tool_call_id,
                                      name=name,
                                      reasoning_content=reasoning_content)], media
      raise NotImplementedError("Complex input not supported yet")

  def _stringify_anthropic_block_content(self, content: Any) -> str:
      if content is None:
          return ""
      if isinstance(content, str):
          return content
      if isinstance(content, list):
          parts = []
          for block in content:
              if isinstance(block, dict) and block.get("type") == "text":
                  parts.append(block.get("text", ""))
              else:
                  parts.append(json.dumps(block, ensure_ascii = False))
          return "\n".join([part for part in parts if part != ""])
      if isinstance(content, dict):
          return json.dumps(content, ensure_ascii = False)
      return str(content)

  def _serialize_tool_arguments(self, arguments: Any) -> str:
      if isinstance(arguments, str):
          return arguments
      return json.dumps(arguments, ensure_ascii = False)

  def _deserialize_tool_arguments(self, arguments: Any) -> Dict[str, Any]:
      if isinstance(arguments, dict):
          return arguments
      if isinstance(arguments, str):
          try:
              parsed = json.loads(arguments)
              if isinstance(parsed, dict):
                  return parsed
              return {"value": parsed}
          except (json.JSONDecodeError, TypeError):
              return {"raw": arguments}
      return {"value": arguments}

  def _convert_anthropic_tools(
      self, tools: Optional[List[AnthropicToolParam]]
  ) -> Tuple[Optional[List[ChatCompletionToolsParam]], Optional[List[Dict[str, Any]]]]:
      if not tools:
          return None, None

      parser_tools: List[ChatCompletionToolsParam] = []
      model_tools: List[Dict[str, Any]] = []
      for tool in tools:
          parser_tools.append(ChatCompletionToolsParam(
              function = FunctionDefinition(
                  name = tool.name,
                  description = tool.description,
                  parameters = tool.input_schema,
              )))
          model_tools.append({
              "type": "function",
              "function": {
                  "name": tool.name,
                  "description": tool.description,
                  "parameters": tool.input_schema,
              }
          })
      return parser_tools, model_tools

  def _build_anthropic_parser_request(
      self,
      request: AnthropicMessageRequest,
      messages: List[Dict[str, Any]],
      parser_tools: Optional[List[ChatCompletionToolsParam]],
  ) -> Optional[ChatCompletionRequest]:
      if not parser_tools:
          return None

      parser_messages = []
      for message in messages:
          parser_messages.append({
              "role": str(message.get("role", "user")),
              "content": self._stringify_anthropic_block_content(
                  message.get("content", "")),
          })

      return ChatCompletionRequest(
          model = request.model,
          messages = parser_messages,
          max_tokens = request.max_tokens,
          temperature = request.temperature,
          top_p = request.top_p,
          top_k = request.top_k,
          stop = request.stop_sequences,
          stream = request.stream,
          tools = parser_tools,
          tool_choice = "auto",
      )

  def _create_tool_parser(self):
      tokenizer = getattr(self.model, "hf_tokenizer", None)
      model_type = self.model.get_type()
      chat_template = getattr(tokenizer, "chat_template", None)
      force_type = getattr(self.model, "tool_call_parser", "auto")
      deepseek_v4_family = {
          "deepseek_v4", "deepseek_v41", "deepseek_v41_text"}
      allow_without_chat_template = (
          model_type in deepseek_v4_family or
          model_type == "kimi_k3" or
          force_type in (*deepseek_v4_family, "kimi_k3")
      )
      if tokenizer is None and allow_without_chat_template:
          tokenizer = _EmptyToolTokenizer()
      if tokenizer is None or (chat_template is None and not allow_without_chat_template):
          raise ValueError(
              "Tool calling requires a Hugging Face tokenizer with chat_template. "
              "Please use an HF model directory or provide the original tokenizer files."
          )
      return self._resolve_tool_parser_class()(tokenizer)

  def _resolve_tool_parser_class(self):
      tokenizer = getattr(self.model, "hf_tokenizer", None)
      from .tool_parsers import ToolParserManager
      return ToolParserManager.get_tool_parser_auto(
          self.model.get_type(), getattr(tokenizer, "chat_template", None),
          force_chat_template = self.model.force_chat_template,
          force_type = getattr(self.model, "tool_call_parser", "auto"))

  def _apply_qwen_xml_tool_choice(
      self, messages, tools, tool_choice, parallel_tool_calls=None,
  ):
      if self.model.get_type() not in ("qwen4_exp", "naive_n05_flash") or not tools:
          return messages, tools
      if tool_choice != "required" and not isinstance(tool_choice, dict):
          return messages, tools

      from .tool_parsers.qwen3coder_tool_parser import Qwen3CoderToolParser
      if not issubclass(
              self._resolve_tool_parser_class(), Qwen3CoderToolParser):
          return messages, tools

      from .qwen_tool_guidance import apply_qwen_tool_choice_guidance
      return apply_qwen_tool_choice_guidance(
          messages, tools, tool_choice, parallel_tool_calls)

  def _create_function_call_parser(self, request: ChatCompletionRequest):
      from .toolcall_parser import FunctionCallParser
      return FunctionCallParser.from_request(
          request,
          parser = self._create_tool_parser(),
      )

  def _build_tool_call_constraint_descriptor(self,
                                             request: ChatCompletionRequest):
      if not request.tools:
          return None
      from .toolcall_parser import FunctionCallParser
      force_type = getattr(self.model, "tool_call_parser", "auto")
      model_type = self.model.get_type()
      tool_parser_name = force_type if force_type != "auto" else model_type
      if (force_type == "auto"
              and model_type in {"glm5_next", "glm5_next_text"}):
          tool_parser_name = "glm47"
      return FunctionCallParser.build_constraint_descriptor_from_request(
          request,
          tool_parser_name = tool_parser_name,
      )

  def _build_tool_call_generation_constraint(
      self,
      request: ChatCompletionRequest,
  ) -> Optional[Dict[str, Any]]:
      descriptor = self._build_tool_call_constraint_descriptor(request)
      if descriptor is None:
          return None
      from .toolcall_constraints import compile_tool_call_constraint
      spec = compile_tool_call_constraint(descriptor)
      if spec is None:
          return None
      payload = spec.to_dict()
      if (self._is_kimi_k3_model()
              and request.temperature is None
              and request.top_p is None
              and request.top_k is None):
          # K3's greedy path is reliable for tool and parameter structure, but
          # long content-like string values can degenerate and never close
          # their XTML tags. Keep structure deterministic and apply a mild
          # repetition penalty only after an argument grows beyond the backend
          # threshold.
          payload["content_sampling"] = {
              "type": "tool_content_sampling",
              "format": "kimi_k3_xtml",
              "top_k": 1,
              "top_p": 1.0,
              "temperature": 1.0,
          }
      return payload

  def _model_supports_tool_call_constraint(self) -> bool:
      # Clover generates blocks and has no constrained decoder. Its tools are
      # prompted and validated by FunctionCallParser, without a native mask.
      if (getattr(self.model, "config", None) or {}).get("model_type") == "clover_moe":
          return False
      launch_fn = getattr(self.model, "launch_stream_response", None)
      if launch_fn is None:
          return False
      try:
          parameters = inspect.signature(launch_fn).parameters
      except (TypeError, ValueError):
          return False
      if "tool_call_constraint" in parameters:
          return True
      return any(
          parameter.kind == inspect.Parameter.VAR_KEYWORD
          for parameter in parameters.values()
      )

  def _attach_tool_call_constraint_if_supported(
      self,
      launch_kwargs: Dict[str, Any],
      request: ChatCompletionRequest,
  ) -> Optional[Dict[str, Any]]:
      constraint = self._build_tool_call_generation_constraint(request)
      if constraint is None:
          return None
      if self._model_supports_tool_call_constraint():
          launch_kwargs["tool_call_constraint"] = constraint
      else:
          logging.debug(
              "Tool call generation constraint prepared but backend does not "
              "support tool_call_constraint; continuing without backend "
              "constraint.")
      return constraint

  def _format_tool_call_diagnostics(self, diagnostics: Iterable[Any]) -> str:
      parts = []
      for diagnostic in diagnostics:
          code = getattr(diagnostic, "code", "invalid_tool_call")
          tool_name = getattr(diagnostic, "tool_name", None)
          index = getattr(diagnostic, "index", None)
          if tool_name is not None:
              message = f"{code} at index {index}: {tool_name!r}"
          else:
              message = f"{code} at index {index}"
          detail = getattr(diagnostic, "message", None)
          if detail:
              message += f" ({detail})"
          closest_tool_name = getattr(diagnostic, "closest_tool_name", None)
          similarity_ratio = getattr(diagnostic, "similarity_ratio", None)
          if closest_tool_name is not None and similarity_ratio is not None:
              message += (
                  f" closest={closest_tool_name!r} "
                  f"ratio={similarity_ratio:.3f}"
              )
          parts.append(message)
      return "; ".join(parts) or "invalid_tool_call"

  def _parse_non_stream_tool_calls(
      self,
      result: str,
      request: ChatCompletionRequest,
      *,
      finish_reason: Optional[str] = None,
  ) -> Union[ErrorResponse, ExtractedToolCallInformation]:
      if not request.tools:
          return ExtractedToolCallInformation(
              tools_called = False,
              tool_calls = [],
              content = result,
          )

      parser = self._create_function_call_parser(request)
      parsed = parser.parse_non_stream(result, finish_reason=finish_reason)
      if parsed.has_invalid_tool_block:
          diagnostics = self._format_tool_call_diagnostics(parsed.diagnostics)
          logging.warning("Invalid non-stream tool call rejected: %s",
                          diagnostics)
          return self.create_error_response(
              f"Invalid tool call: {diagnostics}",
              err_type = "invalid_tool_call",
          )

      return ExtractedToolCallInformation(
          tools_called = parsed.tools_called,
          tool_calls = parsed.valid_tool_calls,
          content = parsed.content,
      )

  def _order_tool_results(
      self, conversation: List[ConversationMessage],
  ) -> List[ConversationMessage]:
      # Parallel tools may finish out of order. Templates which omit call IDs
      # associate a complete result group with the preceding call order.
      messages: List[ConversationMessage] = []
      cursor = 0
      while cursor < len(conversation):
          message = conversation[cursor]
          messages.append(message)
          cursor += 1
          if message.role != "assistant" or not message.tool_calls:
              continue
          end = cursor
          while end < len(conversation) and conversation[end].role == "tool":
              end += 1
          results = conversation[cursor:end]
          call_ids = [call.get("id") for call in message.tool_calls]
          result_ids = [result.tool_call_id for result in results]
          if (all(call_ids) and len(set(call_ids)) == len(call_ids)
                  and len(result_ids) == len(call_ids)
                  and set(result_ids) == set(call_ids)):
              order = {call_id: index for index, call_id in enumerate(call_ids)}
              results = sorted(results, key=lambda result: order[result.tool_call_id])
          messages.extend(results)
          cursor = end
      return messages

  def _normalize_system_messages(
      self, conversation: List[ConversationMessage],
  ) -> List[ConversationMessage]:
      # Local model templates commonly require a single leading system message.
      # Consolidate only explicit system instructions, in their original order;
      # user messages and tool results keep their roles and relative positions.
      system_parts: List[Dict[str, Any]] = []
      messages: List[ConversationMessage] = []
      for message in conversation:
          if message.role != "system":
              messages.append(message)
          elif isinstance(message.content, str):
              system_parts.append({"type": "text", "text": message.content})
          elif message.content:
              system_parts.extend(message.content)
      if system_parts:
          messages.insert(0, ConversationMessage(
              role = "system", content = self._build_message_content(system_parts)))
      return messages

  def _parse_anthropic_message_content(
      self,
      role: str,
      content: Optional[Union[str, Iterable[Dict[str, Any]]]],
  ) -> Tuple[List[ConversationMessage], LoadedMedia]:
      if content is None or isinstance(content, str):
          return self._parse_chat_message_content(role, content)

      if not isinstance(content, list):
          raise NotImplementedError("Complex input not supported yet")

      if role == "assistant":
          text_blocks: List[str] = []
          reasoning_blocks: List[str] = []
          tool_calls: List[Dict[str, Any]] = []
          for block in content:
              if not isinstance(block, dict):
                  raise NotImplementedError("Complex input not supported yet")
              block_type = block.get("type")
              if block_type == "text":
                  text_blocks.append(block.get("text", ""))
              elif block_type == "thinking":
                  reasoning_blocks.append(block.get("thinking", ""))
              elif block_type == "tool_use":
                  tool_calls.append({
                      "id": block.get("id") or f"toolu_{shortuuid.random()}",
                      "type": "function",
                      "function": {
                          "name": block.get("name", ""),
                          "arguments": self._serialize_tool_arguments(
                              block.get("input", {})),
                      },
                  })
              else:
                  raise NotImplementedError("Complex input not supported yet")
          text_content = "\n".join([text for text in text_blocks if text != ""])
          return [ConversationMessage(
              role = role,
              content = text_content,
              tool_calls = tool_calls or None,
              reasoning_content = "\n".join(reasoning_blocks) if reasoning_blocks else None,
          )], LoadedMedia()

      if role == "user":
          messages: List[ConversationMessage] = []
          all_media = LoadedMedia()
          pending_parts: List[Dict[str, Any]] = []
          pending_media = LoadedMedia()

          def flush_pending_user_parts():
              nonlocal pending_parts
              nonlocal pending_media
              if pending_parts:
                  messages.append(ConversationMessage(
                      role = "user",
                      content = self._build_message_content(pending_parts),
                  ))
                  all_media.extend(pending_media)
                  pending_parts = []
                  pending_media = LoadedMedia()

          for block in content:
              if not isinstance(block, dict):
                  raise NotImplementedError("Complex input not supported yet")
              block_type = block.get("type")
              if block_type == "text":
                  pending_parts.append({
                      "type": "text",
                      "text": block.get("text", ""),
                  })
              elif block_type == "image":
                  image_url = self._convert_anthropic_image_source_to_url(
                      block.get("source") or {}
                  )
                  pending_parts.append({"type": "image"})
                  pending_media.images.append(self._load_image_from_url(image_url))
              elif block_type == "tool_result":
                  flush_pending_user_parts()
                  tool_text, tool_media = self._parse_anthropic_tool_result_content(
                      block.get("content")
                  )
                  messages.append(ConversationMessage(
                      role = "tool",
                      content = tool_text,
                      tool_call_id = block.get("tool_use_id"),
                  ))
                  if tool_media.images:
                      messages.append(ConversationMessage(
                          role = "user",
                          content = [{"type": "image"} for _ in tool_media.images],
                      ))
                      all_media.extend(tool_media)
              else:
                  raise NotImplementedError("Complex input not supported yet")
          flush_pending_user_parts()
          return messages, all_media

      return self._parse_chat_message_content(role, content)

  def _build_anthropic_response_blocks(
      self,
      text_content: Optional[str],
      tool_calls: List[ToolCall],
  ) -> List[Union[AnthropicTextContentBlock, AnthropicToolUseContentBlock]]:
      blocks: List[Union[AnthropicTextContentBlock, AnthropicToolUseContentBlock]] = []
      if text_content:
          blocks.append(AnthropicTextContentBlock(text = text_content))
      for tool_call in tool_calls:
          blocks.append(AnthropicToolUseContentBlock(
              id = tool_call.id,
              name = tool_call.function.name,
              input = self._deserialize_tool_arguments(
                  tool_call.function.arguments),
          ))
      return blocks

  def _normalize_internal_tool_calls(self, tool_calls: Any) -> List[Any]:
      parsed_tool_calls = []
      for tc in tool_calls:
          tc_copy = dict(tc) if isinstance(tc, dict) else tc
          if isinstance(tc_copy, dict) and "function" in tc_copy:
              func = tc_copy["function"]
              if isinstance(func, dict) and isinstance(func.get("arguments"), str):
                  func = dict(func)
                  try:
                      func["arguments"] = json.loads(func["arguments"])
                  except (json.JSONDecodeError, TypeError):
                      pass
                  tc_copy = dict(tc_copy)
                  tc_copy["function"] = func
          parsed_tool_calls.append(tc_copy)
      return parsed_tool_calls

  def _get_anthropic_stop_reason(self, completion_tokens: int,
                                 max_tokens: Optional[int]) -> str:
      if max_tokens is not None and max_tokens > 0 and completion_tokens >= max_tokens:
          return "max_tokens"
      return "end_turn"

  def _stringify_responses_tool_output(self, output: Any) -> str:
      if output is None:
          return ""
      if isinstance(output, str):
          return output
      if isinstance(output, list):
          parts = []
          for item in output:
              if isinstance(item, dict) and item.get("type") in (
                      "input_text", "output_text", "text"):
                  parts.append(item.get("text", ""))
              else:
                  parts.append(json.dumps(item, ensure_ascii = False))
          return "\n".join([part for part in parts if part != ""])
      if isinstance(output, dict):
          return json.dumps(output, ensure_ascii = False)
      return str(output)

  def _convert_responses_content_to_chat_content(self, content: Any) -> ConversationContent:
      if content is None:
          return ""
      if isinstance(content, str):
          return content
      if isinstance(content, dict):
          if content.get("type") in ("input_text", "output_text", "text"):
              return content.get("text", "")
          return self._stringify_responses_tool_output(content)
      if not isinstance(content, list):
          return str(content)

      parts: List[Dict[str, Any]] = []
      has_media = False
      for part in content:
          if isinstance(part, str):
              parts.append({"type": "text", "text": part})
              continue
          if not isinstance(part, dict):
              parts.append({"type": "text", "text": str(part)})
              continue

          part_type = part.get("type")
          if part_type in ("input_text", "output_text", "text"):
              parts.append({"type": "text", "text": part.get("text", "")})
          elif part_type in ("input_image", "image_url"):
              image_url = part.get("image_url") or part.get("url")
              if isinstance(image_url, dict):
                  image_url = image_url.get("url")
              if image_url:
                  parts.append({
                      "type": "image_url",
                      "image_url": {"url": image_url},
                  })
                  has_media = True
          elif part_type in ("input_file", "file"):
              parts.append({
                  "type": "text",
                  "text": json.dumps(part, ensure_ascii = False),
              })
          else:
              parts.append({
                  "type": "text",
                  "text": json.dumps(part, ensure_ascii = False),
              })

      if has_media:
          return parts
      return "\n".join([
          part.get("text", "")
          for part in parts
          if part.get("type") == "text" and part.get("text", "") != ""
      ])

  def _append_responses_instruction_messages(
      self,
      messages: List[Dict[str, Any]],
      instructions: Any,
  ):
      if instructions is None:
          return
      if isinstance(instructions, list):
          for item in instructions:
              if isinstance(item, dict):
                  role = item.get("role", "system")
                  if role == "developer":
                      role = "system"
                  messages.append({
                      "role": role,
                      "content": self._convert_responses_content_to_chat_content(
                          item.get("content", "")),
                  })
              else:
                  messages.append({"role": "system", "content": str(item)})
          return
      if isinstance(instructions, dict):
          role = instructions.get("role", "system")
          if role == "developer":
              role = "system"
          messages.append({
              "role": role,
              "content": self._convert_responses_content_to_chat_content(
                  instructions.get("content", instructions)),
          })
          return
      messages.append({"role": "system", "content": str(instructions)})

  def _responses_system_content_to_text(self, content: Any) -> str:
      converted = self._convert_responses_content_to_chat_content(content)
      if converted is None:
          return ""
      if isinstance(converted, list):
          parts = []
          for part in converted:
              if isinstance(part, dict) and part.get("type") == "text":
                  parts.append(part.get("text", ""))
              elif part is not None:
                  parts.append(json.dumps(part, ensure_ascii = False)
                               if isinstance(part, dict) else str(part))
          return "\n".join([part for part in parts if part != ""])
      return str(converted)

  def _normalize_responses_chat_messages(
      self, messages: List[Dict[str, Any]]
  ) -> List[Dict[str, Any]]:
      system_parts: List[str] = []
      normalized: List[Dict[str, Any]] = []
      preserve_system_order = self._is_deepseek_v41_model()
      for message in messages:
          if not isinstance(message, dict):
              normalized.append({"role": "user", "content": str(message)})
              continue

          role = message.get("role", "user")
          if role == "developer":
              role = "system"
          if role == "system":
              text = self._responses_system_content_to_text(
                  message.get("content", ""))
              if text:
                  # V4.1 supports mid-conversation system messages. Hoisting
                  # Codex's new-turn instructions changes the cached prefix.
                  if preserve_system_order and normalized:
                      normalized.append({"role": "system", "content": text})
                  else:
                      system_parts.append(text)
              continue

          message = dict(message)
          message["role"] = role
          normalized.append(message)

      if system_parts:
          normalized.insert(0, {
              "role": "system",
              "content": "\n\n".join(system_parts),
          })
      return normalized

  def _responses_input_to_chat_messages(
      self, request: ResponsesRequest
  ) -> List[Dict[str, Any]]:
      messages: List[Dict[str, Any]] = []
      self._append_responses_instruction_messages(messages, request.instructions)

      response_input = request.input
      if response_input is None:
          return self._normalize_responses_chat_messages(messages)
      if isinstance(response_input, str):
          messages.append({"role": "user", "content": response_input})
          return self._normalize_responses_chat_messages(messages)
      if not isinstance(response_input, list):
          messages.append({"role": "user", "content": str(response_input)})
          return self._normalize_responses_chat_messages(messages)

      for item in response_input:
          if isinstance(item, str):
              messages.append({"role": "user", "content": item})
              continue
          if not isinstance(item, dict):
              messages.append({"role": "user", "content": str(item)})
              continue

          item_type = item.get("type")
          if item_type == "function_call":
              call_id = item.get("call_id") or item.get("id") or f"call_{shortuuid.random()}"
              # Responses represents one assistant turn as separate text and
              # function-call items. Keep them together for chat templates;
              # splitting them inserts an end-of-turn marker after a progress
              # note and teaches subsequent generations to stop there too.
              if not messages or messages[-1].get("role") != "assistant":
                  messages.append({"role": "assistant", "content": None})
              messages[-1].setdefault("tool_calls", []).append({
                  "id": call_id,
                  "type": "function",
                  "function": {
                      "name": item.get("name", ""),
                      "arguments": item.get("arguments", "{}"),
                  },
              })
              continue

          if item_type in (
                  "function_call_output", "custom_tool_call_output",
                  "local_shell_call_output", "shell_call_output",
                  "apply_patch_call_output"):
              messages.append({
                  "role": "tool",
                  "tool_call_id": item.get("call_id") or item.get("id"),
                  "content": self._convert_responses_content_to_chat_content(
                      item.get("output", "")),
              })
              continue

          if item_type in ("reasoning", "item_reference"):
              continue

          if item_type in ("input_text", "input_image", "input_file", "text"):
              messages.append({
                  "role": "user",
                  "content": self._convert_responses_content_to_chat_content([item]),
              })
              continue

          if "role" in item or item_type in ("message", "input_message", "output_message"):
              role = item.get("role", "user")
              if role == "developer":
                  role = "system"
              content = self._convert_responses_content_to_chat_content(
                  item.get("content", ""))
              if (role == "assistant" and messages
                      and messages[-1].get("role") == "assistant"
                      and messages[-1].get("content") is None
                      and messages[-1].get("tool_calls")):
                  messages[-1]["content"] = content
                  continue
              messages.append({
                  "role": role,
                  "content": content,
              })
              continue

          messages.append({
              "role": "user",
              "content": json.dumps(item, ensure_ascii = False),
          })
      return self._normalize_responses_chat_messages(messages)

  def _convert_responses_tools(
      self, tools: Optional[List[Dict[str, Any]]]
  ) -> Optional[List[ChatCompletionToolsParam]]:
      if not tools:
          return None
      converted: List[ChatCompletionToolsParam] = []
      for tool in tools:
          if not isinstance(tool, dict):
              continue
          if tool.get("type") != "function":
              continue

          function = tool.get("function")
          if not isinstance(function, dict):
              function = {
                  "name": tool.get("name"),
                  "description": tool.get("description"),
                  "parameters": tool.get("parameters"),
              }
          if not function.get("name"):
              continue
          converted.append(ChatCompletionToolsParam(
              function = FunctionDefinition(
                  name = function.get("name"),
                  description = function.get("description"),
                  parameters = function.get("parameters"),
              )))
      return converted or None

  def _convert_responses_tool_choice(self, tool_choice: Any) -> Any:
      if tool_choice is None:
          return "auto"
      if isinstance(tool_choice, str):
          if tool_choice in ("auto", "none", "required"):
              return tool_choice
          return "auto"
      if isinstance(tool_choice, dict):
          function = tool_choice.get("function")
          if isinstance(function, dict) and function.get("name"):
              return ChatCompletionNamedToolChoiceParam(
                  function = ChatCompletionNamedFunction(name = function.get("name")))
          if tool_choice.get("type") == "function" and tool_choice.get("name"):
              return ChatCompletionNamedToolChoiceParam(
                  function = ChatCompletionNamedFunction(name = tool_choice.get("name")))
      return "auto"

  def _build_chat_request_from_responses(
      self, request: ResponsesRequest
  ) -> ChatCompletionRequest:
      messages = self._responses_input_to_chat_messages(request)
      max_tokens = request.max_output_tokens
      if max_tokens is None:
          max_tokens = request.max_tokens
      reasoning_effort = None
      if isinstance(request.reasoning, dict):
          reasoning_effort = request.reasoning.get("effort")
      return ChatCompletionRequest(
          model = request.model,
          messages = messages,
          temperature = request.temperature,
          top_p = request.top_p,
          top_k = request.top_k,
          max_tokens = max_tokens,
          stop = request.stop,
          stream = request.stream,
          tools = self._convert_responses_tools(request.tools),
          tool_choice = self._convert_responses_tool_choice(request.tool_choice),
          reasoning_effort = reasoning_effort,
          response_format = responses_response_format(request.text),
      )

  def _response_token_counts(
      self,
      handle: Optional[int],
      response_statistics: Optional[Dict[str, int]],
      fallback_input_tokens: int,
      fallback_output_tokens: int,
  ) -> Tuple[int, int, int, int]:
      statistics = dict(response_statistics or {})
      # FetchResponseTokens removes a finished context, and handle ids are
      # reused immediately.  The streaming adapter captures the terminal
      # counters before that removal, so a complete captured snapshot is more
      # authoritative than a later lookup by handle.  Looking the handle up
      # again can otherwise read counters from an unrelated, newly launched
      # request (the classic handle ABA problem).
      has_captured_statistics = all(
          key in statistics for key in (
              "cached_input_tokens", "missed_input_tokens", "output_tokens"))
      get_statistics = getattr(self.model, "get_response_statistics", None)
      if (not has_captured_statistics and handle is not None
              and callable(get_statistics)):
          latest = get_statistics(handle)
          if latest is not None:
              statistics.update(latest)
              if response_statistics is not None:
                  response_statistics.update(latest)

      if ("cached_input_tokens" in statistics or
              "missed_input_tokens" in statistics):
          cached_tokens = max(0, int(statistics.get(
              "cached_input_tokens", 0) or 0))
          missed_tokens = max(0, int(statistics.get(
              "missed_input_tokens", 0) or 0))
          input_tokens = cached_tokens + missed_tokens
      else:
          input_tokens = max(0, int(fallback_input_tokens or 0))
          cached_tokens = 0
          missed_tokens = input_tokens

      output_tokens = max(0, int(statistics.get(
          "output_tokens", fallback_output_tokens) or 0))
      return input_tokens, cached_tokens, missed_tokens, output_tokens

  def _stream_response_handle_with_statistics(
      self,
      handle: int,
      response_statistics: Dict[str, int],
      request_id: Optional[str] = None,
  ) -> AsyncIterator:
      stream_fn = self.model.stream_response_handle_async
      try:
          parameters = inspect.signature(stream_fn).parameters
      except (TypeError, ValueError):
          return stream_fn(handle)

      terminal_callback = {}
      if request_id is not None and (
              "on_native_context_released" in parameters or
              any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values())):
          terminal_callback["on_native_context_released"] = (
              lambda: self._release_conversation_handle(request_id, handle))
      statistics_parameter = parameters.get("response_statistics")
      if statistics_parameter is not None:
          if statistics_parameter.kind == inspect.Parameter.POSITIONAL_ONLY:
              return stream_fn(handle, response_statistics, **terminal_callback)
          return stream_fn(
              handle, response_statistics = response_statistics, **terminal_callback)
      if any(parameter.kind == inspect.Parameter.VAR_KEYWORD
             for parameter in parameters.values()):
          return stream_fn(
              handle, response_statistics = response_statistics, **terminal_callback)
      if any(parameter.kind == inspect.Parameter.VAR_POSITIONAL
             for parameter in parameters.values()):
          return stream_fn(handle, response_statistics, **terminal_callback)
      return stream_fn(handle, **terminal_callback)

  def _chat_usage(
      self,
      handle: Optional[int],
      response_statistics: Optional[Dict[str, int]],
      fallback_input_tokens: int,
      fallback_output_tokens: int,
  ) -> UsageInfo:
      input_tokens, cached_tokens, missed_tokens, output_tokens = (
          self._response_token_counts(
              handle, response_statistics,
              fallback_input_tokens, fallback_output_tokens))
      return UsageInfo(
          prompt_tokens = input_tokens,
          completion_tokens = output_tokens,
          total_tokens = input_tokens + output_tokens,
          prompt_tokens_details = PromptTokensDetails(
              cached_tokens = cached_tokens,
              missed_tokens = missed_tokens,
          ),
      )

  def _anthropic_usage(
      self,
      handle: Optional[int],
      response_statistics: Optional[Dict[str, int]],
      fallback_input_tokens: int,
      fallback_output_tokens: int,
  ) -> AnthropicUsage:
      _, cached_tokens, missed_tokens, output_tokens = (
          self._response_token_counts(
              handle, response_statistics,
              fallback_input_tokens, fallback_output_tokens))
      return AnthropicUsage(
          input_tokens = missed_tokens,
          cache_creation_input_tokens = 0,
          cache_read_input_tokens = cached_tokens,
          output_tokens = output_tokens,
      )

  def _responses_usage_from_chat_usage(self, usage: Optional[UsageInfo]) -> ResponsesUsageInfo:
      if usage is None:
          return ResponsesUsageInfo()
      prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
      completion_tokens = getattr(usage, "completion_tokens", 0) or 0
      total_tokens = getattr(usage, "total_tokens", prompt_tokens + completion_tokens) or 0
      prompt_details = getattr(usage, "prompt_tokens_details", None)
      cached_tokens = getattr(prompt_details, "cached_tokens", 0) or 0
      missed_tokens = getattr(
          prompt_details, "missed_tokens", prompt_tokens - cached_tokens) or 0
      return ResponsesUsageInfo(
          input_tokens = prompt_tokens,
          input_tokens_details = {
              "cached_tokens": cached_tokens,
              "missed_tokens": missed_tokens,
          },
          output_tokens = completion_tokens,
          total_tokens = total_tokens,
      )

  def _responses_usage_from_dict(self, usage: Optional[Dict[str, Any]]) -> ResponsesUsageInfo:
      if not usage:
          return ResponsesUsageInfo()
      prompt_tokens = usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0
      completion_tokens = usage.get(
          "completion_tokens", usage.get("output_tokens", 0)) or 0
      total_tokens = usage.get("total_tokens", prompt_tokens + completion_tokens) or 0
      prompt_details = usage.get(
          "prompt_tokens_details", usage.get("input_tokens_details", {})) or {}
      cached_tokens = prompt_details.get("cached_tokens", 0) or 0
      missed_tokens = prompt_details.get(
          "missed_tokens", prompt_tokens - cached_tokens) or 0
      return ResponsesUsageInfo(
          input_tokens = prompt_tokens,
          input_tokens_details = {
              "cached_tokens": cached_tokens,
              "missed_tokens": missed_tokens,
          },
          output_tokens = completion_tokens,
          total_tokens = total_tokens,
      )

  def _responses_tool_schemas_by_name(
      self, tools: Optional[List[Dict[str, Any]]]
  ) -> Dict[str, Dict[str, Any]]:
      schemas: Dict[str, Dict[str, Any]] = {}
      for tool in tools or []:
          if not isinstance(tool, dict):
              continue
          function = tool.get("function")
          if isinstance(function, dict):
              name = function.get("name") or tool.get("name")
              parameters = function.get("parameters") or tool.get("parameters")
          else:
              name = tool.get("name")
              parameters = tool.get("parameters")
          if isinstance(name, str) and isinstance(parameters, dict):
              schemas[name] = parameters
      return schemas

  def _coerce_json_value_by_schema(self, value: Any, schema: Any) -> Any:
      if not isinstance(schema, dict):
          return value

      schema_type = schema.get("type")
      if isinstance(schema_type, list):
          schema_type = next((item for item in schema_type if item != "null"), None)

      if schema_type == "boolean" and isinstance(value, str):
          lower = value.strip().lower()
          if lower == "true":
              return True
          if lower == "false":
              return False
      if schema_type == "integer" and isinstance(value, str):
          try:
              return int(value.strip())
          except ValueError:
              return value
      if schema_type == "number" and isinstance(value, str):
          try:
              return float(value.strip())
          except ValueError:
              return value
      if schema_type == "array":
          if isinstance(value, str):
              try:
                  parsed_value = json.loads(value)
              except json.JSONDecodeError:
                  parsed_value = value
              value = parsed_value
          if isinstance(value, list):
              item_schema = schema.get("items")
              return [
                  self._coerce_json_value_by_schema(item, item_schema)
                  for item in value
              ]
          return value
      if schema_type == "object" and isinstance(value, dict):
          properties = schema.get("properties")
          if not isinstance(properties, dict):
              return value
          coerced = dict(value)
          for key, prop_schema in properties.items():
              if key in coerced:
                  coerced[key] = self._coerce_json_value_by_schema(
                      coerced[key], prop_schema)
          return coerced
      return value

  def _coerce_responses_tool_argument_fallback(
      self, value: Any, key: Optional[str] = None
  ) -> Any:
      if isinstance(value, dict):
          return {
              item_key: self._coerce_responses_tool_argument_fallback(
                  item_value, item_key)
              for item_key, item_value in value.items()
          }
      if isinstance(value, list):
          return [
              self._coerce_responses_tool_argument_fallback(item)
              for item in value
          ]
      if isinstance(value, float) and value.is_integer():
          return int(value)

      int_keys = {
          "autoResolutionMs",
          "content_offset_chars",
          "duration",
          "expected_size_bytes",
          "limit",
          "max_output_tokens",
          "pageno",
          "recency",
          "session_id",
          "yield_time_ms",
      }
      bool_keys = {
          "login",
          "stream",
          "tty",
      }
      if isinstance(value, str) and key in int_keys:
          try:
              parsed = float(value.strip())
              if parsed.is_integer():
                  return int(parsed)
          except ValueError:
              return value
      if isinstance(value, str) and key in bool_keys:
          lower = value.strip().lower()
          if lower == "true":
              return True
          if lower == "false":
              return False
      return value

  def _coerce_responses_tool_arguments(
      self,
      name: Optional[str],
      arguments: Any,
      tool_schemas: Dict[str, Dict[str, Any]],
  ) -> str:
      if isinstance(arguments, str):
          try:
              parsed_arguments = json.loads(arguments)
          except json.JSONDecodeError:
              return arguments
      else:
          parsed_arguments = arguments or {}

      if isinstance(name, str) and name in tool_schemas:
          parsed_arguments = self._coerce_json_value_by_schema(
              parsed_arguments, tool_schemas[name])
      parsed_arguments = self._coerce_responses_tool_argument_fallback(
          parsed_arguments)
      return json.dumps(parsed_arguments or {}, ensure_ascii = False)

  def _responses_function_call_item(
      self,
      tool_call: Any,
      tool_schemas: Optional[Dict[str, Dict[str, Any]]] = None,
  ) -> Dict[str, Any]:
      tool_call_id = getattr(tool_call, "id", None)
      function = getattr(tool_call, "function", None)
      if isinstance(tool_call, dict):
          tool_call_id = tool_call.get("id", tool_call_id)
          function = tool_call.get("function", function)

      name = getattr(function, "name", None)
      arguments = getattr(function, "arguments", None)
      if isinstance(function, dict):
          name = function.get("name", name)
          arguments = function.get("arguments", arguments)
      arguments = self._coerce_responses_tool_arguments(
          name, arguments, tool_schemas or {})

      call_id = tool_call_id or f"call_{shortuuid.random()}"
      return {
          "type": "function_call",
          "id": f"fc_{shortuuid.random()}",
          "call_id": call_id,
          "name": name or "",
          "arguments": arguments,
          "status": "completed",
      }

  def _responses_message_item(
      self, item_id: str, text: str, status: str = "completed"
  ) -> Dict[str, Any]:
      return {
          "type": "message",
          "id": item_id,
          "status": status,
          "role": "assistant",
          "content": [{
              "type": "output_text",
              "text": text,
              "annotations": [],
          }],
      }

  def _responses_response_object(
      self,
      request: ResponsesRequest,
      response_id: str,
      created_at: int,
      status: str,
      output: List[Dict[str, Any]],
      usage: Optional[ResponsesUsageInfo],
      output_text: Optional[str] = None,
  ) -> ResponsesResponse:
      completed_at = int(time.time()) if status in ("completed", "incomplete", "failed") else None
      incomplete_details = None
      if status == "incomplete":
          incomplete_details = {"reason": "max_output_tokens"}
      return ResponsesResponse(
          id = response_id,
          created_at = created_at,
          status = status,
          completed_at = completed_at,
          incomplete_details = incomplete_details,
          instructions = request.instructions,
          max_output_tokens = request.max_output_tokens or request.max_tokens,
          model = self.model_name,
          output = output,
          output_text = output_text,
          parallel_tool_calls = bool(request.parallel_tool_calls),
          previous_response_id = request.previous_response_id,
          reasoning = request.reasoning or {"effort": None, "summary": None},
          store = bool(request.store),
          temperature = request.temperature,
          text = request.text or {"format": {"type": "text"}},
          tool_choice = request.tool_choice,
          tools = request.tools or [],
          top_p = request.top_p,
          truncation = request.truncation or "disabled",
          usage = usage,
          user = request.user,
          metadata = request.metadata or {},
      )

  def _chat_response_to_responses_response(
      self, request: ResponsesRequest, chat_response: ChatCompletionResponse
  ) -> ResponsesResponse:
      response_id = chat_response.id
      created_at = chat_response.created
      output: List[Dict[str, Any]] = []
      output_text = ""
      finish_reason = None
      tool_schemas = self._responses_tool_schemas_by_name(request.tools)

      for choice in chat_response.choices:
          finish_reason = choice.finish_reason
          message = choice.message
          content = message.content or ""
          if content:
              item_id = f"msg_{shortuuid.random()}"
              output.append(self._responses_message_item(item_id, content))
              output_text += content
          if message.tool_calls:
              for tool_call in message.tool_calls:
                  output.append(self._responses_function_call_item(
                      tool_call, tool_schemas))

      status = "incomplete" if finish_reason == "length" else "completed"
      return self._responses_response_object(
          request = request,
          response_id = response_id,
          created_at = created_at,
          status = status,
          output = output,
          usage = self._responses_usage_from_chat_usage(chat_response.usage),
          output_text = output_text or None,
      )

  def _responses_sse_event(
      self,
      event_type: str,
      payload: Dict[str, Any],
      sequence_number: int,
  ) -> str:
      payload = dict(payload)
      payload["type"] = event_type
      payload["sequence_number"] = sequence_number
      data = json.dumps(payload, ensure_ascii = False, separators = (",", ":"))
      return f"event: {event_type}\ndata: {data}\n\n"

  async def create_response(
      self, request: ResponsesRequest, raw_request: Request
  ) -> Union[ErrorResponse, ResponsesResponse,
             Tuple[AsyncGenerator[str, None], AsyncGenerator]]:
      try:
          chat_request = self._build_chat_request_from_responses(request)
          if len(chat_request.messages) == 0:
              return self.create_error_response("Empty input")
      except Exception as e:
          logging.error("Error in applying responses request: %s", e)
          traceback.print_exc()
          return self.create_error_response(str(e))

      if getattr(raw_request, "headers", {}).get("x-fastllm-codex-title-mode") == "local":
          from .codex_title import local_codex_title
          title = local_codex_title(request, chat_request.messages)
          if title is not None:
              error = await self._check_model(request)
              if error is not None:
                  return error
              content = json.dumps({"title": title}, ensure_ascii=False)
              response_id = f"resp_{shortuuid.random()}"
              created_at = int(time.time())
              if request.stream:
                  async def title_stream():
                      yield "data: " + json.dumps({
                          "id": response_id, "created": created_at,
                          "choices": [{"delta": {"content": content}, "finish_reason": "stop"}],
                          "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                      }, ensure_ascii=False) + "\n\n"
                  return self.responses_stream_generator(request, title_stream()), None
              return self._responses_response_object(
                  request, response_id, created_at, "completed",
                  [self._responses_message_item(f"msg_{shortuuid.random()}", content)],
                  ResponsesUsageInfo(), output_text=content)

      generator = await self.create_chat_completion(chat_request, raw_request)
      if isinstance(generator, ErrorResponse):
          return generator

      if request.stream:
          return (self.responses_stream_generator(request, generator[0]),
                  generator[1])

      assert isinstance(generator, ChatCompletionResponse)
      return self._chat_response_to_responses_response(request, generator)

  async def responses_stream_generator(
      self,
      request: ResponsesRequest,
      chat_stream: AsyncIterator[str],
  ) -> AsyncGenerator[str, None]:
      response_id = f"resp_{shortuuid.random()}"
      created_at = int(time.time())
      sequence_number = 0
      response_started = False
      message_started = False
      content_started = False
      message_item_id = f"msg_{shortuuid.random()}"
      output_text = ""
      output: List[Dict[str, Any]] = []
      tool_calls: Dict[int, Dict[str, Any]] = {}
      tool_schemas = self._responses_tool_schemas_by_name(request.tools)
      usage = ResponsesUsageInfo()
      finish_reason = None

      def next_event(event_type: str, payload: Dict[str, Any]) -> str:
          nonlocal sequence_number
          sequence_number += 1
          return self._responses_sse_event(event_type, payload, sequence_number)

      def ensure_response_started() -> List[str]:
          nonlocal response_started
          if response_started:
              return []
          response_started = True
          response = self._responses_response_object(
              request = request,
              response_id = response_id,
              created_at = created_at,
              status = "in_progress",
              output = [],
              usage = None,
          )
          return [next_event("response.created", {
              "response": response.model_dump(),
          })]

      def ensure_text_item_started() -> List[str]:
          nonlocal message_started
          nonlocal content_started
          events = ensure_response_started()
          if not message_started:
              message_started = True
              item = self._responses_message_item(
                  message_item_id, "", status = "in_progress")
              item["content"] = []
              events.append(next_event("response.output_item.added", {
                  "output_index": 0,
                  "item": item,
              }))
          if not content_started:
              content_started = True
              events.append(next_event("response.content_part.added", {
                  "item_id": message_item_id,
                  "output_index": 0,
                  "content_index": 0,
                  "part": {
                      "type": "output_text",
                      "text": "",
                      "annotations": [],
                  },
              }))
          return events

      async for chunk in chat_stream:
          for line in chunk.splitlines():
              line = line.strip()
              if not line.startswith("data:"):
                  continue
              data_str = line[len("data:"):].strip()
              if data_str == "[DONE]":
                  continue
              try:
                  data = json.loads(data_str)
              except json.JSONDecodeError:
                  continue

              if "error" in data:
                  for event_data in ensure_response_started():
                      yield event_data
                  # Responses clients (including Codex) need a terminal
                  # response.failed object; a Chat-style error envelope alone
                  # is otherwise reported as an unexpectedly closed stream.
                  response = self._responses_response_object(
                      request, response_id, created_at, "failed", [], usage,
                      output_text = output_text or None,
                  )
                  error = data["error"]
                  response.error = {
                      "code": ("context_length_exceeded" if error.get("type") == "context_length_exceeded"
                               else "server_error"),
                      "message": error.get("message", "Generation failed."),
                  }
                  yield next_event("response.failed", {"response": response.model_dump()})
                  return

              response_id = data.get("id", response_id)
              created_at = data.get("created", created_at)
              for event_data in ensure_response_started():
                  yield event_data

              choices = data.get("choices", [])
              if not choices:
                  if "usage" in data:
                      usage = self._responses_usage_from_dict(data.get("usage"))
                  continue

              choice = choices[0]
              if choice.get("finish_reason") is not None:
                  finish_reason = choice.get("finish_reason")
              delta = choice.get("delta") or {}
              if "usage" in data:
                  usage = self._responses_usage_from_dict(data.get("usage"))

              text_delta = delta.get("content")
              if text_delta:
                  for event_data in ensure_text_item_started():
                      yield event_data
                  output_text += text_delta
                  yield next_event("response.output_text.delta", {
                      "item_id": message_item_id,
                      "output_index": 0,
                      "content_index": 0,
                      "delta": text_delta,
                  })

              for tool_delta in delta.get("tool_calls", []) or []:
                  index = tool_delta.get("index", 0)
                  current = tool_calls.setdefault(index, {
                      "id": tool_delta.get("id") or f"call_{shortuuid.random()}",
                      "name": "",
                      "arguments": "",
                  })
                  if tool_delta.get("id"):
                      current["id"] = tool_delta["id"]
                  function = tool_delta.get("function") or {}
                  if function.get("name"):
                      current["name"] += function["name"]
                  if function.get("arguments"):
                      current["arguments"] += function["arguments"]

      for event_data in ensure_response_started():
          yield event_data

      output_index = 0
      if message_started:
          message_item = self._responses_message_item(message_item_id, output_text)
          output.append(message_item)
          yield next_event("response.output_text.done", {
              "item_id": message_item_id,
              "output_index": output_index,
              "content_index": 0,
              "text": output_text,
          })
          yield next_event("response.content_part.done", {
              "item_id": message_item_id,
              "output_index": output_index,
              "content_index": 0,
              "part": {
                  "type": "output_text",
                  "text": output_text,
                  "annotations": [],
              },
          })
          yield next_event("response.output_item.done", {
              "output_index": output_index,
              "item": message_item,
          })
          output_index += 1

      for index in sorted(tool_calls):
          tool_call = tool_calls[index]
          arguments = self._coerce_responses_tool_arguments(
              tool_call["name"], tool_call["arguments"], tool_schemas)
          item = {
              "type": "function_call",
              "id": f"fc_{shortuuid.random()}",
              "call_id": tool_call["id"],
              "name": tool_call["name"],
              "arguments": arguments,
              "status": "completed",
          }
          output.append(item)
          added_item = dict(item)
          added_item["arguments"] = ""
          added_item["status"] = "in_progress"
          yield next_event("response.output_item.added", {
              "output_index": output_index,
              "item": added_item,
          })
          if arguments:
              yield next_event("response.function_call_arguments.delta", {
                  "item_id": item["id"],
                  "output_index": output_index,
                  "delta": arguments,
              })
          yield next_event("response.function_call_arguments.done", {
              "item_id": item["id"],
              "output_index": output_index,
              "arguments": arguments,
          })
          yield next_event("response.output_item.done", {
              "output_index": output_index,
              "item": item,
          })
          output_index += 1

      if not output and output_text == "":
          message_item = self._responses_message_item(message_item_id, "")
          output.append(message_item)

      status = "incomplete" if finish_reason == "length" else "completed"
      response = self._responses_response_object(
          request = request,
          response_id = response_id,
          created_at = created_at,
          status = status,
          output = output,
          usage = usage,
          output_text = output_text or None,
      )
      event_type = "response.incomplete" if status == "incomplete" else "response.completed"
      yield next_event(event_type, {
          "response": response.model_dump(),
      })

  def _create_anthropic_sse_event(self, event_name: str, payload: BaseModel) -> str:
      data = payload.model_dump_json(exclude_none = True)
      return f"event: {event_name}\ndata: {data}\n\n"

  async def create_anthropic_message(
      self, request: AnthropicMessageRequest, raw_request: Request
  ) -> Union[ErrorResponse, AsyncGenerator[str, None],
             AnthropicMessageResponse,
             Tuple[AsyncGenerator[str, None], AsyncGenerator]]:
      error_check_ret = await self._check_model(request)
      if error_check_ret is not None:
          return error_check_ret

      try:
          conversation: List[ConversationMessage] = []
          media = LoadedMedia()
          if request.system is not None:
              system_messages, system_media = self._parse_anthropic_message_content(
                  "system", request.system)
              conversation.extend(system_messages)
              media.extend(system_media)

          for m in request.messages:
              messages, message_media = self._parse_anthropic_message_content(
                  m.role, m.content)
              conversation.extend(messages)
              media.extend(message_media)

          conversation = self._order_tool_results(
              self._normalize_system_messages(conversation))
          if len(conversation) == 0:
              raise Exception("Empty msg")

          messages = []
          for msg in conversation:
              msg_dict = {
                  "role": msg.role,
                  "content": msg.content,
              }
              if msg.tool_calls is not None:
                  msg_dict["tool_calls"] = self._normalize_internal_tool_calls(
                      msg.tool_calls)
              if msg.tool_call_id is not None:
                  msg_dict["tool_call_id"] = msg.tool_call_id
              if msg.name is not None:
                  msg_dict["name"] = msg.name
              if msg.reasoning_content is not None:
                  msg_dict["reasoning_content"] = msg.reasoning_content
              messages.append(msg_dict)
      except Exception as e:
          logging.error("Error in applying anthropic request: %s", e)
          traceback.print_exc()
          self._cleanup_temp_paths(media.temp_paths if "media" in locals() else [])
          return self.create_error_response(str(e))

      request_id = f"msg_{shortuuid.encode(uuid.uuid4())}"
      parser_tools, model_tools = self._convert_anthropic_tools(request.tools)
      parser_request = self._build_anthropic_parser_request(
          request, messages, parser_tools)
      default_gen = self.model.default_generation_config
      top_p = request.top_p if request.top_p is not None else default_gen['top_p']
      top_k = request.top_k if request.top_k is not None else default_gen['top_k']
      temperature = request.temperature if request.temperature is not None else default_gen['temperature']
      do_sample, top_p, top_k, temperature = self._normalize_sampling_args(top_p, top_k, temperature)
      frequency_penalty = default_gen['repetition_penalty']
      max_length = request.max_tokens or -1

      # Claude Code sends effort through Anthropic output_config. Resolve it
      # with the same model-specific rules as Chat Completions, and use the
      # same template arguments for token counting and generation.
      try:
          reasoning_request = ChatCompletionRequest(
              model=request.model, messages=[{"role": "user", "content": ""}],
              reasoning_effort=(request.output_config or {}).get("effort"))
          thinking_effort = self._resolve_kimi_k3_reasoning_effort(reasoning_request)
          if thinking_effort is None:
              thinking_effort = self._resolve_deepseek_v41_reasoning_effort(
                  reasoning_request)
          enable_thinking = self.enable_thinking
          if reasoning_request.reasoning_effort is not None:
              enable_thinking = reasoning_request.reasoning_effort != "none"
          if request.thinking is not None:
              thinking_type = request.thinking.get("type")
              if thinking_type not in {"enabled", "adaptive", "disabled"}:
                  raise ValueError("thinking.type must be enabled, adaptive, or disabled")
              enable_thinking = thinking_type != "disabled"
          qwen_effort = self._resolve_qwen3_5_reasoning_effort(reasoning_request, enable_thinking)
          if qwen_effort == "off":
              enable_thinking = False
          template_kwargs = self._resolve_chat_template_kwargs(
              reasoning_request, qwen_effort,
              self._resolve_glm5_next_reasoning_effort(reasoning_request), enable_thinking)
          if reasoning_request.reasoning_effort is not None:
              template_kwargs = dict(template_kwargs or {})
              template_kwargs.setdefault("reasoning_effort", reasoning_request.reasoning_effort)
      except ValueError as error:
          self._cleanup_temp_paths(media.temp_paths)
          return self.create_error_response(str(error))

      if request.stop_sequences:
          logging.warning("Anthropic stop_sequences are not supported yet and will be ignored.")

      if (not(self.hide_input)):
         logging.debug("fastllm anthropic input message: %s", messages)

      model_images = media.images if media.images else None
      model_videos = media.videos if media.videos else None

      launch_kwargs = {
          "max_length": max_length,
          "min_length": 0,
          "do_sample": do_sample,
          "top_p": top_p,
          "top_k": top_k,
          "temperature": temperature,
          "repeat_penalty": frequency_penalty,
          "tools": model_tools,
          "one_by_one": True,
          "enable_thinking": enable_thinking,
          "images": model_images,
          "videos": model_videos,
      }
      if template_kwargs is not None:
          launch_kwargs["chat_template_kwargs"] = template_kwargs
      if self._is_kimi_k3_model():
          launch_kwargs["thinking_effort"] = thinking_effort
      elif (self._is_deepseek_v41_model()
            and thinking_effort is not None):
          launch_kwargs["thinking_effort"] = thinking_effort

      try:
          input_token_len, handle = await self._launch_api_request(
              messages, launch_kwargs, raw_request, parser_request)
      except (ValueError, TemplateError) as error:
          # Deterministic input/template failures must reach the SDK as a 400.
          # An uncaught exception becomes a 500, which Claude Code retries.
          return self.create_error_response(
              f"Could not prepare model input: {error}",
              err_type = "invalid_request_error")
      finally:
          self._cleanup_temp_paths(media.temp_paths)
      self.conversation_handles[request_id] = handle
      register = getattr(self.model, "register_request_observation", None)
      if callable(register):
          register(handle, request_id)
      response_statistics: Dict[str, int] = {}
      result_generator = self._stream_response_handle_with_statistics(
          handle, response_statistics, request_id)

      emit_reasoning_content = self._uses_tagged_reasoning_response(enable_thinking, template_kwargs)
      if request.stream:
          return (self.anthropic_message_stream_generator(
              request, raw_request, result_generator, request_id,
              input_token_len, parser_request, handle = handle,
              response_statistics = response_statistics,
              emit_reasoning_content = emit_reasoning_content),
              BackgroundTask(self.check_disconnect, raw_request, request_id, handle))
      else:
          try:
              return await self.anthropic_message_full_generator(
                  request, raw_request, handle, result_generator, request_id,
                  input_token_len, parser_request,
                  response_statistics = response_statistics,
                  emit_reasoning_content = emit_reasoning_content)
          except (PromptTooLongError, CapacityUnavailableError) as e:
              self._release_conversation_handle(request_id, handle)
              return self.create_error_response(str(e))
          except ValueError as e:
              return self.create_error_response(str(e))

  async def create_chat_completion(
      self, request: ChatCompletionRequest, raw_request: Request
  ) -> Union[ErrorResponse, AsyncGenerator[str, None],
              ChatCompletionResponse, 
              Tuple[AsyncGenerator[str, None], AsyncGenerator]]:
      """Completion API similar to OpenAI's API.

      See https://platform.openai.com/docs/api-reference/chat/create
      for the API specification. This API mimics the OpenAI
      ChatCompletion API.

      NOTE: Currently we do not support the following feature:
          - function_call (Users should implement this by themselves)
      """
      error_check_ret = await self._check_model(request)
      if error_check_ret is not None:
          return error_check_ret
      
      query:str = ""
      if request.prompt:
         request.messages.append({"role": "user", "content": request.prompt})
      try:
          # print("request", str(request))
          conversation: List[ConversationMessage] = []
          media = LoadedMedia()
          for m in request.messages:
              messages, message_media = self._parse_chat_message_content(
                  m["role"], m.get("content"),
                  tool_calls=m.get("tool_calls"),
                  tool_call_id=m.get("tool_call_id"),
                  name=m.get("name"),
                  reasoning_content=m.get(
                      "reasoning_content", m.get("reasoning")))

              conversation.extend(messages)
              media.extend(message_media)

          if FastLLmModel._is_qwen3_5(self.model) and any(
                  message.role == "developer" for message in conversation):
              # Harness/pi-ai sends developer instructions for reasoning models.
              # Qwen3.5/3.8 templates accept one leading system message instead.
              # Preserve native developer handling for other model families.
              for message in conversation:
                  if message.role == "developer":
                      message.role = "system"
              conversation = self._order_tool_results(
                  self._normalize_system_messages(conversation))

          if len(conversation) == 0:
            raise Exception("Empty msg")
          messages = []
          for msg in conversation:
            msg_dict = {"role": msg.role, "content": msg.content}
            if msg.tool_calls is not None:
                parsed_tool_calls = []
                for tc in msg.tool_calls:
                    tc_copy = dict(tc) if isinstance(tc, dict) else tc
                    if isinstance(tc_copy, dict) and "function" in tc_copy:
                        func = tc_copy["function"]
                        if isinstance(func, dict) and isinstance(func.get("arguments"), str):
                            func = dict(func)
                            try:
                                func["arguments"] = json.loads(func["arguments"])
                            except (json.JSONDecodeError, TypeError):
                                pass
                            tc_copy = dict(tc_copy)
                            tc_copy["function"] = func
                    parsed_tool_calls.append(tc_copy)
                msg_dict["tool_calls"] = parsed_tool_calls
            if msg.tool_call_id is not None:
                msg_dict["tool_call_id"] = msg.tool_call_id
            if msg.name is not None:
                msg_dict["name"] = msg.name
            if msg.reasoning_content is not None:
                msg_dict["reasoning_content"] = msg.reasoning_content
            messages.append(msg_dict)

          messages = prepare_structured_output(messages, request.response_format)

      except Exception as e:
          logging.error("Error in applying chat template from request: %s", e)
          traceback.print_exc()
          self._cleanup_temp_paths(media.temp_paths if "media" in locals() else [])
          return self.create_error_response(str(e))

      request_id = f"fastllm-{self.model_name}-{random_uuid()}"
      request_path = getattr(getattr(raw_request, "url", None), "path",
                             "/v1/chat/completions")
      
      default_gen = self.model.default_generation_config
      top_p = request.top_p if request.top_p is not None else default_gen['top_p']
      top_k = request.top_k if request.top_k is not None else default_gen['top_k']
      temperature = request.temperature if request.temperature is not None else default_gen['temperature']
      do_sample, top_p, top_k, temperature = self._normalize_sampling_args(top_p, top_k, temperature)
      frequency_penalty = default_gen['repetition_penalty']
      if request.frequency_penalty and request.frequency_penalty != 0.0:
        frequency_penalty = request.frequency_penalty

      clover_options = None
      if getattr(self.model, "config", {}).get("model_type") == "clover_moe":
          clover_options = dict(request.clover_options or {})
          # OpenAI additive penalties are independent of repetition scaling.
          # An omitted field uses the checkpoint default; explicit zero disables it.
          for key in ("presence_penalty", "frequency_penalty"):
              value = getattr(request, key)
              if key in request.model_fields_set and value is not None:
                  clover_options[key] = value
              else:
                  clover_options.setdefault(key, default_gen[key])
          frequency_penalty = (request.repetition_penalty if request.repetition_penalty is not None
                               else default_gen['repetition_penalty'])
          if request.do_sample is not None:
              do_sample = request.do_sample and request.temperature != 0
          elif not any(getattr(request, key) is not None for key in ("temperature", "top_p", "top_k")):
              do_sample = default_gen.get("do_sample", False)

      max_length = request.max_tokens or -1
      min_length = request.min_tokens if request.min_tokens else 0
      stop_strings = self._normalize_stop_strings(request.stop)
      stop_token_ids = self._stop_token_ids_from_strings(stop_strings)

      enable_thinking = self.enable_thinking
      if request.reasoning_effort is not None:
          enable_thinking = request.reasoning_effort != "none"
      if request.chat_template_kwargs and "enable_thinking" in request.chat_template_kwargs:
          enable_thinking = bool(request.chat_template_kwargs["enable_thinking"])
      try:
          thinking_effort = self._resolve_kimi_k3_reasoning_effort(request)
          if thinking_effort is None:
              thinking_effort = (
                  self._resolve_deepseek_v41_reasoning_effort(request))
          qwen3_5_reasoning_effort = (
              self._resolve_qwen3_5_reasoning_effort(request, enable_thinking))
          if qwen3_5_reasoning_effort == "off":
              enable_thinking = False
          glm5_next_reasoning_effort = (
              self._resolve_glm5_next_reasoning_effort(request))
      except ValueError as error:
          self._cleanup_temp_paths(media.temp_paths)
          return self.create_error_response(str(error))
      chat_template_kwargs = self._resolve_chat_template_kwargs(
          request, qwen3_5_reasoning_effort,
          glm5_next_reasoning_effort, enable_thinking)
      tool_choice = self._serialize_tool_choice(request.tool_choice)

      #logging.info(request)
      if (not(self.hide_input)):
         logging.debug("fastllm input message: %s", messages)
      #logging.info(f"input tokens: {input_token_len}")

      model_images = media.images if media.images else None
      model_videos = media.videos if media.videos else None

      tools = [tool.model_dump(exclude_none=True) for tool in request.tools] if request.tools is not None else None
      messages = self._apply_kimi_k3_auto_tool_guidance(
          messages, tools, tool_choice)
      tool_choice = self._resolve_kimi_k3_auto_tool_choice(
          messages, tools, tool_choice)
      messages = self._apply_kimi_k3_required_tool_guidance(
          messages, tools, tool_choice)
      try:
          if self._uses_inkling_messages():
              # Inkling's template declares every supplied tool and has no
              # tool_choice field. Limit declarations to the selected functions.
              name = self._named_tool_choice(tool_choice)
              if tool_choice == "none":
                  tools = None
                  request = request.model_copy(update={"tools": None})
              elif name is not None:
                  tools = [tool for tool in tools or [] if tool["function"]["name"] == name]
                  if not tools:
                      raise ValueError(f"tool_choice requests unknown function {name!r}")
          messages, tools = self._apply_dots_tool_choice(
              messages, tools, tool_choice)
          messages, tools = self._apply_qwen_xml_tool_choice(
              messages, tools, tool_choice, request.parallel_tool_calls)
      except ValueError as error:
          self._cleanup_temp_paths(media.temp_paths)
          return self.create_error_response(str(error))
      effective_request = self._with_effective_tool_choice(
          request, tool_choice)

      launch_kwargs = {
          "max_length": max_length,
          "min_length": min_length,
          "do_sample": do_sample,
          "top_p": top_p,
          "top_k": top_k,
          "temperature": temperature,
          "repeat_penalty": frequency_penalty,
          "tools": tools,
          "one_by_one": True,
          "enable_thinking": enable_thinking,
          "images": model_images,
          "videos": model_videos,
          "stop_token_ids": stop_token_ids,
      }
      if chat_template_kwargs is not None:
          launch_kwargs["chat_template_kwargs"] = chat_template_kwargs
      if clover_options is not None:
          launch_kwargs["clover_options"] = clover_options
      if self._is_kimi_k3_model():
          launch_kwargs.update({
              "thinking_effort": thinking_effort,
              "tool_choice": tool_choice,
          })
      elif self._is_deepseek_v41_model() and thinking_effort is not None:
          # llm.py forwards this to encoding_dsv41.encode_messages as
          # reasoning_effort.
          launch_kwargs["thinking_effort"] = thinking_effort

      try:
          input_token_len, handle = await self._launch_api_request(
              messages, launch_kwargs, raw_request, effective_request)
      except (ValueError, TemplateError) as error:
          # Invalid input must not trigger the client's HTTP 500 retry loop.
          return self.create_error_response(
              f"Could not prepare model input: {error}",
              err_type = "invalid_request_error")
      finally:
          self._cleanup_temp_paths(media.temp_paths)
      # Store the mapping between conversation ID and handle
      self.conversation_handles[request_id] = handle
      register = getattr(self.model, "register_request_observation", None)
      if callable(register):
          register(handle, request_id)
      # logging.info(f"Created conversation: {request_id}, handle: {handle}")
      response_statistics: Dict[str, int] = {}
      result_generator = self._stream_response_handle_with_statistics(
          handle, response_statistics, request_id)
      # --think 是用户显式指定"在输出前补 <think>\n 起始标签"的开关，
      # 严格按用户意愿执行，与 enable_thinking（是否进入思考模式）解耦。
      need_think_prefix = self.think
      emit_reasoning_content = self._uses_tagged_reasoning_response(enable_thinking, chat_template_kwargs)
      # Streaming response
      if request.stream:
          stream = self.chat_completion_stream_generator(
              effective_request, raw_request, result_generator, request_id,
              input_token_len, think = need_think_prefix,
              emit_reasoning_content = emit_reasoning_content,
              handle = handle, response_statistics = response_statistics)
          if request.response_format and request.response_format.get("type") != "text":
              stream = self._structured_output_stream(stream, request.response_format)
          return (stream,
              BackgroundTask(self.check_disconnect, raw_request, request_id, handle))
      else:
          try:
              return await self.chat_completion_full_generator(
                  effective_request, raw_request, handle, result_generator,
                  request_id,
                  input_token_len, think = need_think_prefix,
                  emit_reasoning_content = emit_reasoning_content,
                  response_statistics = response_statistics)
          except (PromptTooLongError, CapacityUnavailableError) as e:
              self._release_conversation_handle(request_id, handle)
              return self.create_error_response(str(e))
          except ValueError as e:
              return self.create_error_response(str(e))

  def _release_conversation_handle(
      self, request_id: str, handle: Optional[int]
  ) -> bool:
    if handle is None or self.conversation_handles.get(request_id) != handle:
      return False
    reporter = getattr(self, "_request_reporters", {}).get(request_id)
    if reporter is not None:
      reporter.close_native_observation("conversation_handle_released")
    self.conversation_handles.pop(request_id, None)
    unregister = getattr(self.model, "unregister_request_observation_scoped", None)
    if callable(unregister):
      unregister(handle, request_id)
    else:
      unregister = getattr(self.model, "unregister_request_observation", None)
      if callable(unregister):
        unregister(handle)
    if reporter is not None:
      reporter.lifecycle("conversation_handle_released", owner_check="request_id_and_handle")
    return True

  def _new_request_reporter(self, request_id: str, handle: Optional[int]):
    provider = getattr(self.model, "next_observation_sequence", None)
    reporter = RequestProgressReporter(
        request_id,
        native_handle=handle,
        mode=observability_mode(),
        sequence_provider=provider if callable(provider) else None,
        status_provider=(lambda: self.model.get_request_status(handle, request_id))
            if callable(getattr(self.model, "get_request_status", None)) else None,
        diagnostics_provider=(lambda: self.model.get_request_diagnostics(handle, request_id))
            if callable(getattr(self.model, "get_request_diagnostics", None)) else None,
        # Native cache_result is the authoritative user event. Python keeps
        # the statistics for completion/usage but must not duplicate it.
        emit_cache_events=False)
    if not hasattr(self, "_request_reporters"):
      self._request_reporters = {}
    self._request_reporters[request_id] = reporter
    return reporter

  def _record_request_error(self, request_id, error):
    reporter = getattr(self, "_request_reporters", {}).get(request_id)
    if reporter is not None:
      reporter.error(error, stage="api_completion")

  def _finish_request_observation(self, request_id, handle, status):
    reporters = getattr(self, "_request_reporters", {})
    reporter = reporters.get(request_id)
    try:
      # A still-owned handle indicates an interrupted generator. Terminal
      # native errors already freed it and must use release, never abort.
      try:
        if handle is not None and self.conversation_handles.get(request_id) == handle:
          self._abort_conversation_handle(request_id, handle)
      except BaseException as error:
        if reporter is not None:
          reporter.error(error, stage="api_cleanup")
        status = "cleanup_error"
        raise
      finally:
        if reporter is not None:
          reporter.finish(status=status)
    finally:
      if reporter is not None:
        reporter.stop()
      reporters.pop(request_id, None)

  def _abort_conversation_handle(
      self, request_id: str, handle: Optional[int]
  ) -> bool:
    if handle is None or self.conversation_handles.get(request_id) != handle:
      return False
    reporter = getattr(self, "_request_reporters", {}).get(request_id)
    if reporter is not None:
      reporter.lifecycle("abort_requested")
    try:
      self.model.abort_handle(handle)
    except BaseException as error:
      self._record_request_error(request_id, error)
      raise
    finally:
      self._release_conversation_handle(request_id, handle)
    return True

  async def check_disconnect(self, raw_request: Request, request_id, handle: int):
    # SSEStreamingResponse runs cleanup after completion, disconnects and
    # response failures.  A naturally exhausted generator
    # releases ownership before its terminal SSE is yielded.  Only an
    # interrupted generator remains active here, so abort it while the
    # request_id still owns the integer handle.
    if not self._abort_conversation_handle(request_id, handle):
      return
    logging.info(f"Abort disconnected request: {request_id}")
    self._finish_request_observation(request_id, handle, "disconnected")
      
  @_observe_completion_lifecycle
  async def chat_completion_full_generator(
              self, request: ChatCompletionRequest, raw_request: Request,
              handle: int,
              result_generator: AsyncIterator,
              request_id: str,
              input_token_len: int,
              think: bool = False,
              emit_reasoning_content: bool = False,
              response_statistics: Optional[Dict[str, int]] = None
              ) -> Union[ErrorResponse, ChatCompletionResponse]:
      model_name = self.model_name
      created_time = int(time.time())
      result = "" if emit_reasoning_content else ("<think>\n" if think else "")
      completion_tokens = 0
      reporter = self._new_request_reporter(request_id, handle)
      reporter.request_context = {
          "model": model_name, "stream": bool(request.stream), "input_tokens": input_token_len,
          "max_tokens": request.max_tokens, "temperature": request.temperature,
          "top_p": request.top_p, "tool_count": len(request.tools or []),
          "response_format_type": (request.response_format or {}).get("type")}
      reporter.received(path="/v1/chat/completions")
      async for res in result_generator:
        res = self._normalize_model_delta(res)
        result += res
        completion_tokens += 1
        reporter.observe_cache(response_statistics)
        # Observe actual native counts; text deltas may contain multiple tokens
        # or be a five-second prefill heartbeat with no generated token.
        reporter.callback(response_statistics)
        if await raw_request.is_disconnected():
           self._abort_conversation_handle(request_id, handle)
           reporter.finish(status="disconnected")
           logging.info(f"Abort request: {request_id}")
           return self.create_error_response("Client disconnected")

      self._release_conversation_handle(request_id, handle)
      history_raw = result
      result, reasoning_content = self._split_reasoning_response(
          result, emit_reasoning_content, preserve_xtml=bool(request.tools))
      result, stopped_by_stop_string = self._truncate_at_stop(
          result, self._normalize_stop_strings(request.stop))
      usage = self._chat_usage(
          handle, response_statistics, input_token_len, completion_tokens)
      output_tokens = usage.completion_tokens or 0

      finish_reason = self._chat_finish_reason(
          output_tokens, request.max_tokens, stopped_by_stop_string)
      tool_call_info = self._parse_non_stream_tool_calls(
          result, request, finish_reason=finish_reason)
      if isinstance(tool_call_info, ErrorResponse):
          reporter.finish(
              status="tool_parse_error",
              output_tokens=usage.completion_tokens or 0)
          self._release_conversation_handle(request_id, handle)
          return tool_call_info

      if tool_call_info.tools_called:
          reporter.tool_call(len(tool_call_info.tool_calls))
          remember = getattr(self.model, "remember_deepseek_v41_tool_output", None)
          if callable(remember):
              remember(history_raw if emit_reasoning_content else result, tool_call_info.content,
                       [call.model_dump(exclude_none=True) for call in tool_call_info.tool_calls],
                       thinking=emit_reasoning_content, reasoning_content=reasoning_content)
          choice_data = ChatCompletionResponseChoice(
              index=0,
              message=ChatMessage(
                  role="assistant",
                  content=tool_call_info.content or None,
                  reasoning_content=reasoning_content or None,
                  tool_calls=tool_call_info.tool_calls,
              ),
              logprobs=None,
              finish_reason='tool_calls',
          )
      else:
          if finish_reason != "length":
              try:
                  validate_structured_output(tool_call_info.content, request.response_format)
              except ValueError as error:
                  reporter.error(error, stage="structured_output_validation")
                  reporter.finish(status="invalid_response_format", output_tokens=output_tokens)
                  self._release_conversation_handle(request_id, handle)
                  return self.create_error_response(
                      str(error), err_type="invalid_response_format",
                      status_code=HTTPStatus.INTERNAL_SERVER_ERROR)
          choice_data = ChatCompletionResponseChoice(
              index=0,
              message=ChatMessage(
                  role="assistant",
                  content=tool_call_info.content,
                  reasoning_content=reasoning_content or None,
              ),
              logprobs=None,
              finish_reason=finish_reason,
          )

      response = ChatCompletionResponse(
          id = request_id,
          created = created_time,
          model = model_name,
          choices = [choice_data],
          usage = usage,
      )

      self._release_conversation_handle(request_id, handle)

      reporter.finish(
          status="ok", output_tokens=usage.completion_tokens or 0)

      return response

  async def _structured_output_stream(self, stream, format_spec):
      content = []
      try:
          async for chunk in stream:
              for line in chunk.splitlines():
                  if not line.startswith("data: ") or line == "data: [DONE]":
                      continue
                  data = json.loads(line[6:])
                  for choice in data.get("choices", []):
                      delta = choice.get("delta") or {}
                      if delta.get("content"):
                          content.append(delta["content"])
                      if choice.get("finish_reason") == "stop":
                          try:
                              validate_structured_output("".join(content), format_spec)
                          except ValueError as error:
                              data = self.create_streaming_error_response(
                                  str(error), err_type="invalid_response_format",
                                  status_code=HTTPStatus.INTERNAL_SERVER_ERROR)
                              yield f"data: {data}\n\n"
                              yield "data: [DONE]\n\n"
                              return
              yield chunk
      finally:
          await stream.aclose()

            
  @_observe_completion_lifecycle
  async def chat_completion_stream_generator(
          self, request: ChatCompletionRequest, raw_request: Request,
          result_generator: AsyncIterator,
          request_id: str,
          input_token_len: int,
          think: bool,
          emit_reasoning_content: bool = False,
          handle: Optional[int] = None,
          response_statistics: Optional[Dict[str, int]] = None
          ) -> AsyncGenerator[str, None]:
      model_name = self.model_name
      created_time = int(time.time())
      chunk_object_type = "chat.completion.chunk"
      json_dump = lambda obj: json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
      fast_text_stream = not request.tools and not emit_reasoning_content
      stop_strings = self._normalize_stop_strings(request.stop)
      stop_filter_state = {"buffer": ""}
      stopped_by_stop_string = False
      reporter = self._new_request_reporter(request_id, handle)
      reporter.request_context = {
          "model": model_name, "stream": bool(request.stream), "input_tokens": input_token_len,
          "max_tokens": request.max_tokens, "temperature": request.temperature,
          "top_p": request.top_p, "tool_count": len(request.tools or []),
          "response_format_type": (request.response_format or {}).get("type")}
      reporter.received(path="/v1/chat/completions")

      # TODO: 支持request.n 和 request.echo配置
      first_iteration = True
      try:
        if first_iteration:
            # 1. role部分
            if fast_text_stream:
                data = json_dump({
                    "id": request_id,
                    "object": chunk_object_type,
                    "created": created_time,
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "delta": {"role": "assistant"},
                        "logprobs": None,
                        "finish_reason": None,
                    }],
                })
            else:
                choice_data = ChatCompletionResponseStreamChoice(
                                index = 0,
                                delta = DeltaMessage(role = "assistant"),
                                logprobs = None,
                                finish_reason = None)
                chunk = ChatCompletionStreamResponseWithUsage(
                    id = request_id,
                    object = chunk_object_type,
                    created = created_time,
                    choices = [choice_data],
                    model = model_name)
                data = chunk.model_dump_json(exclude_unset=True)
            yield f"data: {data}\n\n"
            first_iteration = False

        # 新增：发送<think>标签
        has_sent_label = False
        if not has_sent_label and think and not emit_reasoning_content:
            choice_data = ChatCompletionResponseStreamChoice(
                index=0,
                delta=DeltaMessage(content="<think>\n"),
                logprobs=None,
                finish_reason=None
            )
            chunk = ChatCompletionStreamResponseWithUsage(
                id=request_id,
                object=chunk_object_type,
                created=created_time,
                choices=[choice_data],
                model=model_name
            )
            data = chunk.model_dump_json(exclude_unset=True)
            yield f"data: {data}\n\n"  # 发送标签块
            has_sent_label = True      # 标记已发送标签

        # 2. content部分

        tool_call_parser = (
            self._create_function_call_parser(request) if request.tools else None
        )
        if tool_call_parser is not None:
            reporter.tool_parser_selected(type(tool_call_parser).__name__)
        
        completion_tokens = 0

        previous_token_ids = []
        current_token_ids = []
        previous_text = ""
        current_text = ""
        remember = (getattr(self.model, "remember_deepseek_v41_tool_output", None)
                    if request.tools and self._is_deepseek_v41_model() else None)
        history_content = ""
        history_tool_calls = []
        history_raw_parts = []
        history_reasoning_parts = []
        reasoning_state = self._new_reasoning_state(
            emit_reasoning_content, preserve_xtml=bool(request.tools))

        stream_exhausted = False
        async for res in result_generator:
            res = self._normalize_model_delta(res)
            completion_tokens += 1
            reporter.observe_cache(response_statistics)
            # Use native counts; empty prefill heartbeats are not output tokens.
            reporter.callback(response_statistics)
            if remember:
                history_raw_parts.append(res)
            delta_text = res

            reasoning_delta_messages, delta_text = self._consume_tagged_reasoning_delta(
                delta_text, reasoning_state)
            for reasoning_delta_message in reasoning_delta_messages:
                if remember:
                    history_reasoning_parts.append(reasoning_delta_message.reasoning_content or "")
                choice_data = ChatCompletionResponseStreamChoice(
                    index = 0,
                    delta = reasoning_delta_message,
                    logprobs = None,
                    finish_reason = None)
                chunk = ChatCompletionStreamResponseWithUsage(
                    id = request_id,
                    object = chunk_object_type,
                    created = created_time,
                    choices = [choice_data],
                    model = model_name)
                data = chunk.model_dump_json(exclude_unset=True)
                yield f"data: {data}\n\n"
            if delta_text == "":
                continue
            if not request.tools:
                delta_text, stop_hit = self._filter_stop_delta(
                    delta_text, stop_strings, stop_filter_state)
                if stop_hit:
                    stopped_by_stop_string = True
                if delta_text == "":
                    if stopped_by_stop_string:
                        break
                    continue

            # print("delta_text", delta_text)

            # Send token-by-token response for each request.n
            if tool_call_parser and request.tools:
                now_ids = tool_call_parser.get_token_ids(delta_text)
                # print("delta_text", delta_text, "now_ids", now_ids)

                current_text += delta_text
                current_token_ids += now_ids

                parse_result = tool_call_parser.parse_stream_chunk(
                                previous_text = previous_text,
                                current_text = current_text,
                                delta_text = delta_text,
                                previous_token_ids = previous_token_ids,
                                current_token_ids = current_token_ids,
                                delta_token_ids = now_ids)

                if remember:
                    history_content += parse_result.content or ""
                    history_tool_calls.extend(call.model_dump(exclude_none=True) for call in parse_result.valid_tool_calls)
                previous_text += delta_text
                previous_token_ids += now_ids
                if parse_result.has_invalid_tool_block:
                    diagnostics = self._format_tool_call_diagnostics(
                        parse_result.diagnostics)
                    logging.warning("Invalid stream tool call suppressed: %s",
                                    diagnostics)
                if parse_result.valid_tool_calls:
                    reporter.tool_call(len(parse_result.valid_tool_calls))
                if parse_result.content or parse_result.valid_tool_calls:
                    delta_message = DeltaMessage(
                        content = parse_result.content,
                        tool_calls = parse_result.valid_tool_calls,
                    )
                else:
                    delta_message = None
                # print("delta", delta_message)
            else:
                delta_message = DeltaMessage(content = delta_text)

            if (delta_message):
                if fast_text_stream:
                    data = json_dump({
                        "id": request_id,
                        "object": chunk_object_type,
                        "created": created_time,
                        "model": model_name,
                        "choices": [{
                            "index": 0,
                            "delta": {"content": delta_text},
                            "logprobs": None,
                            "finish_reason": None,
                        }],
                    })
                else:
                    choice_data = ChatCompletionResponseStreamChoice(
                        index = 0,
                        #delta = DeltaMessage(content = delta_text),
                        delta = delta_message,
                        logprobs = None,
                        finish_reason = None)
                    chunk = ChatCompletionStreamResponseWithUsage(
                        id = request_id,
                        object = chunk_object_type,
                        created = created_time,
                        choices = [choice_data],
                        model = model_name)
                    data = chunk.model_dump_json(exclude_unset=True)
                yield f"data: {data}\n\n"
            if stopped_by_stop_string:
                break
            #await asyncio.sleep(0)
        else:
            stream_exhausted = True

        # FetchResponseTokens removes a terminal backend context, so its
        # integer handle can be reused immediately.  Drop request ownership in
        # the same event-loop turn, before yielding any final content/usage
        # event.  An early server-side stop has not exhausted the backend and
        # must be aborted explicitly before ownership is released.
        if stream_exhausted:
            self._release_conversation_handle(request_id, handle)
        elif self._abort_conversation_handle(request_id, handle):
            logging.info(f"Abort early-terminated request: {request_id}")

        if (not request.tools) and not stopped_by_stop_string:
            delta_text = self._flush_stop_buffer(stop_strings, stop_filter_state)
            if delta_text:
                if fast_text_stream:
                    data = json_dump({
                        "id": request_id,
                        "object": chunk_object_type,
                        "created": created_time,
                        "model": model_name,
                        "choices": [{
                            "index": 0,
                            "delta": {"content": delta_text},
                            "logprobs": None,
                            "finish_reason": None,
                        }],
                    })
                else:
                    choice_data = ChatCompletionResponseStreamChoice(
                        index = 0,
                        delta = DeltaMessage(content = delta_text),
                        logprobs = None,
                        finish_reason = None)
                    chunk = ChatCompletionStreamResponseWithUsage(
                        id = request_id,
                        object = chunk_object_type,
                        created = created_time,
                        choices = [choice_data],
                        model = model_name)
                    data = chunk.model_dump_json(exclude_unset=True)
                yield f"data: {data}\n\n"

        tail = self._finish_reasoning_delta(reasoning_state)
        if tail is not None:
            choice_data = ChatCompletionResponseStreamChoice(
                index = 0,
                delta = tail,
                logprobs = None,
                finish_reason = None)
            chunk = ChatCompletionStreamResponseWithUsage(
                id = request_id,
                object = chunk_object_type,
                created = created_time,
                choices = [choice_data],
                model = model_name)
            data = chunk.model_dump_json(exclude_unset=True)
            yield f"data: {data}\n\n"
            reasoning_state["buffer"] = ""

        # 3. 结束标志
        usage = self._chat_usage(
            handle, response_statistics, input_token_len, completion_tokens)
        finish_reason = self._chat_finish_reason(
            usage.completion_tokens or 0, request.max_tokens,
            stopped_by_stop_string)
        final_stream_error_data = None
        if request.tools and tool_call_parser:
            final_diagnostics = tool_call_parser.finalize_stream(
                finish_reason=finish_reason)
            if final_diagnostics:
                diagnostics = self._format_tool_call_diagnostics(
                    final_diagnostics)
                logging.warning("Invalid stream tool call final state: %s",
                                diagnostics)
                if os.environ.get(
                        "FT_TOOLCALL_DEBUG_OUTPUT", "").strip().upper() in (
                            "1", "ON", "TRUE", "YES"):
                    logging.warning(
                        "Invalid stream raw output: chars=%d head=%r tail=%r",
                        len(current_text),
                        current_text[:2048],
                        current_text[-2048:],
                    )
                final_stream_error_data = self.create_streaming_error_response(
                    f"Invalid tool call: {diagnostics}",
                    err_type = "invalid_tool_call",
                )
            elif (tool_call_parser.has_valid_streamed_tool_calls
                  and not tool_call_parser.incomplete_tool_call):
                finish_reason = 'tool_calls'
        if final_stream_error_data is not None:
            data = final_stream_error_data
        elif fast_text_stream:
            data = json_dump({
                "id": request_id,
                "object": chunk_object_type,
                "created": created_time,
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "delta": {},
                    "finish_reason": finish_reason,
                }],
                "usage": usage.model_dump(),
            })
        else:
            choice_data = ChatCompletionResponseStreamChoice(
                index = 0,
                delta = DeltaMessage(),
                logprobs = None,
                finish_reason = finish_reason)
            chunk = ChatCompletionStreamResponseWithUsage(
                id = request_id,
                object = chunk_object_type,
                created = created_time,
                choices = [choice_data],
                model = model_name,
                usage = usage)
            data = chunk.model_dump_json(exclude_unset = True,
                                        exclude_none = True)
        if (final_stream_error_data is None and request.tools
                and tool_call_parser):
            flush_result = tool_call_parser.flush_stream_tool_calls()
            if remember and finish_reason == 'tool_calls':
                history_content += flush_result.content or ""
                history_tool_calls.extend(call.model_dump(exclude_none=True) for call in flush_result.valid_tool_calls)
                remember("".join(history_raw_parts), history_content, history_tool_calls,
                         thinking=emit_reasoning_content, reasoning_content="".join(history_reasoning_parts))
            if flush_result.content or flush_result.valid_tool_calls:
                delta_message = DeltaMessage(
                    content = flush_result.content,
                    tool_calls = flush_result.valid_tool_calls,
                )
                choice_data = ChatCompletionResponseStreamChoice(
                    index = 0,
                    delta = delta_message,
                    logprobs = None,
                    finish_reason = None)
                chunk = ChatCompletionStreamResponseWithUsage(
                    id = request_id,
                    object = chunk_object_type,
                    created = created_time,
                    choices = [choice_data],
                    model = model_name)
                flush_data = chunk.model_dump_json(exclude_unset = True,
                                                   exclude_none = True)
                yield f"data: {flush_data}\n\n"
        yield f"data: {data}\n\n"
      except ValueError as e:
        reporter.error(e, stage="stream_generation")
        # A native context error is terminal: fetching it already freed the
        # backend handle, which another request may have reused.
        if isinstance(e, (PromptTooLongError, CapacityUnavailableError)):
          self._release_conversation_handle(request_id, handle)
        elif self._abort_conversation_handle(request_id, handle):
          logging.info(f"Abort failed streaming request: {request_id}")
        data = self.create_streaming_error_response(
            str(e), err_type = "context_length_exceeded" if isinstance(e, PromptTooLongError) else "BadRequestError")
        reporter.finish(
            status="error",
            output_tokens=(response_statistics or {}).get("output_tokens"))
        yield f"data: {data}\n\n"
        yield "data: [DONE]\n\n"
        return

      reporter.finish(
          status="ok", output_tokens=usage.completion_tokens or 0)
      yield "data: [DONE]\n\n"
      await asyncio.sleep(0)

  async def anthropic_message_full_generator(
              self, request: AnthropicMessageRequest, raw_request: Request,
              handle: int,
              result_generator: AsyncIterator,
              request_id: str,
              input_token_len: int,
              parser_request: Optional[ChatCompletionRequest],
              response_statistics: Optional[Dict[str, int]] = None,
              emit_reasoning_content: bool = False
              ) -> Union[ErrorResponse, AnthropicMessageResponse]:
      model_name = self.model_name
      result = ""
      completion_tokens = 0
      async for res in result_generator:
        if (res == "[unused16]"):
            res = "<think>"
        elif (res == "[unused17]"):
            res = "</think>"
        result += res
        completion_tokens += 1
        if await raw_request.is_disconnected():
           print("is_disconnected!!!")
           self.model.abort_handle(handle)
           logging.info(f"Abort request: {request_id}")
           return self.create_error_response("Client disconnected")

      usage = self._anthropic_usage(
          handle, response_statistics, input_token_len, completion_tokens)
      self._release_conversation_handle(request_id, handle)
      result, reasoning_content = self._split_reasoning_response(
          result, emit_reasoning_content, preserve_xtml=bool(request.tools))
      if request.tools and parser_request is not None:
          tool_call_info = self._parse_non_stream_tool_calls(
              result, parser_request,
              finish_reason=self._chat_finish_reason(
                  usage.output_tokens, request.max_tokens))
          if isinstance(tool_call_info, ErrorResponse):
              return tool_call_info
      else:
          tool_call_info = ExtractedToolCallInformation(
              tools_called = False, tool_calls = [], content = result)

      blocks = self._build_anthropic_response_blocks(
          tool_call_info.content, tool_call_info.tool_calls)
      if reasoning_content:
          blocks.insert(0, AnthropicThinkingContentBlock(thinking=reasoning_content))
      response = AnthropicMessageResponse(
          id = request_id,
          content = blocks,
          model = model_name,
          stop_reason = ("tool_use" if tool_call_info.tools_called
                         else self._get_anthropic_stop_reason(
                             usage.output_tokens, request.max_tokens)),
          usage = usage,
      )

      if request_id in self.conversation_handles:
          del self.conversation_handles[request_id]

      return response

  async def anthropic_message_stream_generator(
          self, request: AnthropicMessageRequest, raw_request: Request,
          result_generator: AsyncIterator,
          request_id: str,
          input_token_len: int,
          parser_request: Optional[ChatCompletionRequest],
          handle: Optional[int] = None,
          response_statistics: Optional[Dict[str, int]] = None,
          emit_reasoning_content: bool = False
          ) -> AsyncGenerator[str, None]:
      model_name = self.model_name
      completion_tokens = 0
      next_content_index = 0
      text_block_index = None
      thinking_block_index = None
      tool_blocks: Dict[int, Dict[str, Any]] = {}
      emitted_tool_use = False
      if response_statistics is None:
          response_statistics = {}

      def message_start():
          # Keep prefill counts if a legacy stream releases the handle without
          # a terminal snapshot. Its output count is still changing here.
          statistics = response_statistics.copy()
          usage = self._anthropic_usage(
              handle, statistics, input_token_len, 0)
          statistics.pop("output_tokens", None)
          response_statistics.update(statistics)
          usage.output_tokens = 0
          message = AnthropicMessageResponse(
              id = request_id,
              content = [],
              model = model_name,
              stop_reason = None,
              stop_sequence = None,
              usage = usage,
          )
          return self._create_anthropic_sse_event(
              "message_start", MessageStartEvent(message = message))

      try:
          tool_parser = (
              self._create_function_call_parser(parser_request)
              if request.tools and parser_request is not None
              else None
          )

          reasoning_state = self._new_reasoning_state(
              emit_reasoning_content, preserve_xtml=bool(request.tools))

          async def parsed_deltas():
              nonlocal completion_tokens
              previous_text = ""
              previous_token_ids = []
              async for res in result_generator:
                  delta_text = self._normalize_model_delta(res)
                  completion_tokens += 1
                  reasoning_deltas, delta_text = self._consume_tagged_reasoning_delta(
                      delta_text, reasoning_state)
                  for reasoning_delta in reasoning_deltas:
                      yield reasoning_delta
                  if not delta_text:
                      continue
                  if tool_parser is None:
                      yield DeltaMessage(content=delta_text)
                      continue
                  now_ids = tool_parser.get_token_ids(delta_text)
                  parsed = tool_parser.parse_stream_chunk(
                      previous_text=previous_text,
                      current_text=previous_text + delta_text,
                      delta_text=delta_text,
                      previous_token_ids=previous_token_ids,
                      current_token_ids=previous_token_ids + now_ids,
                      delta_token_ids=now_ids)
                  previous_text += delta_text
                  previous_token_ids += now_ids
                  yield DeltaMessage(content=parsed.content,
                                     tool_calls=parsed.valid_tool_calls)

              # A terminal native handle may be reused before we yield the
              # parser's last buffered call or the closing SSE events.
              self._release_conversation_handle(request_id, handle)
              tail = self._finish_reasoning_delta(reasoning_state)
              if tail is not None:
                  yield tail
              if tool_parser is None:
                  return
              usage = self._anthropic_usage(
                  handle, response_statistics, input_token_len, completion_tokens)
              diagnostics = tool_parser.finalize_stream(
                  finish_reason=self._chat_finish_reason(
                      usage.output_tokens, request.max_tokens))
              if diagnostics:
                  raise ValueError("Invalid tool call: " +
                                   self._format_tool_call_diagnostics(diagnostics))
              # Qwen can finish after </function> with the outer delimiter
              # absent. Without finalization, clients see only the preceding
              # text and end_turn, silently dropping the intended action.
              parsed = tool_parser.flush_stream_tool_calls()
              yield DeltaMessage(content=parsed.content,
                                 tool_calls=parsed.valid_tool_calls)

          started = False
          async for delta_message in parsed_deltas():
              if not started:
                  started = True
                  yield message_start()
              if not delta_message:
                  continue

              if delta_message.reasoning_content:
                  if thinking_block_index is None:
                      thinking_block_index = next_content_index
                      next_content_index += 1
                      yield self._create_anthropic_sse_event(
                          "content_block_start", ContentBlockStartEvent(
                              index=thinking_block_index,
                              content_block=AnthropicThinkingContentBlock(thinking="")))
                  yield self._create_anthropic_sse_event(
                      "content_block_delta", ContentBlockDeltaEvent(
                          index=thinking_block_index,
                          delta=AnthropicThinkingDelta(
                              thinking=delta_message.reasoning_content)))

              if (thinking_block_index is not None
                      and (delta_message.content or delta_message.tool_calls)):
                  yield self._create_anthropic_sse_event(
                      "content_block_stop", ContentBlockStopEvent(index=thinking_block_index))
                  thinking_block_index = None

              if delta_message.content:
                  if tool_blocks:
                      for tool_state in sorted(
                              tool_blocks.values(),
                              key = lambda item: item["content_index"]):
                          yield self._create_anthropic_sse_event(
                              "content_block_stop",
                              ContentBlockStopEvent(index = tool_state["content_index"]))
                      tool_blocks = {}

                  if text_block_index is None:
                      text_block_index = next_content_index
                      next_content_index += 1
                      yield self._create_anthropic_sse_event(
                          "content_block_start",
                          ContentBlockStartEvent(
                              index = text_block_index,
                              content_block = AnthropicTextContentBlock(text = ""),
                          ))
                  yield self._create_anthropic_sse_event(
                      "content_block_delta",
                      ContentBlockDeltaEvent(
                          index = text_block_index,
                          delta = AnthropicTextDelta(text = delta_message.content),
                      ))

              for tool_delta in delta_message.tool_calls:
                  emitted_tool_use = True
                  if text_block_index is not None:
                      yield self._create_anthropic_sse_event(
                          "content_block_stop",
                          ContentBlockStopEvent(index = text_block_index))
                      text_block_index = None

                  tool_state = tool_blocks.get(tool_delta.index)
                  if tool_state is None:
                      content_index = next_content_index
                      next_content_index += 1
                      tool_state = {
                          "content_index": content_index,
                          "id": tool_delta.id or f"toolu_{shortuuid.random()}",
                          "name": "",
                      }
                      if (tool_delta.function is not None
                              and tool_delta.function.name is not None):
                          tool_state["name"] = tool_delta.function.name
                      tool_blocks[tool_delta.index] = tool_state
                      yield self._create_anthropic_sse_event(
                          "content_block_start",
                          ContentBlockStartEvent(
                              index = content_index,
                              content_block = AnthropicToolUseContentBlock(
                                  id = tool_state["id"],
                                  name = tool_state["name"],
                                  input = {},
                              ),
                          ))

                  if (tool_delta.function is not None
                          and tool_delta.function.name is not None
                          and tool_state["name"] == ""):
                      tool_state["name"] = tool_delta.function.name

                  if (tool_delta.function is not None
                          and tool_delta.function.arguments is not None):
                      yield self._create_anthropic_sse_event(
                          "content_block_delta",
                          ContentBlockDeltaEvent(
                              index = tool_state["content_index"],
                              delta = AnthropicInputJsonDelta(
                                  partial_json = tool_delta.function.arguments),
                          ))

          if not started:
              yield message_start()

          if thinking_block_index is not None:
              yield self._create_anthropic_sse_event(
                  "content_block_stop", ContentBlockStopEvent(index=thinking_block_index))
          if text_block_index is not None:
              yield self._create_anthropic_sse_event(
                  "content_block_stop",
                  ContentBlockStopEvent(index = text_block_index))
          for tool_state in sorted(
                  tool_blocks.values(), key = lambda item: item["content_index"]):
              yield self._create_anthropic_sse_event(
                  "content_block_stop",
                  ContentBlockStopEvent(index = tool_state["content_index"]))
          usage = self._anthropic_usage(
              handle, response_statistics, input_token_len,
              completion_tokens)
          yield self._create_anthropic_sse_event(
              "message_delta",
              MessageDeltaEvent(
                  delta = AnthropicMessageDelta(
                      stop_reason = ("tool_use" if emitted_tool_use
                                     else self._get_anthropic_stop_reason(
                                         usage.output_tokens, request.max_tokens)),
                      stop_sequence = None,
                  ),
                  usage = usage,
              ))
          yield self._create_anthropic_sse_event(
              "message_stop",
              MessageStopEvent())
      except ValueError as e:
          if isinstance(e, (PromptTooLongError, CapacityUnavailableError)):
              self._release_conversation_handle(request_id, handle)
          elif self._abort_conversation_handle(request_id, handle):
              logging.info(f"Abort failed Anthropic streaming request: {request_id}")
          error_data = json.dumps({
              "type": "error",
              "error": {
                  "type": "invalid_request_error",
                  "message": str(e),
              }
          })
          yield f"event: error\ndata: {error_data}\n\n"
          await asyncio.sleep(0)

      await asyncio.sleep(0)
      
  def create_streaming_error_response(
          self,
          message: str,
          err_type: str = "BadRequestError",
          status_code: HTTPStatus = HTTPStatus.BAD_REQUEST) -> str:
      error = self.create_error_response(message=message, err_type=err_type,
                                         status_code=status_code).model_dump()
      error["type"] = err_type
      json_str = json.dumps({"error": error})
      return json_str

  def abort_conversation(self, conversation_id: str) -> bool:
    if conversation_id in self.conversation_handles:
      handle = self.conversation_handles[conversation_id]
      try:
        self.model.abort_handle(handle)
        logging.info(f"Aborted conversation: {conversation_id}, handle: {handle}")
        # Remove the conversation from the mapping
        del self.conversation_handles[conversation_id]
        return True
      except Exception as e:
        logging.error(f"Error aborting conversation {conversation_id}: {e}")
        return False
    else:
      logging.warning(f"Conversation ID not found: {conversation_id}")
      return False
      
  def get_active_conversations(self) -> List[Dict[str, Any]]:
    result = []
    for conversation_id, handle in self.conversation_handles.items():
      result.append({
        "conversation_id": conversation_id,
        "handle": handle
      })
    return result
