from typing import NamedTuple, Optional, Tuple


class QwenReasoningLevels(NamedTuple):
    enabled: Tuple[str, ...]
    default: str
    # Older templates use enable_thinking alone to disable reasoning.
    off_effort: Optional[str] = None


_QWEN4_MOE_REASONING = QwenReasoningLevels(("low", "high", "xhigh"), "high", "off")
_QWEN_EXP_REASONING = QwenReasoningLevels(("low", "medium", "xhigh"), "xhigh")


class FastLLmModel:
    def __init__(self,
                 model_name,
                 model = None,
                 ):
        self.model_name = model_name
        current_model_context_window = self._read_positive_int(model, "get_max_input_len")
        native_model_context_window = self._positive_int(
            getattr(model, "native_context_window", None)
        ) or current_model_context_window
        kv_cache_token_limit = self._read_positive_int(model, "get_kv_cache_token_limit")
        configured_context_window_limit = self._positive_int(
            getattr(model, "configured_context_window_limit", None)
        )
        is_kimi_k3 = self._is_kimi_k3(model)
        is_glm5_next = self._is_glm5_next(model)
        qwen_reasoning = self.qwen_reasoning_levels(model)
        is_naive_n05 = self._is_naive_n05(model)
        is_deepseek_v41 = self._is_deepseek_v41(model)
        if getattr(model, "is_mistral5_nano", False) is True:
            reasoning_efforts = list(model.reasoning_efforts)
            default_reasoning_effort = "low"
        elif is_naive_n05:
            # Naive exposes a thinking switch; "low" enables thinking without
            # imposing a smaller token budget. Keep local interactive use off
            # by default, including Codex's auxiliary title generation turns.
            reasoning_efforts = ["none", "low"]
            default_reasoning_effort = "none"
        elif is_kimi_k3 or is_glm5_next:
            reasoning_efforts = ["none", "low", "high", "max"]
            default_reasoning_effort = "max"
        elif qwen_reasoning:
            reasoning_efforts = ["none", *qwen_reasoning.enabled]
            default_reasoning_effort = qwen_reasoning.default
        elif is_deepseek_v41:
            reasoning_efforts = ["none", "low", "high", "max"]
            default_reasoning_effort = "high"
        else:
            reasoning_efforts = []
            default_reasoning_effort = None
        input_modalities = (
            ["text", "image"]
            if self._supports_image_input(model) else ["text"])

        context_window_candidates = [
            value for value in (current_model_context_window, kv_cache_token_limit)
            if value is not None
        ]
        context_window = min(context_window_candidates) if context_window_candidates else 32768
        resolved_context = getattr(model, "context_config", None)
        if isinstance(resolved_context, dict) and resolved_context.get("configured"):
            context_window = self._positive_int(resolved_context.get("context_window")) or context_window
        auto_compact_token_limit = max(1, context_window * 9 // 10)

        self.context_window = context_window
        self.model_context_window = native_model_context_window
        self.kv_cache_token_limit = kv_cache_token_limit
        self.configured_context_window_limit = configured_context_window_limit
        codex_model = {
                "slug": model_name,
                "id": model_name,
                "display_name": model_name,
                "displayName": model_name,
                "description": "Local FastLLM model.",
                "app_ids": [],
                "hidden": False,
                "default_reasoning_level": default_reasoning_effort or "low",
                "supported_reasoning_levels": [
                    {"effort": effort, "description": (
                        "Disable thinking for faster responses." if effort == "none"
                        else "Enable thinking." if is_naive_n05
                        else f"Use {effort} reasoning effort.")}
                    for effort in reasoning_efforts
                ],
                "supported_reasoning_efforts": reasoning_efforts,
                "supportedReasoningEfforts": reasoning_efforts,
                "default_reasoning_effort": default_reasoning_effort,
                "defaultReasoningEffort": default_reasoning_effort,
                "shell_type": "shell_command",
                "visibility": "list",
                "minimal_client_version": "0.0.0",
                "supported_in_api": True,
                "available_in_plans": [],
                "priority": 0,
                "input_modalities": input_modalities,
                "inputModalities": input_modalities,
                "supports_personality": False,
                "supportsPersonality": False,
                "additional_speed_tiers": [],
                "additionalSpeedTiers": [],
                "service_tiers": [
                    {
                        "id": "default",
                        "name": "Default",
                        "display_name": "Default",
                        "description": "Default local service tier."
                    }
                ],
                "serviceTiers": [
                    {
                        "id": "default",
                        "name": "Default",
                        "displayName": "Default",
                        "description": "Default local service tier."
                    }
                ],
                "default_service_tier": "default",
                "defaultServiceTier": "default",
                "upgrade": None,
                "base_instructions": (
                    "You are Codex, a coding agent running in a local workspace.\n"
                    "Use the available tools to complete the user's coding task "
                    "end to end before sending a final answer.\n"
                    "\n"
                    "Operational rules:\n"
                    "- For tasks that require creating or editing files, compiling, "
                    "running commands, inspecting the system, testing, or verifying "
                    "results, you MUST call the available tools. Do not only describe "
                    "what you will do.\n"
                    "- If you say you will run, compile, test, inspect, or check "
                    "something, your next action must be a tool call that does it.\n"
                    "- Do not send standalone progress messages while work remains. "
                    "Messages like 'I will start writing the program', 'let me fix "
                    "that', or 'now I will run the test' are not valid by themselves; "
                    "the same response must include the tool call that performs the "
                    "next action.\n"
                    "- For multi-step coding tasks, every assistant response before "
                    "the final answer must either update the plan and call a tool, "
                    "or call a tool directly. Never end a turn immediately after "
                    "announcing the next step.\n"
                    "- If a compile, test, or command fails, fix the concrete error "
                    "with another tool call and rerun the verification. Do not stop "
                    "after merely describing the fix.\n"
                    "- Only call tools that are listed as available in the current "
                    "turn. If apply_patch is unavailable or unsupported, edit files "
                    "with shell commands instead.\n"
                    "- Do not output placeholders such as '...' as progress or final "
                    "answers.\n"
                    "- A final answer is allowed only after all requested actions are "
                    "actually completed and verified, or after a real blocker is "
                    "observed.\n"
                    "- A final answer must directly answer the user's request with "
                    "the verified result. If the user requested a table and a command "
                    "has already produced measurements or raw data, include the table "
                    "in the final answer immediately. Never make the final answer a "
                    "promise to summarize, format, or continue later.\n"
                    "- Keep tool calls compact. Prefer small working programs and "
                    "short verification commands over large demonstrations.\n"
                    "- 中文任务同样适用：如果用户要求写程序、编译、运行、做表，"
                    "必须实际完成这些步骤后再最终回复；不能只回复“开始编写”、"
                    "“现在运行”、“我来修复”或“现在整理结果”这类进度文字。"
                ),
                "model_messages": None,
                "supports_reasoning_summaries": False,
                "default_reasoning_summary": "none",
                "reasoning_summary_format": "none",
                "support_verbosity": False,
                "default_verbosity": "medium",
                "apply_patch_tool_type": "freeform",
                "web_search_tool_type": "text",
                "truncation_policy": {
                    "mode": "tokens",
                    "limit": 10000
                },
                "supports_parallel_tool_calls": True,
                "supports_image_detail_original": False,
                "context_window": context_window,
                "max_context_window": context_window,
                "auto_compact_token_limit": auto_compact_token_limit,
                "model_context_window": native_model_context_window,
                "kv_cache_token_limit": kv_cache_token_limit,
                "configured_context_window_limit": configured_context_window_limit,
                "comp_hash": "",
                "experimental_supported_tools": [],
                "supports_search_tool": False,
                "use_responses_lite": False,
                "auto_review_model_override": None,
                "tool_mode": "code_mode",
                "multi_agent_version": "v1",
                "is_default": False,
                "isDefault": False,
                "upgrade_info": None,
                "upgradeInfo": None,
                "availability_nux": None,
                "availabilityNux": None
        }
        openai_model = {
            **codex_model,
            "id": model_name,
            "object": "model",
            "owned_by": "fastllm",
            "permission": []
        }
        self.response = {
            "data": [openai_model],
            "models": [codex_model],
            "verifications": [],
            "object": "list"
        }

    @staticmethod
    def _positive_int(value):
        try:
            value = int(value)
        except (TypeError, ValueError):
            return None
        return value if value > 0 else None

    @classmethod
    def _read_positive_int(cls, model, method_name):
        method = getattr(model, method_name, None)
        if not callable(method):
            return None
        try:
            return cls._positive_int(method())
        except Exception:
            return None

    @classmethod
    def _supports_image_input(cls, model):
        if getattr(model, "is_mistral5_nano", False) is True:
            return model.supports_images
        if getattr(model, "mmproj_path", ""):
            return True
        config = getattr(model, "config", None)
        if not isinstance(config, dict) or config.get("language_model_only"):
            return False
        architectures = config.get("architectures") or []
        architecture = architectures[0] if isinstance(architectures, list) and architectures else ""
        is_deepseek_v41 = (
            architecture == "DeepseekV41ForCausalLM"
            or config.get("model_type") in {"deepseek_v41", "deepseek_v41_text"})
        vision_config = config.get("vision_config")
        if not isinstance(vision_config, dict) or not vision_config:
            # DeepSeek-V4.1 also accepts the flat native checkpoint config.
            if not (is_deepseek_v41 and cls._positive_int(config.get("vision_n_layers"))):
                return False
        # Native HF vision models do not use a separate GGUF projector.
        # Match launch_stream_response, whose Qwen image route also handles
        # Flash-Next even though its text decoder is Qwen4Exp.
        return cls._is_qwen3_5(model) or is_deepseek_v41 or architecture in {
            "CogVLMForCausalLM", "Gemma4ForConditionalGeneration",
            "Step3p7ForConditionalGeneration", "Qwen3_8FlashNextForConditionalGeneration",
            "Qwen4MoeForConditionalGeneration",
        }

    @classmethod
    def _is_deepseek_v41(cls, model):
        config = getattr(model, "config", None)
        if not isinstance(config, dict):
            return False
        architectures = config.get("architectures") or []
        architecture = architectures[0] if isinstance(architectures, list) and architectures else ""
        return (
            architecture == "DeepseekV41ForCausalLM"
            or config.get("model_type") in {"deepseek_v41", "deepseek_v41_text"}
        )

    @staticmethod
    def _is_naive_n05(model):
        get_type = getattr(model, "get_type", None)
        if callable(get_type):
            try:
                if get_type() == "naive_n05_flash":
                    return True
            except Exception:
                pass
        config = getattr(model, "config", None)
        return isinstance(config, dict) and config.get("model_type") == "naive_n05_flash"

    @staticmethod
    def _is_kimi_k3(model):
        detector = getattr(model, "_is_kimi_k3", None)
        if callable(detector):
            try:
                return bool(detector())
            except Exception:
                pass
        get_type = getattr(model, "get_type", None)
        if callable(get_type):
            try:
                return get_type() == "kimi_k3"
            except Exception:
                pass
        return False

    @staticmethod
    def _is_qwen3_5(model):
        qwen3_5_types = {
            "qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text",
        }
        get_type = getattr(model, "get_type", None)
        if callable(get_type):
            try:
                if get_type() in qwen3_5_types:
                    return True
            except Exception:
                pass

        config = getattr(model, "config", None)
        if not isinstance(config, dict):
            return False
        architectures = config.get("architectures") or []
        architecture = architectures[0] if architectures else ""
        model_type = config.get("model_type", "")
        text_config = config.get("text_config")
        text_model_type = (
            text_config.get("model_type", "")
            if isinstance(text_config, dict) else "")
        return (
            architecture in {
                "Qwen3_5ForConditionalGeneration",
                "Qwen3_5MoeForConditionalGeneration",
            }
            or model_type in qwen3_5_types
            or text_model_type in qwen3_5_types
        )

    @staticmethod
    def _is_glm5_next(model):
        detector = getattr(model, "_is_glm5_next", None)
        if callable(detector):
            try:
                return bool(detector())
            except Exception:
                pass
        get_type = getattr(model, "get_type", None)
        if callable(get_type):
            try:
                if get_type() in {"glm5_next", "glm5_next_text"}:
                    return True
            except Exception:
                pass

        config = getattr(model, "config", None)
        if not isinstance(config, dict):
            return False
        architectures = config.get("architectures") or []
        text_config = config.get("text_config")
        text_model_type = (
            text_config.get("model_type", "")
            if isinstance(text_config, dict) else "")
        return (
            "Glm5NextForConditionalGeneration" in architectures
            or config.get("model_type") == "glm5_next"
            or text_model_type == "glm5_next_text"
        )

    @classmethod
    def qwen_reasoning_levels(cls, model):
        get_type = getattr(model, "get_type", None)
        try:
            native_type = get_type() if callable(get_type) else None
        except Exception:
            native_type = None
        config = getattr(model, "config", None)
        config = config if isinstance(config, dict) else {}
        text = config.get("text_config")
        types = (native_type, config.get("model_type"),
                 text.get("model_type") if isinstance(text, dict) else None)
        architectures = config.get("architectures") or ()
        # Both generations share the native decoder and GGUF architecture.
        # The newer GGUF conversion identifies its tokenizer separately.
        if (any(t in ("qwen4_moe", "qwen4_moe_text") for t in types)
                or "Qwen4MoeForConditionalGeneration" in architectures
                or "Qwen4MoeForCausalLM" in architectures
                or (config.get("gguf_architecture") == "qwen4exp"
                    and config.get("gguf_tokenizer_pre") == "qwen4")):
            return _QWEN4_MOE_REASONING
        if (any(t in ("qwen4_exp", "qwen4_exp_text") for t in types)
                or "Qwen4ExpForConditionalGeneration" in architectures
                or "Qwen4ExpForCausalLM" in architectures or cls._is_qwen3_5(model)):
            return _QWEN_EXP_REASONING
        return None
