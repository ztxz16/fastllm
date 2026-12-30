"""Incremental recipient framing for Muse Glimmer's ATEM messages."""
MESSAGE = "<|message|>"
START = "<|start|>assistant"
TOOL = START + " to="
END = ("<|eom|>", "<|eot|>", "<|end_of_text|>")


def consume(delta, state):
    """Yield complete parts while retaining a split header or delimiter."""
    text = state.pop("buffer", "") + delta
    state["buffer"] = ""
    while text:
        phase = state.get("phase", "header")
        if phase == "header":
            header, sep, body = text.partition(MESSAGE)
            if not sep:
                # A prompt prefilled through the user header starts in plain text.
                prefix = text.lstrip()
                if (not prefix or START.startswith(prefix) or prefix.startswith(START)
                        or "to=".startswith(prefix) or prefix.startswith("to=")
                        or MESSAGE.startswith(prefix)):
                    state["buffer"] = text
                    return
                state["phase"] = "content"
                continue
            recipient = header.strip().removeprefix(START).strip().removeprefix("to=")
            # Muse 1.5 may send a visible progress update before a tool call.
            if recipient in ("", "user", "commentary"):
                state["phase"] = "content"
            elif recipient == "self":
                state["phase"] = "reasoning"
            else:
                state["phase"] = "tool"
                # Keep the recipient for the tool parser. A literal ATEM
                # example addressed to the user must remain ordinary text.
                yield "tool", TOOL + recipient + MESSAGE
            text = body
            continue

        pos = text.find("<")
        if pos < 0:
            yield phase, text
            return
        if pos:
            yield phase, text[:pos]
        text = text[pos:]
        end = next((tag for tag in END if text.startswith(tag)), None)
        if end:
            state["phase"] = "header"
            text = text[len(end):]
        elif any(tag.startswith(text) for tag in END):
            state["buffer"] = text
            return
        else:
            yield phase, "<"
            text = text[1:]
