"""Compare two live DeepSeek V4.1 endpoints using ordered, cache-sensitive image inputs."""

import argparse
import base64
import io
import json
import urllib.request

from PIL import Image


def image(color):
    encoded = io.BytesIO()
    Image.new("RGB", (42, 42), color).save(encoded, format="PNG")
    return {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64," + base64.b64encode(encoded.getvalue()).decode()},
    }


def invoke(url, model, content):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 5,
        "temperature": 0,
        "enable_thinking": False,
    }
    request = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=1200) as response:
        obj = json.load(response)
    choice = obj["choices"][0]
    message = dict(choice["message"])
    # The Python API can serialize unset optional fields as null.
    for key in ("reasoning_content", "tool_calls"):
        if message.get(key) is None:
            message.pop(key, None)
    return {
        "message": message,
        "finish": choice["finish_reason"],
        "prompt": obj["usage"]["prompt_tokens"],
        "generated": obj["usage"]["completion_tokens"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reference")
    p.add_argument("candidate")
    p.add_argument("--model", default="vision")
    p.add_argument("--colors", action="store_true", help="Check answers against the original vision weights")
    args = p.parse_args()
    color = {"type": "text", "text": "Name the main color. Answer in one word."}
    blue, red = image("blue"), image("red")
    for i, content in enumerate(
        [
            "What is 2 + 2?",
            [red, color],
            [blue, color],
            [blue, {"type": "text", "text": "Describe these images."}, red],
        ]
    ):
        a, b = (invoke(url, args.model, content) for url in (args.reference, args.candidate))
        assert a == b, (i, a, b)
        if args.colors and i in (1, 2):
            assert b["message"]["content"].strip().lower() == ("red" if i == 1 else "blue")
        print(json.dumps({"case": i, **b}, ensure_ascii=False), flush=True)
