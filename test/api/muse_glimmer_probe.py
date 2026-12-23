"""Live Muse Glimmer checks against an OpenAI-compatible FastLLM server."""
import argparse
import base64
import io
import json
import subprocess
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def image(color):
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (224, 224), color).save(buf, "PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": url}}


def blue_video():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "blue.mp4"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                        "color=c=blue:s=640x360:r=8:d=2", "-c:v", "mpeg4", str(path)], check=True)
        url = "data:video/mp4;base64," + base64.b64encode(path.read_bytes()).decode()
    return {"type": "video_url", "video_url": {"url": url}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="muse")
    parser.add_argument("--vision", action="store_true")
    parser.add_argument("--video", action="store_true", help="Check mixed MP4 and image inputs using FFmpeg")
    parser.add_argument("--long", action="store_true", help="Require a 131072-token context")
    args = parser.parse_args()

    def request(content, stream=False, **options):
        body = dict(model=args.model, messages=[dict(role="user", content=content)],
                    max_tokens=options.pop("max_tokens", 320), temperature=0, stream=stream, **options)
        req = urllib.request.Request(args.url.rstrip("/") + "/chat/completions",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        answer, reasoning, calls, finish = [], [], [], None
        with urllib.request.urlopen(req, timeout=900) as response:
            if stream:
                chunks = (json.loads(line[6:]) for line in response if line.startswith(b"data: ")
                          and line.strip() != b"data: [DONE]")
            else:
                chunks = [json.load(response)]
            for chunk in chunks:
                if "error" in chunk:
                    raise RuntimeError(chunk["error"])
                for choice in chunk["choices"]:
                    msg = choice["delta" if stream else "message"]
                    answer.append(msg.get("content") or "")
                    reasoning.append(msg.get("reasoning_content") or "")
                    calls.extend(msg.get("tool_calls") or [])
                    finish = choice.get("finish_reason") or finish
        text = "".join(answer).strip()
        assert finish == ("tool_calls" if calls else "stop"), (text, finish)
        assert "<|message|>" not in text and "<|eom|>" not in text, text
        return text, "".join(reasoning), calls

    def arithmetic(i):
        text, reasoning, _ = request(f"What is {i}+10? Reply with just the number.", reasoning_effort="none")
        assert text == str(i + 10) and not reasoning, text

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(arithmetic, range(4)))
    print("Four concurrent direct answers passed")

    tools = [dict(type="function", function=dict(name="get_weather", description="Read current weather.",
             parameters=dict(type="object", properties={"city": {"type": "string"}}, required=["city"])))]
    for stream in (False, True):
        text, reasoning, _ = request("What is 2+2? Reply with just the number.", stream, reasoning_effort="high")
        assert text == "4" and reasoning, text
        _, _, calls = request("Use get_weather to check the weather in Paris.", stream, tools=tools)
        assert len(calls) == 1 and calls[0]["function"]["name"] == "get_weather", calls
        assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Paris"}, calls
        if args.vision:
            colors = ("blue", "red") if stream else ("red", "blue")
            parts = [image(c) for c in colors]
            parts.append(dict(type="text", text="List the dominant colors in order. Only the two colors, comma-separated."))
            text, _, _ = request(parts, stream, reasoning_effort="none")
            text = text.lower()
            assert all(c in text for c in colors) and text.index(colors[0]) < text.index(colors[1]), text
        print(f"Chat and tool checks passed, stream={stream}, vision={args.vision}")

    if args.video:
        parts = [blue_video(), image("red"),
                 dict(type="text", text="List the dominant color in each of the two inputs in order. "
                                        "Give just the two colors separated by a comma.")]
        text, _, _ = request(parts, reasoning_effort="none")
        text = text.lower()
        assert "blue" in text and "red" in text and text.index("blue") < text.index("red"), text
        print("Mixed video and image check passed")

    for repeats in ([1540, 65460] if args.long else [1540]):
        q = ("Memorize this unique code: JADE-4287. You must recall it later.\n" +
             " apple banana" * repeats +
             "\nWhat is the unique code given at the beginning? Reply with only the code.")
        text, _, _ = request(q, reasoning_effort="none", max_tokens=32)
        assert "JADE-4287" in text, text
        print(f"Retrieval passed across {repeats * 2} filler tokens")


if __name__ == "__main__":
    main()
