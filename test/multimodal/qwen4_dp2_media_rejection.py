"""Check a running Qwen4 DP2 server's image rejection and subsequent text request."""
import argparse
import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def check(base_url):
    with urlopen(base_url + "/models", timeout=10) as response:
        model = json.load(response)["data"][0]["id"]

    def chat(content):
        body = dict(model=model, messages=[dict(role="user", content=content)],
                    temperature=0, max_tokens=16, enable_thinking=False)
        request = Request(base_url + "/chat/completions", json.dumps(body).encode(),
                          {"Content-Type": "application/json"})
        with urlopen(request, timeout=60) as response:
            return json.load(response)

    png = ("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8"
           "/x8AAwMCAO+jRZkAAAAASUVORK5CYII=")
    try:
        chat([dict(type="text", text="Describe this pixel."),
              dict(type="image_url", image_url=dict(url="data:image/png;base64," + png))])
    except HTTPError as error:
        detail = json.load(error)
        assert error.code == 400 and "Qwen4 attention DP2 supports text-only requests" in str(detail), detail
    else:
        raise AssertionError("DP2 accepted an image")
    result = chat("Reply with just the number 42.")
    assert result["choices"][0]["message"]["content"].strip() and result["usage"]["completion_tokens"] > 0, result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url", help="OpenAI-compatible URL ending in /v1")
    check(parser.parse_args().base_url.rstrip("/"))
