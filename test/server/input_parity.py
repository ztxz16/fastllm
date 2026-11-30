"""Offline golden check. Run with native_serving_inputs and a checkpoint directory."""

import base64
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image
from transformers import AutoTokenizer


def native(binary, checkpoint, inputs):
    result = subprocess.run(
        [binary, checkpoint],
        input="".join(json.dumps(x) + "\n" for x in inputs),
        text=True,
        capture_output=True,
        check=True,
    )
    return [json.loads(x) for x in result.stdout.splitlines() if x.startswith("{")]


def main():
    binary, checkpoint = sys.argv[1:3]
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=False)
    cases = ["", "Paris 🇫🇷 中文   12345\n\n", " A  B\t trie's", "e\u0301+é<|im_end|>", "汉字 🦊" * 512]
    cases += [
        dict(
            messages=[dict(role="user", content="hello 中文")], add_generation_prompt=True, enable_thinking=b
        )
        for b in [False, True]
    ]
    cases.append(
        dict(
            messages=[
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "2+2?"},
                {"role": "assistant", "content": "4"},
                {"role": "user", "content": "Why?"},
            ],
            add_generation_prompt=True,
            enable_thinking=False,
        )
    )
    # Interleave forks and exact replays, including changes inside Unicode and added tokens.
    specials = tokenizer.all_special_tokens
    if specials:
        shared = ("前缀 e\u0301" + specials[0]) * 32
        cases.extend(shared + suffix for suffix in [
            " a", " z", " a" + specials[-1], " z", " a" + specials[-1] + "中文",
            " a" + specials[-1][:-1], "", " a",
        ])
    config = json.loads((Path(checkpoint) / "config.json").read_text())
    text_count = len(cases)
    images = []
    if config.get("model_type") == "deepseek_v41":
        import numpy as np

        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "fastllm_pytools"))
        import deepseek_v41_multimodal as vision

        for w, h in [(42, 42), (33, 67), (345, 119)]:
            rgb = np.random.default_rng(w).integers(0, 256, size=(h, w, 3), dtype=np.uint8)
            im = Image.fromarray(rgb)
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            images.append(im)
            case = {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
                        },
                    },
                    {"type": "text", "text": "Describe the image."},
                ],
            }
            cases.append(dict(messages=[case], add_generation_prompt=True, enable_thinking=False))
    rows = native(binary, checkpoint, cases)
    assert len(rows) == len(cases)
    for i, (case, row) in enumerate(zip(cases, rows)):
        prompt = (
            case
            if isinstance(case, str)
            else tokenizer.apply_chat_template(
                case["messages"], tokenize=False, **{k: v for k, v in case.items() if k != "messages"}
            )
        )
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        assert row["prompt"] == prompt, (i, repr(row["prompt"]), repr(prompt))
        assert row["raw"] == tokenizer.decode(ids, skip_special_tokens=False), i
        if i >= text_count:
            expected = vision.expand_image_placeholders(
                ids, [images[i - text_count]], vision.get_deepseek_v41_vision_config(config)
            )
            ids = expected["input_ids"]
            assert row["image_grid"] == expected["image_grid"].ravel().tolist(), i
            digest = hashlib.sha256(expected["image_patches"][0].tobytes()).digest()
            assert row["image_hashes"] == np.frombuffer(digest, dtype=np.int32).tolist(), (
                "normalized image patch SHA-256",
                i,
            )
        assert row["ids"] == ids, ("token ids", i)
    print(f"{len(cases)} prompt, token and detokenization checks; {len(images)} pixel tensor hashes matched")


if __name__ == "__main__":
    main()
