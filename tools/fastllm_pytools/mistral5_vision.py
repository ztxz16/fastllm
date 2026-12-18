"""Optional BF16 Pixtral tower for the original Nano consolidated shards."""

from contextlib import ExitStack

import torch
import torch.nn.functional as F
from safetensors import safe_open


class Vision:
    def __init__(self, path, device):
        self.device = torch.device("cuda", device)
        self.weights = {}
        with ExitStack() as stack:
            for file in sorted(path.glob("consolidated-*.safetensors")):
                shard = stack.enter_context(safe_open(file, framework="pt", device="cpu"))
                for name in shard.keys():
                    if name.startswith(("vision_encoder.", "pre_mm_projector_norm.",
                                        "patch_merger.", "vision_language_adapter.")):
                        self.weights[name.removesuffix(".weight")] = shard.get_tensor(name).to(self.device)

    def _encode(self, image):
        weights = self.weights
        prefix = "vision_encoder."
        x = torch.as_tensor(image, dtype=torch.bfloat16, device=self.device)
        if x.ndim != 3 or x.shape[0] != 3 or any(n % 28 or not 0 < n <= 1540 for n in x.shape[1:]):
            raise ValueError("Expected a normalized Pixtral image aligned to 28 pixels")
        x = F.conv2d(x[None], weights[prefix + "patch_conv"], stride=14)
        h, w = x.shape[-2:]

        def norm(t, key):
            return F.rms_norm(t, (2048,), weights[key], 1e-5)

        x = norm(x.flatten(2).transpose(1, 2).squeeze(0), prefix + "ln_pre")
        freq = 10000.0 ** (-torch.arange(0, 128, 2, device=x.device, dtype=torch.float32) / 128)
        row, col = torch.meshgrid(torch.arange(h, device=x.device), torch.arange(w, device=x.device),
                                  indexing="ij")
        angle = torch.cat((row[..., None] * freq[::2], col[..., None] * freq[1::2]), -1)
        phase = torch.polar(torch.ones_like(angle), angle).reshape(h * w, 1, 64)

        def rotate(t):
            z = torch.view_as_complex(t.float().reshape(h * w, 16, 64, 2))
            return torch.view_as_real(z * phase).flatten(-2).to(t.dtype).transpose(0, 1)

        for i in range(30):
            base = f"{prefix}transformer.layers.{i}."
            a, f = base + "attention.", base + "feed_forward."
            y = norm(x, base + "attention_norm")
            q, k = (rotate(F.linear(y, weights[a + j])) for j in ("wq", "wk"))
            v = F.linear(y, weights[a + "wv"]).view(-1, 16, 128).transpose(0, 1)
            # Keep the batch dimension so SDPA can use memory-efficient attention.
            y = F.scaled_dot_product_attention(q[None], k[None], v[None])
            x = x + F.linear(y[0].transpose(0, 1).reshape(-1, 2048), weights[a + "wo"])
            y = norm(x, base + "ffn_norm")
            y = F.silu(F.linear(y, weights[f + "w1"])) * F.linear(y, weights[f + "w3"])
            x = x + F.linear(y, weights[f + "w2"])
        x = norm(x, "pre_mm_projector_norm").reshape(h // 2, 2, w // 2, 2, 2048)
        x = x.permute(0, 2, 4, 1, 3).reshape(-1, 8192)
        x = F.linear(x, weights["patch_merger.merging_layer"])
        x = F.gelu(F.linear(x, weights["vision_language_adapter.w_in"]), approximate="tanh")
        return F.linear(x, weights["vision_language_adapter.w_out"])

    @torch.inference_mode()
    def __call__(self, images):
        result = torch.cat([self._encode(image) for image in images]).contiguous()
        # The native model owns a non-blocking stream, independent of PyTorch.
        torch.cuda.current_stream(self.device).synchronize()
        return result
