"""Pixtral image features on the same CUDA device as the Nano session."""
import ctypes as ct

import numpy as np


def encode_images(lib, handle, images, expected_rows):
    """Consume normalized, channel-first images returned by Mistral Common."""
    if not hasattr(lib, "fastllm_nano_encode_image"):
        raise RuntimeError("Nano vision requires a CUDA build with the native Pixtral encoder")
    inputs = []
    total = 0
    for image in images:
        data = np.asarray(image)
        if data.ndim != 3 or data.shape[0] != 3 or any(d % 28 or not 0 < d <= 1540 for d in data.shape[1:]):
            raise ValueError("Expected a normalized Pixtral image aligned to 28 pixels")
        rows = (data.shape[1] // 28) * (data.shape[2] // 28)
        total += rows
        if total > expected_rows:
            raise ValueError("Inconsistent number of image tokens")
        inputs.append((data, rows))
    if not inputs or total != expected_rows:
        raise ValueError("Inconsistent number of image tokens")

    features = ct.c_void_p()
    offset = 0
    for data, rows in inputs:
        pixels = np.ascontiguousarray(data, dtype=np.float32)
        _, height, width = pixels.shape
        if lib.fastllm_nano_encode_image(handle, pixels.ctypes.data, width, height, offset, total,
                                         ct.byref(features)):
            raise RuntimeError(lib.fastllm_nano_error().decode())
        offset += rows
    # Owned by this session until the next image request. _step holds its
    # session lock across both the encoder and the language model prefill.
    return features
