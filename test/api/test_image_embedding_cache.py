import argparse
import copy
import contextlib
import io
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "tools")))
from fastllm_pytools.qwen35_multimodal_native import (
    _load_video_frames_from_path,
    build_qwen35_multimodal_payload,
)
from fastllm_pytools.util import (
    apply_image_embedding_cache_env,
    apply_vision_device_env,
    make_normal_parser,
)


class ImageEmbeddingCacheTest(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"FASTLLM_IMAGE_EMBEDDING_CACHE_BYTES": str(512 << 20)})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.inputs = {
            "image_arrays": [np.arange(48, dtype=np.uint8).reshape(4, 4, 3)],
            "image_grid_thw": np.array([[1, 2, 2]], dtype=np.int32),
            "multimodal_config": {"merge_size": 2, "image_mean": [0.5] * 3},
        }
        self.config = {"image_token_id": 1, "video_token_id": 2,
                       "vision_start_token_id": 3, "vision_end_token_id": 4}

    def payload(self, inputs):
        config, data = build_qwen35_multimodal_payload(inputs, None, self.config)
        tensors = {}
        end = 0
        for item in config["tensors"]:
            self.assertEqual(item["offset_bytes"], end)
            end += item["nbytes"]
            tensor = np.frombuffer(data[item["offset_bytes"]:end], dtype=item["dtype"]).reshape(item["shape"])
            tensors.setdefault(item["name"], []).append(tensor)
        self.assertEqual(end, len(data))
        return tensors

    def key(self, inputs):
        return self.payload(inputs)["image_cache_keys"][0].tobytes()

    def test_same_pixels_stable_and_payload_unchanged(self):
        self.assertEqual(self.key(self.inputs), self.key(copy.deepcopy(self.inputs)))
        self.assertEqual(len(self.key(self.inputs)), 32)
        tensors = self.payload(self.inputs)
        np.testing.assert_array_equal(tensors["image_frames"][0], self.inputs["image_arrays"][0])
        self.assertEqual(tensors["image_frames"][0].dtype, np.float32)

    def test_content_shape_grid_and_processing_change_identity(self):
        baseline = self.key(self.inputs)
        changed = copy.deepcopy(self.inputs)
        changed["image_arrays"][0][0, 0, 0] += 1
        self.assertNotEqual(baseline, self.key(changed))
        changed = copy.deepcopy(self.inputs)
        changed["image_arrays"][0] = changed["image_arrays"][0].reshape(2, 8, 3)
        self.assertNotEqual(baseline, self.key(changed))
        changed = copy.deepcopy(self.inputs)
        changed["image_grid_thw"][0] = [1, 1, 4]
        self.assertNotEqual(baseline, self.key(changed))
        changed = copy.deepcopy(self.inputs)
        changed["multimodal_config"]["image_mean"][0] = 0.25
        self.assertNotEqual(baseline, self.key(changed))

    def test_equivalent_layout_and_processor_order_keep_identity(self):
        inputs = copy.deepcopy(self.inputs)
        inputs["image_arrays"][0] = np.asfortranarray(
            inputs["image_arrays"][0], dtype=np.float32
        )
        inputs["multimodal_config"] = dict(
            reversed(list(inputs["multimodal_config"].items()))
        )
        self.assertEqual(self.key(self.inputs), self.key(inputs))

    def test_each_image_has_independent_key_and_order(self):
        a = self.inputs["image_arrays"][0]
        b = a + 1
        inputs = copy.deepcopy(self.inputs)
        inputs["image_arrays"] = [a, b, a]
        inputs["image_grid_thw"] = np.repeat(inputs["image_grid_thw"], 3, axis=0)
        keys = self.payload(inputs)["image_cache_keys"][0]
        np.testing.assert_array_equal(keys[0], keys[2])
        self.assertNotEqual(keys[0].tobytes(), keys[1].tobytes())
        self.assertEqual(keys[0].tobytes(), self.key(self.inputs))

    def test_qwen4_prefix_identity_without_embedding_cache(self):
        self.config["model_type"] = "qwen4_moe"
        self.inputs["media_literal_positions"] = [2, 7]
        with patch.dict(os.environ, {"FASTLLM_IMAGE_EMBEDDING_CACHE_BYTES": "0",
                                     "FASTLLM_PREFIX_CACHE": "true"}):
            tensors = self.payload(self.inputs)
            self.assertIn("image_cache_keys", tensors)
            np.testing.assert_array_equal(tensors["media_literal_positions"][0], [[2], [7]])

    def test_disabled_does_not_hash_or_send_keys(self):
        with patch.dict(os.environ, {"FASTLLM_IMAGE_EMBEDDING_CACHE_BYTES": "0"}), patch(
            "fastllm_pytools.qwen35_multimodal_native.hashlib.sha256",
            side_effect=AssertionError("disabled cache must not hash"),
        ):
            self.assertNotIn("image_cache_keys", self.payload(self.inputs))

    @unittest.skipUnless(os.name == "posix", "FFmpeg fork behavior is POSIX-specific")
    def test_video_reader_avoids_forcing_fork_and_respects_override(self):
        flag = "IMAGEIO_FFMPEG_NO_PREVENT_SIGINT"
        settings = []
        reader = MagicMock()
        reader.get_meta_data.return_value = {"fps": 2}
        reader.__iter__.return_value = [np.zeros((4, 4, 3), dtype=np.uint8)]

        def open_reader(path):
            settings.append(os.environ.get(flag))
            return reader

        imageio = MagicMock()
        imageio.v2.get_reader.side_effect = open_reader
        with patch.dict(sys.modules, {"imageio": imageio, "imageio.v2": imageio.v2}):
            os.environ.pop(flag, None)
            _load_video_frames_from_path("test.mp4")
            os.environ[flag] = "0"
            _load_video_frames_from_path("test.mp4")
        self.assertEqual(settings, ["1", "0"])

    def test_video_keys_track_sampled_frame_order_independently(self):
        clip = np.arange(192, dtype=np.uint8).reshape(4, 4, 4, 3)
        inputs = {
            "video_arrays": [clip, clip[::-1], clip.copy()],
            "video_grid_thw": np.array([[2, 2, 2]] * 3, dtype=np.int32),
        }
        tensors = self.payload(inputs)
        self.assertNotIn("image_cache_keys", tensors)
        keys = tensors["video_cache_keys"][0]
        self.assertEqual(keys.shape, (3, 8))
        self.assertFalse(np.array_equal(keys[0], keys[1]))
        np.testing.assert_array_equal(keys[0], keys[2])
        with patch.dict(os.environ, {"FASTLLM_IMAGE_EMBEDDING_CACHE_BYTES": "0"}):
            self.assertNotIn("video_cache_keys", self.payload(inputs))

    def test_text_only_does_not_hash_or_send_keys(self):
        with patch(
            "fastllm_pytools.qwen35_multimodal_native.hashlib.sha256",
            side_effect=AssertionError("text-only requests must not hash images"),
        ):
            self.assertNotIn("image_cache_keys", self.payload({}))

    def test_cli_capacity_and_environment(self):
        parser = make_normal_parser("test")
        self.assertIsNone(parser.parse_args([]).image_embedding_cache)
        apply_image_embedding_cache_env(parser.parse_args([]))
        self.assertEqual(os.environ["FASTLLM_IMAGE_EMBEDDING_CACHE_BYTES"], str(512 << 20))
        for option in ("--image-embedding-cache", "--image_embedding_cache"):
            args = parser.parse_args([option, "1g"])
            apply_image_embedding_cache_env(args)
            self.assertEqual(os.environ["FASTLLM_IMAGE_EMBEDDING_CACHE_BYTES"], str(1 << 30))
        apply_image_embedding_cache_env(argparse.Namespace(image_embedding_cache=0))
        self.assertEqual(os.environ["FASTLLM_IMAGE_EMBEDDING_CACHE_BYTES"], "0")

    def test_cli_vision_device_and_environment(self):
        parser = make_normal_parser("test")
        self.assertIsNone(parser.parse_args([]).vision_device)
        with patch.dict(os.environ, {"FASTLLM_QWEN35_VISION_DEVICE": "cpu"}):
            apply_vision_device_env(parser.parse_args([]))
            self.assertEqual(os.environ["FASTLLM_QWEN35_VISION_DEVICE"], "cpu")
            apply_vision_device_env(parser.parse_args(["--vision_device", "auto"]))
            self.assertEqual(os.environ["FASTLLM_QWEN35_VISION_DEVICE"], "auto")
        for option in ("--vision_device", "--vision-device"):
            args = parser.parse_args([option, "cpu"])
            self.assertEqual(args.vision_device, "cpu")
            apply_vision_device_env(args)
            self.assertEqual(os.environ["FASTLLM_QWEN35_VISION_DEVICE"], "cpu")
        apply_vision_device_env(argparse.Namespace(vision_device="cuda:1"))
        self.assertEqual(os.environ["FASTLLM_QWEN35_VISION_DEVICE"], "cuda:1")
        apply_vision_device_env(argparse.Namespace(vision_device="  "))
        self.assertEqual(os.environ["FASTLLM_QWEN35_VISION_DEVICE"], "auto")

    def test_vision_device_validation(self):
        parser = make_normal_parser("test")
        for value in ("gpu", "cuda:", "cuda:-1", "cuda:abc", "cuda:1,2", "cuda:2147483648"):
            with self.subTest(value=value), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parser.parse_args(["--vision_device", value])
                with patch.dict(os.environ, {"FASTLLM_QWEN35_VISION_DEVICE": value}):
                    with self.assertRaises(argparse.ArgumentTypeError):
                        apply_vision_device_env(parser.parse_args([]))
        apply_vision_device_env(argparse.Namespace(vision_device=" CUDA:01 "))
        self.assertEqual(os.environ["FASTLLM_QWEN35_VISION_DEVICE"], "cuda:1")


if __name__ == "__main__":
    unittest.main()
