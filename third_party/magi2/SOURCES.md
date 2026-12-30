# MAGI-2

The MAGI-2 inference sources and tests are adapted from FastMAGI2 revision
`bc9a5c0`. The model and upstream attributions are retained in LICENSE,
NOTICE and THIRD_PARTY_LICENSES.md. FastLLM provides the FlashInfer headers,
Unicode tables, json11, cpp-httplib and the native media build. The optional
quantized sparse attention follows SageAttention2. No model weights are shipped.

The optional sparse quantized attention kernel follows the SageAttention2
algorithm by the SageAttention team (Apache-2.0).
https://github.com/thu-ml/SageAttention

MAGI-2 was developed by SandAI. Text formatting, decoder constants and model
architecture follow SandAI-org/MAGI-2 at bb7cae9e. See this directory for
the model agreement, notices and acknowledgments. This source tree does not
contain any model weights. The NVFP4 conversion is by mesmertech.
