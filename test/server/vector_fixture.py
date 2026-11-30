"""Create a deterministic, offline XLM-R classification checkpoint for serving tests."""

import json
import sys
from pathlib import Path
import torch
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
from transformers import (
    BertConfig,
    BertModel,
    PreTrainedTokenizerFast,
    XLMRobertaConfig,
    XLMRobertaForSequenceClassification,
)

path = Path(sys.argv[1])
vocab = "<s> <pad> </s> <unk> <mask> the cat dog red blue small animal green what is a ? 中 文 ##s".split()
ids = {word: i for i, word in enumerate(vocab)}
backend = Tokenizer(models.WordPiece(ids, unk_token="<unk>"))
backend.normalizer = normalizers.BertNormalizer(lowercase=True)
backend.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
backend.post_processor = processors.RobertaProcessing(("</s>", 2), ("<s>", 0))
tok = PreTrainedTokenizerFast(
    tokenizer_object=backend,
    cls_token="<s>",
    sep_token="</s>",
    unk_token="<unk>",
    pad_token="<pad>",
    model_max_length=126,
)
tok.save_pretrained(path)
config = path / "tokenizer_config.json"
values = json.loads(config.read_text())
values["tokenizer_class"] = "PreTrainedTokenizerFast"
config.write_text(json.dumps(values))
torch.manual_seed(123)
cfg = XLMRobertaConfig(
    vocab_size=len(tok),
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    max_position_embeddings=128,
    type_vocab_size=1,
    num_labels=1,
)
if "--bert" in sys.argv:
    config = BertConfig(
        vocab_size=len(tok),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=128,
    )
    BertModel(config).eval().save_pretrained(path)
else:
    XLMRobertaForSequenceClassification(cfg).eval().save_pretrained(path)
