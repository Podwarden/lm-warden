"""A real, tiny HF tokenizer on disk for tests: one token per whitespace word."""

import json
from pathlib import Path


def write_tiny_tokenizer(dir: Path, words: list[str]) -> None:
    """Write a WordLevel ``tokenizer.json`` (whitespace pre-tokenizer, ``[UNK]``) into ``dir``.

    ``AutoTokenizer.from_pretrained(dir)`` then counts the number of whitespace words.
    """
    from tokenizers import Tokenizer, models, pre_tokenizers

    dir.mkdir(parents=True, exist_ok=True)
    vocab = {w: i for i, w in enumerate(["[UNK]", *words])}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tk.save(str(dir / "tokenizer.json"))
    (dir / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "[UNK]"})
    )
