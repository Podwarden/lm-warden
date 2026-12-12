from types import SimpleNamespace
from unittest.mock import MagicMock, patch


def _row(hf_repo: str, mid: str = "m1") -> SimpleNamespace:
    return SimpleNamespace(id=mid, hf_repo=hf_repo)


async def test_tokenizer_cache_returns_cached_instance():
    from app.proxy.tokenizers import TokenizerCache

    fake_tok = MagicMock()
    fake_tok.encode = lambda s: list(s.encode())
    with patch("transformers.AutoTokenizer.from_pretrained", return_value=fake_tok) as load:
        cache = TokenizerCache()
        await cache.count(_row("Qwen/Qwen3.5-9B"), "a")
        await cache.count(_row("Qwen/Qwen3.5-9B"), "b")
    assert load.call_count == 1
    args, kwargs = load.call_args
    assert args == ("Qwen/Qwen3.5-9B",)
    assert kwargs["trust_remote_code"] is False
    assert kwargs["local_files_only"] is True
    assert kwargs["revision"] == "main"


async def test_count_tokens_uses_repo_tokenizer():
    from app.proxy.tokenizers import TokenizerCache

    fake_tok = MagicMock()
    fake_tok.encode = lambda s: list(s)
    with patch("transformers.AutoTokenizer.from_pretrained", return_value=fake_tok):
        cache = TokenizerCache()
        n = await cache.count(_row("Qwen/Qwen3.5-9B"), "hello")
    assert n == 5
    assert cache.status("m1").mode == "tokenizer"


async def test_count_handles_empty_string():
    from app.proxy.tokenizers import TokenizerCache

    fake_tok = MagicMock()
    fake_tok.encode = lambda s: []
    with patch("transformers.AutoTokenizer.from_pretrained", return_value=fake_tok):
        cache = TokenizerCache()
        assert await cache.count(_row("Qwen/x"), "") == 0


async def test_the_cache_key_is_the_tokenizer_source_alone():
    """#264 — the key was ``(hf_repo, trust_remote_code)`` while the flag could
    vary. It no longer can (the cache never trusts remote code), so a second
    key component would only ever leave an unreachable slot behind. #369: the key
    is the counting source (kind, ref, revision), shared by models that use it."""
    from app.proxy.tokenizers import TokenizerCache

    fake = MagicMock()
    with patch("transformers.AutoTokenizer.from_pretrained", return_value=fake) as load:
        cache = TokenizerCache()
        await cache.count(_row("some/model", "a"), "x")
        await cache.count(_row("some/model", "b"), "x")

    assert load.call_count == 1
    assert list(cache._cache) == ["repo:some/model@main"]
