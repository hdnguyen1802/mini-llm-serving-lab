"""Load the tokenizer that matches a pretrained model."""

from os import PathLike
from pathlib import Path

from transformers import AutoTokenizer, PreTrainedTokenizerBase, PreTrainedTokenizerFast


def load_tokenizer(
    model: str | PathLike[str],
    *,
    tokenizer_path: str | PathLike[str] | None = None,
) -> PreTrainedTokenizerBase:
    """Load a tokenizer from a Hugging Face model ID, local folder, or local file.

    Use the file's parent folder to find the tokenizer and its configuration.
    Supply tokenizer_path when the tokenizer has a separate location.
    """
    source = model if tokenizer_path is None else tokenizer_path
    path = Path(source).expanduser()
    if path.is_file():
        path = path.parent

    if path.is_dir():
        tokenizer_json = path / "tokenizer.json"
        has_config = (path / "tokenizer_config.json").is_file() or (
            path / "config.json"
        ).is_file()
        if tokenizer_json.is_file() and not has_config:
            return PreTrainedTokenizerFast(tokenizer_file=str(tokenizer_json))

        return AutoTokenizer.from_pretrained(path, local_files_only=True)

    if (
        not isinstance(source, str)
        or path.anchor
        or source.startswith(("./", "../", "~"))
        or "\\" in source
    ):
        raise FileNotFoundError(f"Tokenizer source does not exist: {path}")

    return AutoTokenizer.from_pretrained(source)


def encode_prompt(
    prompt: str,
    tokenizer: PreTrainedTokenizerBase,
    *,
    add_special_tokens: bool = True,
) -> list[int]:
    """Convert prompt text to token IDs for the model."""
    return tokenizer.encode(prompt, add_special_tokens=add_special_tokens)


def decode_tokens(
    token_ids: list[int],
    tokenizer: PreTrainedTokenizerBase,
    *,
    skip_special_tokens: bool = True,
) -> str:
    """Convert generated token IDs to text."""
    return tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)
