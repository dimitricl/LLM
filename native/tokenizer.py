"""Standard-library port of the TinyLLM v8 tokenizer (same ids as `tokenizers`)."""

from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

# Classes of the split pattern, applied to a string holding one class per character.
_SPLIT = re.compile(r"(S*L+O*|S*N+O*|S*O+)")
_SPACE_MARKER = "Ġ"


def _byte_alphabet() -> list[str]:
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    chars, extra = [], 0
    for value in range(256):
        if value in printable:
            chars.append(chr(value))
        else:
            chars.append(chr(256 + extra))
            extra += 1
    return chars


_BYTE_CHARS = _byte_alphabet()
_CHAR_BYTES = {c: i for i, c in enumerate(_BYTE_CHARS)}


def _char_class(char: str) -> str:
    category = unicodedata.category(char)[0]
    if category in "LN":
        return category
    # Unicode White_Space: str.isspace() also accepts the U+001C..U+001F separators.
    return "S" if char.isspace() and not "\x1c" <= char <= "\x1f" else "O"


def _alternation(tokens) -> re.Pattern:
    return re.compile("(" + "|".join(map(re.escape, sorted(tokens, key=len, reverse=True))) + ")")


class Tokenizer:
    def __init__(self, path: str | Path) -> None:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.vocab: dict[str, int] = data["model"]["vocab"]
        self.ranks = {}
        for rank, merge in enumerate(data["model"]["merges"]):
            pair = merge.split(" ") if isinstance(merge, str) else merge
            self.ranks[tuple(pair)] = rank
        raw, normalized = {}, {}
        for token in data["added_tokens"]:
            self.vocab[token["content"]] = token["id"]
            (normalized if token["normalized"] else raw)[token["content"]] = token["id"]
        self.raw_added, self.normalized_added = raw, normalized
        self.raw_pattern = _alternation(raw)
        self.normalized_pattern = _alternation(normalized)
        self.tokens = [""] * len(self.vocab)
        for token, index in self.vocab.items():
            self.tokens[index] = token
        self.eos_id = self.vocab[""]
        self.pad_id = self.vocab["<|pad|>"]
        self.user_id = self.vocab["<|user|>"]
        self.assistant_id = self.vocab["<|assistant|>"]
        self.special_ids = {self.eos_id, self.pad_id, self.user_id, self.assistant_id}
        self._bpe = lru_cache(maxsize=4096)(self._merge)

    def _merge(self, piece: str) -> tuple[int, ...]:
        parts = [_BYTE_CHARS[b] for b in piece.encode("utf-8", errors="replace")]
        while len(parts) > 1:
            best, at = None, 0
            for i in range(len(parts) - 1):
                rank = self.ranks.get((parts[i], parts[i + 1]))
                if rank is not None and (best is None or rank < best):
                    best, at = rank, i
            if best is None:
                break
            parts[at : at + 2] = [parts[at] + parts[at + 1]]
        return tuple(self.vocab[p] for p in parts if p in self.vocab)

    def _encode_plain(self, text: str, ids: list[int]) -> None:
        text = unicodedata.normalize("NFC", text)
        for index, chunk in enumerate(self.normalized_pattern.split(text)):
            if index % 2:
                ids.append(self.normalized_added[chunk])
                continue
            classes = "".join(map(_char_class, chunk))
            last = 0
            for match in _SPLIT.finditer(classes):
                if match.start() > last:
                    ids.extend(self._bpe(chunk[last : match.start()]))
                ids.extend(self._bpe(chunk[match.start() : match.end()]))
                last = match.end()
            if last < len(chunk):
                ids.extend(self._bpe(chunk[last:]))

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for index, chunk in enumerate(self.raw_pattern.split(text)):
            if index % 2:
                ids.append(self.raw_added[chunk])
            elif chunk:
                self._encode_plain(chunk, ids)
        for _ in range(8):
            fixed = self._fix_space_tokens(ids)
            if fixed == ids:
                break
            ids = fixed
        return ids

    def _fix_space_tokens(self, ids: list[int]) -> list[int]:
        """Rewrite [Ġ, token] pairs so no standalone space token is emitted."""
        space = self.vocab.get(_SPACE_MARKER)
        output: list[int] = []
        index = 0
        while index < len(ids):
            if ids[index] == space and index + 1 < len(ids) and ids[index + 1] not in self.special_ids:
                token = self.tokens[ids[index + 1]]
                combined = self.vocab.get(_SPACE_MARKER + token[:1]) if token else None
                rest = [self.vocab.get(c) for c in token[1:]]
                if combined is not None and None not in rest:
                    output.append(combined)
                    output.extend(rest)
                    index += 2
                    continue
            output.append(ids[index])
            index += 1
        return output

    def decode(self, ids: list[int]) -> str:
        text = "".join(self.tokens[i] for i in ids)
        raw = bytearray()
        for char in text:
            value = _CHAR_BYTES.get(char)
            raw += bytes([value]) if value is not None else char.encode("utf-8")
        return raw.decode("utf-8", errors="replace")


def build_prompt(turns: list[dict], user_text: str, tokenizer: Tokenizer, max_prompt_tokens: int) -> list[int]:
    """Same prompt layout and trimming as `tinyllm.chat.build_prompt`."""

    def encode_turns(items):
        ids: list[int] = []
        for message in items:
            if message["role"] == "user":
                ids.append(tokenizer.user_id)
                ids.extend(tokenizer.encode(message["content"]))
            else:
                ids.append(tokenizer.assistant_id)
                ids.extend(tokenizer.encode(message["content"]))
                ids.append(tokenizer.eos_id)
        return ids

    user_ids = tokenizer.encode(user_text)[: max_prompt_tokens - 2]
    tail = [tokenizer.user_id, *user_ids, tokenizer.assistant_id]
    prompt = encode_turns(turns) + tail
    while len(prompt) > max_prompt_tokens and len(turns) > 1:
        turns = turns[2:] if turns[0]["role"] == "user" else turns[1:]
        prompt = encode_turns(turns) + tail
    return prompt[-max_prompt_tokens:]
