"""ctypes binding for the native engine."""

from __future__ import annotations

import ctypes as C
import json
import os
import struct
from pathlib import Path

LIBRARY = Path(__file__).resolve().parent / "build" / "libtinyllm.dylib"


def _offsets(path: Path, n_layers: int) -> list[int]:
    with open(path, "rb") as handle:
        size = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(size))
    start = 8 + size

    def at(name: str, dtype: str) -> int:
        entry = header[name]
        if entry["dtype"] != dtype:
            raise ValueError(f"{name}: expected {dtype}, got {entry['dtype']}")
        return start + entry["data_offsets"][0]

    def matrix(name: str) -> list[int]:
        return [at(f"{name}.weight", "U32"), at(f"{name}.scales", "F16"), at(f"{name}.biases", "F16")]

    offsets = [at("tok_emb.weight", "F16")]
    for i in range(n_layers):
        prefix = f"layers.{i}"
        offsets.append(at(f"{prefix}.attn_norm.weight", "F16"))
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            offsets += matrix(f"{prefix}.attn.{proj}")
        offsets.append(at(f"{prefix}.ffn_norm.weight", "F16"))
        for proj in ("gate_proj", "up_proj", "down_proj"):
            offsets += matrix(f"{prefix}.ffn.{proj}")
    offsets.append(at("norm.weight", "F16"))
    return offsets


def _performance_cores() -> int:
    libc = C.CDLL(None)
    value, size = C.c_int(0), C.c_size_t(4)
    if libc.sysctlbyname(b"hw.perflevel0.logicalcpu", C.byref(value), C.byref(size), None, 0) == 0:
        return value.value
    return os.cpu_count() or 4


class Engine:
    def __init__(self, model_dir: str | Path, threads: int | None = None) -> None:
        model_dir = Path(model_dir)
        metadata = json.loads((model_dir / "config.json").read_text())
        cfg = metadata["model"]
        if metadata.get("quantization") != {"bits": 8, "group_size": 64}:
            raise ValueError("the native engine only supports int8 bundles with group size 64")
        if not LIBRARY.is_file():
            raise FileNotFoundError(f"{LIBRARY} missing: run native/build.sh")
        lib = C.CDLL(str(LIBRARY))
        lib.engine_new.restype = C.c_void_p
        lib.engine_new.argtypes = [C.c_char_p, C.POINTER(C.c_int64), C.POINTER(C.c_int), C.c_float, C.c_float, C.c_int]
        lib.engine_reset.argtypes = [C.c_void_p]
        lib.engine_position.argtypes = [C.c_void_p]
        lib.engine_logits.restype = C.POINTER(C.c_float)
        lib.engine_logits.argtypes = [C.c_void_p]
        lib.engine_eval.argtypes = [C.c_void_p, C.POINTER(C.c_int32), C.c_int]
        lib.engine_sample.argtypes = [
            C.c_void_p, C.POINTER(C.c_int32), C.c_int, C.c_float, C.c_int, C.c_float,
            C.c_float, C.c_int, C.POINTER(C.c_uint64),
        ]
        weights = model_dir / "model.safetensors"
        offsets = _offsets(weights, cfg["n_layers"])
        keys = ("vocab_size", "d_model", "n_layers", "n_heads", "n_kv_heads", "ffn_hidden", "context_len")
        self._handle = lib.engine_new(
            str(weights).encode(),
            (C.c_int64 * len(offsets))(*offsets),
            (C.c_int * len(keys))(*(cfg[k] for k in keys)),
            cfg["rope_theta"],
            cfg["rms_norm_eps"],
            threads or _performance_cores(),
        )
        if not self._handle:
            raise OSError(f"cannot map {weights}")
        self._lib = lib
        self.config = cfg
        self.quantization = metadata["quantization"]
        self._rng = C.c_uint64(0)

    @property
    def position(self) -> int:
        return self._lib.engine_position(self._handle)

    def reset(self, seed: int = 0) -> None:
        self._lib.engine_reset(self._handle)
        self._rng = C.c_uint64(seed & (2**64 - 1))

    def eval(self, tokens: list[int]) -> None:
        status = self._lib.engine_eval(self._handle, (C.c_int32 * len(tokens))(*tokens), len(tokens))
        if status:
            raise ValueError("context window exceeded" if status == -1 else "token id out of range")

    def logits(self) -> list[float]:
        return self._lib.engine_logits(self._handle)[: self.config["vocab_size"]]

    def sample(self, history: list[int], temperature: float = 0.0, top_k: int = 0, top_p: float = 1.0,
               repetition_penalty: float = 1.0, no_repeat_ngram_size: int = 0) -> int:
        return self._lib.engine_sample(
            self._handle, (C.c_int32 * len(history))(*history), len(history), temperature, top_k,
            top_p, repetition_penalty, no_repeat_ngram_size, C.byref(self._rng),
        )
