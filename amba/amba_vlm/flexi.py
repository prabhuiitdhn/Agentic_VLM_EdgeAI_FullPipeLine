"""The flexibin runtime interface the pipeline talks to, and the PC-only ONNX emulator that implements it.

The interface is the Python image of the C++ calls used by VLMAmbaFwk:
    AmbaFlexiInit(cfg)                      -> FlexiBackend.init(path, comp_name)
    AmbaFlexiGetNnInputBufInfo(0, idx)      -> FlexiBackend.input_buffer(idx, dtype, shape)   (a writable numpy view of the CMA buffer)
    AmbaFlexiGetNnOutputBufInfo(0, idx)     -> FlexiBackend.output_buffer(idx, dtype, shape)  (a numpy view, valid until the next run)
    AmbaFlexiRun(FD_TGR_MODE_BLOCK)         -> FlexiBackend.run()
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable

import numpy as np

from amba_vlm.config import AmbaConfig
from amba_vlm.spec import ONNX_STEMS, ModelSpec, build_specs

log = logging.getLogger("amba_vlm")


class SdkUnavailableError(RuntimeError):
    """The Amba SDK Python binding cannot be imported (wrong path / module name / not on the board)."""


class FlexiBackend(ABC):
    name = "abstract"

    @abstractmethod
    def init(self, flexibin_path: str, comp_name: str) -> int: ...

    @abstractmethod
    def input_buffer(self, index: int, dtype, shape) -> np.ndarray: ...

    @abstractmethod
    def output_buffer(self, index: int, dtype, shape) -> np.ndarray: ...

    @abstractmethod
    def run(self) -> int: ...


BackendFactory = Callable[[str], FlexiBackend]  # role ("vision" | "embed" | "decoder") -> a new, un-initialised backend object


# ------------------------------------------------------------------------------------------------ PC emulator
class OnnxEmulatorBackend(FlexiBackend):
    """Runs one ONNX graph with ONNX Runtime behind the flexibin buffer interface. It exercises EVERYTHING on the host side (prompt,
    preprocessing, static-window KV sliding, masks, positions, greedy decoding) without the board. It does NOT prove anything about the
    compiled flexibin (quantisation, operator support, accuracy on the NPU): only the board can."""
    name = "onnx_emulator"

    def __init__(self, role: str, cfg: AmbaConfig, spec: ModelSpec) -> None:
        self.role, self.cfg, self.spec = role, cfg, spec
        self._session = None
        self._in: dict[int, np.ndarray] = {}
        self._out: dict[int, np.ndarray] = {}
        self._types: dict[str, str] = {}

    def init(self, flexibin_path: str, comp_name: str) -> int:
        import onnxruntime as ort

        variant = getattr(self.cfg.emulator, f"{self.role}_variant") if self.role in ("vision", "embed", "decoder") else ""
        onnx = Path(self.cfg.resolve(self.cfg.emulator.onnx_dir)) / "onnx" / f"{ONNX_STEMS[self.role]}{variant}.onnx"
        if not onnx.exists():
            log.error("emulator: ONNX file not found: %s", onnx)
            return 1
        so = ort.SessionOptions()
        if self.cfg.emulator.threads:
            so.intra_op_num_threads = self.cfg.emulator.threads
        self._session = ort.InferenceSession(str(onnx), so, providers=["CPUExecutionProvider"])
        self._types = {i.name: i.type for i in self._session.get_inputs()}
        self._in = {i: np.zeros(s.shape, s.dtype) for i, s in self.spec.inputs.items()}
        self._out = {i: np.zeros(s.shape, s.dtype) for i, s in self.spec.outputs.items()}
        log.info("emulator[%s] loaded %s (stands in for %s)", self.role, onnx.name, flexibin_path)
        return 0

    def input_buffer(self, index, dtype, shape):
        return self._check(self._in, index, dtype, shape)

    def output_buffer(self, index, dtype, shape):
        return self._check(self._out, index, dtype, shape)

    @staticmethod
    def _check(store, index, dtype, shape):
        arr = store[index]
        if arr.dtype != np.dtype(dtype) or tuple(arr.shape) != tuple(shape):
            raise ValueError(f"buffer {index}: requested {np.dtype(dtype)}{tuple(shape)} but the spec says {arr.dtype}{arr.shape}")
        return arr

    def run(self) -> int:
        if self._session is None:
            return 1
        ort_dtype = {"tensor(int64)": np.int64, "tensor(int32)": np.int32, "tensor(bool)": np.bool_, "tensor(float)": np.float32}
        feeds = {}
        for i, s in self.spec.inputs.items():
            if s.name in self._types:  # inputs the graph does not declare are ignored (as the flexibin compiler would drop them)
                feeds[s.name] = self._in[i].astype(ort_dtype.get(self._types[s.name], self._in[i].dtype), copy=False)
        outs = self._session.run([s.name for s in self.spec.outputs.values()], feeds)
        for (i, s), value in zip(self.spec.outputs.items(), outs):
            np.copyto(self._out[i], np.asarray(value).reshape(s.shape).astype(s.dtype, copy=False))
        return 0
