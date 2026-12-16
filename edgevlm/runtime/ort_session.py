"""One thin wrapper around onnxruntime.InferenceSession, shared by detector and VLM.

Responsibilities (and nothing else):
  * build SessionOptions from RuntimeConfig (threads, graph optimisation, memory pattern)
  * pick execution providers that actually exist on this machine (fall back to CPU)
  * expose input/output metadata (names, shapes, numpy dtypes)
  * cast float inputs to the dtype the model expects (fp16 <-> fp32 variants)
  * time every run() through the Profiler
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import onnxruntime as ort

from edgevlm.core.config import RuntimeConfig
from edgevlm.core.errors import ModelFileError
from edgevlm.runtime.profiler import Profiler

log = logging.getLogger(__name__)

_ORT_TO_NUMPY = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(double)": np.float64,
    "tensor(int64)": np.int64,
    "tensor(int32)": np.int32,
    "tensor(int8)": np.int8,
    "tensor(uint8)": np.uint8,
    "tensor(bool)": np.bool_,
}

_GRAPH_LEVELS = {
    "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
    "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
    "none": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
}


class OrtSession:
    def __init__(
        self,
        model_path: str | Path,
        runtime: RuntimeConfig,
        name: Optional[str] = None,
        profiler: Optional[Profiler] = None,
    ) -> None:
        path = Path(model_path)
        if not path.exists():
            raise ModelFileError(
                f"ONNX model not found: {path}\n"
                f"Put the file there or fix the path in your config YAML (run: python -m edgevlm doctor)."
            )
        self.path = path
        self.name = name or path.stem
        self.profiler = profiler

        options = ort.SessionOptions()
        options.graph_optimization_level = _GRAPH_LEVELS[runtime.graph_optimization]
        options.intra_op_num_threads = runtime.intra_op_threads
        options.inter_op_num_threads = runtime.inter_op_threads
        options.enable_mem_pattern = runtime.enable_mem_pattern

        available = ort.get_available_providers()
        providers = [p for p in runtime.providers if p in available]
        dropped = [p for p in runtime.providers if p not in available]
        if dropped:
            log.warning("Execution providers %s not available here; available: %s", dropped, available)
        if not providers:
            providers = ["CPUExecutionProvider"]

        self._session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
        self.providers = self._session.get_providers()
        self._input_meta = {i.name: i for i in self._session.get_inputs()}
        self._output_names = [o.name for o in self._session.get_outputs()]

    @property
    def input_names(self) -> list[str]:
        return list(self._input_meta)

    @property
    def output_names(self) -> list[str]:
        return list(self._output_names)

    def input_shape(self, name: str) -> list[Any]:
        """Shape as ORT reports it: ints for static dims, str/None for dynamic dims."""
        return list(self._input_meta[name].shape)

    def input_dtype(self, name: str) -> Any:
        return _ORT_TO_NUMPY.get(self._input_meta[name].type, np.float32)

    def run(
        self,
        feeds: Mapping[str, np.ndarray],
        output_names: Optional[Sequence[str]] = None,
    ) -> list[np.ndarray]:
        prepared = {}
        for key, value in feeds.items():
            expected = self.input_dtype(key) if key in self._input_meta else None
            if expected is not None and np.issubdtype(value.dtype, np.floating) and value.dtype != expected:
                value = value.astype(expected)
            prepared[key] = value
        start = time.perf_counter()
        outputs = self._session.run(list(output_names) if output_names else None, prepared)
        if self.profiler is not None:
            self.profiler.record(f"ort.{self.name}", (time.perf_counter() - start) * 1000.0)
        return outputs
