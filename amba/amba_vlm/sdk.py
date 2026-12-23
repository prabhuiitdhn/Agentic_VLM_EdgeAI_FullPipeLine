"""Adapter between the pipeline and the Amba SDK's Python binding.

NOTHING from the SDK is stored in this repository. The binding is imported at run time from where YOUR board has it:
    sdk.root / AMBA_SDK_ROOT          -> added to sys.path through sdk.python_paths ({root} is expanded)
    sdk.python_module                 -> the module to import
and every SDK name (class, config class, calls, field names, trigger-mode enum) comes from the YAML file. If your binding differs from the
C++ API this file mirrors, change the YAML, not the code. Items I could not verify are marked VERIFY.
"""
from __future__ import annotations

import ctypes
import importlib
import logging
import os
import sys
from typing import Any

import numpy as np

from amba_vlm.config import AmbaConfig, SdkConfig
from amba_vlm.flexi import BackendFactory, FlexiBackend, OnnxEmulatorBackend, SdkUnavailableError
from amba_vlm.spec import build_specs

log = logging.getLogger("amba_vlm")


# ------------------------------------------------------------------------------------------------ bootstrap
def prepare_sdk(cfg: AmbaConfig):
    """Make the SDK importable and return its module. Raises SdkUnavailableError with an actionable message."""
    sdk = cfg.sdk
    root = cfg.sdk_root()
    for p in sdk.python_paths:
        full = cfg.expand(p)
        if full and os.path.isdir(full) and full not in sys.path:
            sys.path.insert(0, full)
    if sdk.preload_libs and hasattr(ctypes, "RTLD_GLOBAL") and os.name == "posix":
        for lib in sdk.preload_libs:  # LD_LIBRARY_PATH set after start-up is ignored by the loader, so load the .so files explicitly
            ctypes.CDLL(cfg.expand(lib), mode=ctypes.RTLD_GLOBAL)
    try:
        return importlib.import_module(sdk.python_module)
    except ImportError as exc:
        raise SdkUnavailableError(
            f"cannot import the SDK binding '{sdk.python_module}': {exc}. "
            f"sdk root = '{root or '(not set)'}'. Set sdk.root in the YAML (or AMBA_SDK_ROOT), check sdk.python_paths and sdk.python_module."
        ) from exc


def _getattr_path(obj: Any, dotted: str) -> Any:
    for part in filter(None, dotted.split(".")):
        obj = getattr(obj, part)
    return obj


def resolve_run_mode(module: Any, sdk: SdkConfig) -> Any:
    """C++: afi::flexidag_trigger_type_t::FD_TGR_MODE_BLOCK."""
    try:
        return getattr(_getattr_path(module, sdk.run_mode_owner), sdk.run_mode)
    except AttributeError:
        if sdk.run_mode_fallback_value is not None:
            return sdk.run_mode_fallback_value
        raise SdkUnavailableError(f"trigger mode '{sdk.run_mode_owner}.{sdk.run_mode}' not found in the binding; "
                                  f"fix sdk.run_mode_owner / sdk.run_mode or set sdk.run_mode_fallback_value") from None


# ------------------------------------------------------------------------------------------------ buffers
def as_array(buf: Any, dtype, shape, writable: bool) -> np.ndarray:
    """Wrap whatever the binding returns for `pBuffer` as a numpy array view (no copy).
    Supported: numpy array, buffer-protocol objects (memoryview, ctypes arrays, bytearray), ctypes pointers / c_void_p, integer addresses."""
    dt = np.dtype(dtype)
    n = int(np.prod(shape))
    nbytes = n * dt.itemsize
    if isinstance(buf, np.ndarray):
        if buf.nbytes < nbytes:
            raise ValueError(f"SDK buffer holds {buf.nbytes} bytes, {nbytes} needed")
        arr = buf.reshape(-1).view(np.uint8)[:nbytes].view(dt).reshape(shape)
    else:
        addr = None
        if isinstance(buf, (int, np.integer)):
            addr = int(buf)
        elif isinstance(buf, ctypes.c_void_p):
            addr = buf.value
        elif isinstance(buf, ctypes._Pointer):  # type: ignore[attr-defined]
            addr = ctypes.cast(buf, ctypes.c_void_p).value
        if addr is not None:
            if not addr:
                raise ValueError("SDK returned a NULL buffer pointer")
            arr = np.frombuffer((ctypes.c_char * nbytes).from_address(addr), dtype=dt, count=n).reshape(shape)
        else:
            arr = np.frombuffer(buf, dtype=dt, count=n).reshape(shape)
    if writable and not arr.flags.writeable:
        raise ValueError("SDK input buffer is read-only; check sdk.api.buffer_attr")
    return arr


# ------------------------------------------------------------------------------------------------ backend
class AmbaSdkBackend(FlexiBackend):
    """One flexidag object (the C++ code keeps three: vision, embed, decoder)."""
    name = "sdk"

    def __init__(self, module: Any, sdk: SdkConfig) -> None:
        self._m, self._c = module, sdk
        self._obj = _getattr_path(module, sdk.class_name)()          # VERIFY: constructor takes no arguments
        self._cfg = _getattr_path(module, sdk.cfg_class_name)()      # VERIFY: config object is default-constructible with settable fields
        self._run_mode = resolve_run_mode(module, sdk)
        self._keep: list[Any] = []                                    # the C++ comment: the path string must outlive the init call

    def _call(self, name: str, *args):
        return getattr(self._obj, name)(*args)

    def init(self, flexibin_path: str, comp_name: str) -> int:
        f = self._c.cfg_fields
        self._keep += [flexibin_path, comp_name]
        setattr(self._cfg, f.batch_size, 1)
        setattr(self._cfg, f.alloc_input, True)       # inputs are copied into flexidag-owned CMA buffers
        setattr(self._cfg, f.flexibin_path, flexibin_path)
        setattr(self._cfg, f.comp_name, comp_name)
        return int(self._call(self._c.api.init, self._cfg))

    def _buf(self, getter: str, index: int, dtype, shape, writable: bool) -> np.ndarray:
        blk = self._call(getter, 0, index)            # batch index 0, as in the C++ calls
        raw = getattr(blk, self._c.api.buffer_attr, blk)
        return as_array(raw, dtype, shape, writable)

    def input_buffer(self, index, dtype, shape):
        return self._buf(self._c.api.get_input, index, dtype, shape, True)

    def output_buffer(self, index, dtype, shape):
        return self._buf(self._c.api.get_output, index, dtype, shape, False)

    def run(self) -> int:
        api = self._c.api
        if api.cache_clean_before_run:
            self._call(api.cache_clean_before_run)
        rc = int(self._call(api.run, self._run_mode))
        if rc == self._c.success_code and api.cache_invalidate_after_run:
            self._call(api.cache_invalidate_after_run)
        return rc


# ------------------------------------------------------------------------------------------------ factory
def make_backend_factory(cfg: AmbaConfig, backend: str | None = None) -> tuple[BackendFactory, str]:
    """Returns (factory, backend name actually used). auto = SDK if importable, else the PC emulator (reported loudly)."""
    choice = backend or os.environ.get("AMBA_VLM_BACKEND") or cfg.backend
    specs = build_specs(cfg)
    if choice in ("sdk", "auto"):
        try:
            module = prepare_sdk(cfg)
            return (lambda role: AmbaSdkBackend(module, cfg.sdk)), "sdk"
        except SdkUnavailableError as exc:
            if choice == "sdk":
                raise
            log.warning("SDK not importable, falling back to the PC emulator: %s", exc)
    return (lambda role: OnnxEmulatorBackend(role, cfg, specs[role])), "onnx_emulator"
