"""Project exceptions. Every message should tell a beginner what to do next."""


class EdgeVlmError(Exception):
    """Base class for all project errors."""


class ConfigError(EdgeVlmError):
    """Bad or missing configuration (paths, unknown backend names, ...)."""


class ModelFileError(ConfigError):
    """A required model file does not exist."""


class DetectorError(EdgeVlmError):
    """Detector failed (bad output layout, bad input, subprocess failure)."""


class VlmError(EdgeVlmError):
    """VLM failed (token/feature mismatch, missing session input, ...)."""


class ToolError(EdgeVlmError):
    """An agent tool was called incorrectly."""
