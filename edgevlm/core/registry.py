"""Tiny plugin registry (Factory + Registry pattern).

Backends register themselves with a decorator; the factory only knows names from the
config file. Adding a new detector/VLM never edits existing code (Open/Closed).
"""
from __future__ import annotations

from typing import Callable, Generic, TypeVar

from edgevlm.core.errors import ConfigError

T = TypeVar("T")


class Registry(Generic[T]):
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: dict[str, Callable[..., T]] = {}

    def register(self, name: str) -> Callable[[Callable[..., T]], Callable[..., T]]:
        def decorator(factory: Callable[..., T]) -> Callable[..., T]:
            if name in self._items:
                raise ConfigError(f"{self.kind} '{name}' registered twice")
            self._items[name] = factory
            return factory

        return decorator

    def create(self, name: str, **kwargs) -> T:
        if name not in self._items:
            raise ConfigError(
                f"Unknown {self.kind} backend '{name}'. Available: {sorted(self._items)}. "
                f"Fix the 'backend' value in your config YAML."
            )
        return self._items[name](**kwargs)

    def names(self) -> list[str]:
        return sorted(self._items)


DETECTORS: Registry = Registry("detector")
VLMS: Registry = Registry("vlm")
