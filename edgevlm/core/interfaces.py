"""Abstract base classes = the contracts of the system (Dependency Inversion).

High-level code (the agent) depends ONLY on these. Concrete backends (ONNX, C++ CLI,
mock, ...) are plugged in through the registries in `registry.py`.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Optional, Sequence

from edgevlm.core.types import Action, Detection, Image, Observation, Task

if TYPE_CHECKING:  # avoid a runtime import cycle
    from edgevlm.agent.state import AgentState


class Closeable(ABC):
    """Anything that owns native resources (ONNX sessions, subprocesses)."""

    def close(self) -> None:  # optional override
        return None

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class Detector(Closeable):
    """Finds objects. Implementations: YoloOnnxDetector, CppCliDetector, MockDetector."""

    name: str = "detector"

    @property
    @abstractmethod
    def labels(self) -> Sequence[str]:
        """The closed vocabulary this detector can recognise."""

    @abstractmethod
    def detect(
        self,
        image: Image,
        conf_threshold: Optional[float] = None,
        classes: Optional[Sequence[str]] = None,
    ) -> list[Detection]:
        """Return detections sorted by score (desc). `classes` restricts the labels."""

    def warmup(self) -> None:
        """Optional: run one dummy inference so first-call latency does not pollute benchmarks."""
        return None


class VLM(Closeable):
    """Vision-language model. Implementations: SmolVlmOnnx, MockVLM."""

    name: str = "vlm"

    @abstractmethod
    def describe(self, image: Image, prompt: str, max_new_tokens: int = 96) -> str:
        """Answer `prompt` about `image` (greedy decoding)."""

    @abstractmethod
    def generate_text(self, prompt: str, max_new_tokens: int = 96) -> str:
        """Text-only generation (used by the optional LLM planner)."""

    def warmup(self) -> None:
        return None


class Tool(ABC):
    """One capability the agent can invoke. Add a tool = add a class (Open/Closed)."""

    name: str
    description: str

    @abstractmethod
    def run(self, state: "AgentState", **kwargs) -> Observation:
        """Mutate `state` and return what happened. Must never raise for expected failures."""


class GoalParser(ABC):
    @abstractmethod
    def parse(self, prompt: str) -> Task:
        """Turn the user's sentence into a structured Task."""


class Planner(ABC):
    @abstractmethod
    def next_action(self, state: "AgentState") -> Action:
        """Decide the next action from the current state (including past observations)."""


class SelectionPolicy(ABC):
    """Decides WHICH detections deserve an (expensive) VLM call."""

    @abstractmethod
    def select(self, detections: Sequence[Detection], image_shape: tuple[int, ...]) -> list[Detection]:
        ...
