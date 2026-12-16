# 02 — OOP & design patterns (and why)

Interviewers ask “why is it structured like this?”. Each row: **principle/pattern → where → what it buys you → what it costs**.

## SOLID

| Principle | Where | Evidence you can show |
|---|---|---|
| **S**ingle responsibility | `vlm/prompts.py` = only prompt text; `vlm/answers.py` = only answer cleaning; `OrtSession` = only ONNX Runtime plumbing; `Profiler` = only timing | change a prompt without touching the model code |
| **O**pen/closed | `core/registry.py` + `@DETECTORS.register("yolo_onnx")`; new tool = new class in `tools.py` | `CppCliDetector` was added without editing `YoloOnnxDetector` or the agent |
| **L**iskov | any `Detector` returns `list[Detection]` sorted by score, honouring `classes`; `YoloOnnxDetector`, `CppCliDetector` and the test double are interchangeable | `test_agent.py` runs the same agent on a scripted detector |
| **I**nterface segregation | `Detector`, `VLM`, `Tool`, `Planner`, `GoalParser`, `SelectionPolicy` are small and separate | the LLM planner needs only `VLM.generate_text` |
| **D**ependency inversion | `PerceptionAgent` imports only `core/interfaces`; `pipeline/factory.py` is the **only** place naming concrete classes | swap the VLM by changing YAML |

## Patterns used (name them precisely)

| Pattern | Class(es) | Why |
|---|---|---|
| **Factory + Registry** | `Registry`, `build_app` | backend chosen by config string; unknown name → error that lists valid names |
| **Strategy** | `SelectionPolicy` → `TopKAreaPolicy`; `Planner` → `RulePlanner` / `LlmPlanner`; `GoalParser` → rule / LLM | swap behaviour without `if` chains |
| **Command** | each `Tool` (`DetectTool`, `DescribeObjectTool`, …) with `run(state, **args)`; an `Action` is a serialisable command | trace, replay, validate; planner can't call arbitrary code |
| **State** (data) | `AgentState` | everything the planner may look at is in one object → deterministic and testable |
| **Decorator-like composition** | `LlmPlanner(RulePlanner)` wraps the rule planner and only *chooses* among its legal actions | a flaky LLM cannot invent tools |
| **Template / Null-object defaults** | `Detector.warmup()`, `Closeable.close()` have safe defaults | subclasses override only what they need |
| **Dependency injection** | `ToolContext` dataclass; constructors take `profiler`, `sessions=`, `processor=` | tests inject fakes (`test_smolvlm_loop.py` runs the whole decode loop with fake ONNX sessions) |
| **Context manager** | `Closeable`, `App` | deterministic release of native resources |
| **Adapter** | `CppCliDetector` adapts a subprocess + JSON to the `Detector` interface | |

## Why config is typed (`core/config.py`)

pydantic with `extra="forbid"` → a typo like `conf_treshold` fails at start-up (there is a test). Alternatives (plain dict/argparse) fail late and silently.

## Composition over inheritance

Only two inheritance trees exist and both are *interface* inheritance (`Detector`, `VLM`, …). Behaviour is composed:
`PerceptionAgent(ctx, planner, goal_parser)`; `ToolContext` bundles collaborators. Prefer this answer to “why not a big `Pipeline` class?”.

## Honest trade-offs

* More files/classes than a 100-line script. Justified because backends (ONNX/C++/vendor SDK) and models (SmolVLM/others) are *expected* to change.
* The registry uses import side-effects (`factory.py` imports backend modules). Simple and explicit enough here; at larger scale use entry points.
* `ToolContext` is a small service-locator-ish bag. Acceptable: it is passed explicitly, never global.

## 3 questions to practise

1. “Add a new detector backend (e.g. a vendor-SDK runner). What files change?” → one new class + one `@register` line + YAML. Nothing in `agent/`.
2. “How do you unit-test an agent that depends on a 1 GB model?” → inject `MockVLM`/`MockDetector` (tests/doubles.py); integration tests use the real files and auto-skip.
3. “Why are tools separate from the planner?” → the planner decides *what*, tools do *how*; guard rails (unknown tool, budget, repeats) live in one place (`PerceptionAgent._execute`).
