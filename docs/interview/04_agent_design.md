# 04 — Agent design

Files: `agent/agent.py` (loop), `planner.py`, `tools.py`, `state.py`, `goal.py`, `memory.py`, `tracker.py`, `policy.py`, `geometry.py`.

## What makes it “agentic” (and not a script)
1. **Goal** is natural language → structured `Task` (targets / unresolved / aspects).
2. **Plan → act → observe loop**: the next step depends on *observations* (how many detections, whether the VLM answer was valid, remaining budget).
3. **Reflection / recovery**: nothing found → lower confidence → tile → ask the VLM; useless caption → retry with a more explicit prompt.
4. **Tools** with a registry; the agent can only do what a tool allows.
5. **Budgets & guard rails**: `max_steps`, `time_budget_ms`, `max_vlm_calls`, repeat detection, unknown-tool handling.
6. **Memory**: tracker identity + crop-signature cache to avoid repeating work across frames.
7. **Explainability**: every step is recorded (`RunReport.steps`) with the planner's `thought`; printed as the *agent trace*.

Be honest in the interview: the default planner is a **deterministic state machine**. That is a deliberate choice for tiny devices (no extra model call,
fully testable). The LLM planner exists and is safe because it only **picks among legal actions**.

## Planner contract
`RulePlanner.legal_actions(state) -> list[Action]` (ordered by preference). `next_action` = first.
`LlmPlanner` shows the legal options to the language model and parses a number; invalid reply → option 0. If there is only **one** legal action it
skips the model call entirely (saves ~hundreds of ms). Test: `test_llm_planner_*`.

## The describe step (what a “VLM visit” is)
For each selected object: tight crop (`crop_padding: 0`, see 06 Finding 7) → look up memory → else ask short questions about the *same crop*:
caption (`Describe this image in one sentence.`) + one question per aspect (colour, condition, …) + optional yes/no check. `position` is computed
from the box. The vision encoder runs **once** per crop because `SmolVlmOnnx` caches vision features by a hash of the pixel tensor.
`max_vlm_calls` counts **objects** (visits), not questions.

## Memory (`memory.py`) — the lever behind “fewer VLM calls”
Key = (label + aspects + verify flag) and a crop **signature** = 64-bit dHash (structure) + mean BGR colour. dHash alone is colour-blind: a flat red and a flat blue
crop hash identically (there is a test proving it). A hit needs: same key, Hamming distance ≤ 6, colour within 30/255 per channel, entry younger than
`refresh_every_n_frames`. Invalid answers are **never cached**. LRU eviction. Trade-off: loose threshold = more hits but risk of a stale description.
Video test: 5 identical frames → 1 VLM visit + 4 cache hits = 80 % saved (`test_video_runner_reports_savings`). *That is a synthetic best case;
measure on real video before quoting a number.*

## Tracker (`tracker.py`)
Greedy IoU matching per label, `max_age` frames before a track expires. Gives `track_id` for the report; the cache itself matches by appearance, so a tracker
failure degrades gracefully instead of breaking descriptions. (Upgrade path: ByteTrack/DEFT-style tracking — you have experience here.)

## Selection policy (`policy.py`)
`score × sqrt(area/image_area)`, minimum pixel area, top-k. Rationale: a tiny box gives the VLM almost no pixels; the square root keeps big objects from
always winning.

## Guard rails (`agent.py`)
Hard step cap; optional wall-clock cap; same action > 2 times → forced finish; `TypeError`/`EdgeVlmError` from a tool → failed `Observation`, not a crash;
unknown tool → failed observation. The final `finish` is always executed so a report is always produced.

## Safety talking point
The LLM never executes code or free-form tool arguments — it chooses an index into a list the program generated. Prompt injection via image text
can at worst pick a *legal but suboptimal* action. (Image text *can* still influence the VLM's *answers*; that is a data-trust issue, not an execution one.)

## Known limitations (own them)
* Rule parser is regex-based: weak on complex sentences. `LlmGoalParser` is the optional upgrade (falls back to rules on any error).
* Closed-vocabulary detector (see 03).
* VLM verification (`vlm_verify`) is **off by default** because the 256M model measured unreliable at it (see 06).
