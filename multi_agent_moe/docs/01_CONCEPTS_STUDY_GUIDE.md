# Concepts study guide — multi-agent mixture of experts, for staff-level interviews

How to use this: read one section, close the file, and explain it out loud in 2 minutes. If you cannot, reread it.
Every concept ends with **"In this repo"** (where to see it run) and **"Say it like this"** (an interview-ready sentence).

> Citations below are from memory. Before quoting a paper in an interview, check the exact title, year and claim
> (marked **verify**). Being wrong about a citation costs more than not citing it.

---

## 0. The one-paragraph version (memorise this)

> "I built a multi-agent system where independent experts — two SmolVLM-256M agents that differ in prompt and crop, a
> pixel-statistics agent, and a geometry agent — answer questions about detected objects. A router picks which experts are
> worth their cost (a sparse mixture of experts at *system* level, not inside a network). When they disagree they do not
> just vote: they **debate** — each judges the candidate answers with its own knowledge, sends its stance directly to its
> peers, and either holds or concedes. The final answer carries an agreement score and a *contested* flag. I measured it
> honestly: it helps only when the experts' errors are *uncorrelated and their confidence is calibrated*, and I found where it
> hurts. It runs on a 2-core CPU budget with graceful degradation."

The last two sentences are what separate you from a tutorial-follower.

---

## 1. Vocabulary map (get these straight or everything else is noise)

| Term | What it is | Where the "mixture" lives |
|---|---|---|
| **Ensemble** | Several models answer, combine outputs (vote/average) | Output level |
| **Mixture of Experts (MoE), classic** (Jacobs et al. 1991) | A *gating network* learns to weight experts *per input*; trained jointly | Gate is learned |
| **Sparse MoE** (Shazeer et al. 2017; Switch Transformer; Mixtral — **verify**) | Gate activates only top-k experts per token: more parameters, same compute | Inside a network layer |
| **Mixture-of-Agents** (Wang et al. 2024 — **verify**) | LLM "proposers" answer, an "aggregator" LLM synthesises, in layers | Between LLM calls |
| **Multi-agent debate** (Du et al. 2023 — **verify**) | Agents see each other's answers and revise over rounds | Between LLM calls |
| **Self-consistency** (Wang et al. 2022 — **verify**) | Sample the *same* model many times, majority-vote | One model, many samples |
| **Contract Net** (Smith 1980) | Manager announces a task (CFP), contractors bid, manager awards | Coordination protocol |
| **Blackboard** (Hearsay-II) | Shared workspace agents read/write | Coordination structure |

**Important honesty point.** What I built is a *system-level* mixture of experts with a *hand-designed, optionally
online-updated* gate — **not** a trained neural MoE like Mixtral. If an interviewer says "so it's like Mixtral?", the
right answer is: *same idea of conditional computation, very different mechanism: no learned router weights,
no load-balancing loss, no expert parallelism; the experts are separate models.* Claiming more is a red flag.

**In this repo:** `mamoe/agents/router.py` (gate), `mamoe/experts/` (experts), `mamoe/agents/aggregator.py` (moderator).
**Say it like this:** "It's conditional computation at the system level: I only pay for the experts the router thinks are worth it for this input."

---

## 2. Why would multiple agents beat one? (the part most candidates get wrong)

### 2.1 The Condorcet argument, and its hidden assumption

If each voter is right with probability p > 0.5 **and voters are independent**, majority-vote accuracy goes to 1 as the
number of voters grows. The assumption that breaks in practice is **independence**.

Two copies of the same model with different prompts make *correlated* errors (same weights, same training data, same bias).
Ten correlated voters ≈ one voter. So the quantity you must measure is not accuracy of each expert, it is **error overlap**:

| Quantity | Meaning |
|---|---|
| `P(both wrong)` vs `P(A wrong)·P(B wrong)` | If the first is much larger, errors are correlated |
| **Oracle accuracy** (any expert right) | Upper bound for *any* mixture |
| Gap between best single expert and oracle | The *maximum* headroom for the mixture |

**In this repo:** `mamoe/evaluation.py::_diversity` prints this ("Error overlap"). In the first stress run the oracle was 1.00
while the best single expert was 0.95: only ~5 points of headroom, so no combination rule could give more.
**Say it like this:** "Before building the combiner I measured the oracle. If the oracle is barely above the best single expert, the combiner can't pay for itself."

### 2.2 Where diversity comes from (rank by how independent the errors are)

1. **Different modality / physics** (pixel statistics vs a neural net) — most independent. Fails in *different* conditions.
2. **Different models** (different weights/training data) — independent-ish.
3. **Same model, different input view** (crop padding) — weakly independent.
4. **Same model, different prompt** — weakest. Easy to build, mostly correlated.

My two VLM agents are type 3+4 (deliberately: same quantisation so differences are attributable). That is the *weak* kind of
diversity, which is exactly why the VLM–VLM pair gained so little. Say that before the interviewer does.

---

## 3. Sparse routing — the "MoE" part

### 3.1 The gate

score(expert) = trusted_competence / (1 + λ · cost_seconds). Pick top-k. Three knobs:

* **Competence prior** per (expert, aspect) — e.g. the pixel agent is "0.85 good at colour, 0 at captions".
* **Input-aware trust**: the pixel agent *lowers its own bid* when the image is dark/foggy (quality score from the V-channel
  dynamic range). A gate that ignores the input can't know when an expert is out of distribution.
* **Online reliability**: after each job, the gate nudges an expert's reliability by whether it agreed with the final decision.

### 3.2 Concepts a staff interviewer will probe

| Concept | The point | In this repo |
|---|---|---|
| **Conditional computation** | Pay only for what the input needs | `routing.mode: topk` |
| **Static vs input-conditioned gate** | The latter wins only where an expert's competence varies with the input | `quality_aware` flag, eval rows "STATIC" vs "INPUT-AWARE" |
| **Load balancing** | In neural MoE an auxiliary loss prevents a few experts getting all traffic (expert collapse). Here we *log* it instead | `usage_log.py` (entropy, CV) |
| **Sparsity benefit depends on cost spread** | If only 1–2 experts are competent for a question, top-2 saves nothing | measured active fraction 0.94 |
| **Reliability learned from agreement is dangerous** | Agreement ≠ correctness: two wrong agents "teach" the gate to trust them. Needs ground truth | Q in the question bank |

**Say it like this:** "The gate is only as good as its signal. I used agreement with the final answer as a learning signal and I know that's circular — in production I'd use delayed ground truth or human audits."

---

## 4. The debate protocol (the heart of the project)

### 4.1 Why not just vote?

A vote throws away the *reason* and the *confidence structure*. Debate lets an agent re-evaluate the *specific competing
candidate* with its own knowledge. But a debate also creates failure modes a vote does not have (section 6).

### 4.2 Protocol, step by step

```
1. Router (contract net):   CFP -> BIDs -> AWARD top-k, tells moderator who to expect + trust weights
2. Opening:                 every awarded expert answers INDEPENDENTLY (no peeking)  -> INFORM
3. Moderator:               agree enough AND confident enough?  -> decide, NO debate (cheap path)
4. Else DEBATE:             each agent assesses the CANDIDATES with its own knowledge -> belief over options
5. STANCE:                  each agent sends its belief directly to every PEER (peer-to-peer, not via the moderator)
6. Revise:                  each agent pools peers' beliefs with its own  -> HOLD or CONCEDE  -> POSITION
7. Consensus?               yes -> done.  no -> round 2 ("second look": new evidence, reversed option order)
8. Stalemate:               bring in ONE juror agent for a final round
9. Still split:             pool all beliefs; if margin < 0.25 -> mark the answer CONTESTED (do not pretend certainty)
```

Design rules that matter (say them in this order if asked "what did you optimise?"):
1. **Independent first opinions** — otherwise you get herding/anchoring.
2. **Cheap path first** — most items shouldn't need a debate (cost).
3. **New evidence in later rounds** — re-talking without new evidence only amplifies the louder agent.
4. **Bounded rounds + escalation** — termination guarantee.
5. **Return uncertainty** (`contested`, `agreement`, `degraded`) — a system that can say "I don't know" is deployable.

### 4.3 The belief-revision maths (be able to derive it)

Each agent i has a belief distribution p_i over the candidates. After hearing peers it forms

```
p_i' ∝ Π_j  p_j ^ e_ij        (log-opinion / geometric pool)
e_ii = σ + (1-σ)·w_i          e_ij = (1-σ)·w_j      σ = stubbornness, w = normalised trust
```

* σ = 1 → never changes its mind. σ = 0 → pure trust-weighted pooling.
* This is the **Friedkin–Johnsen** idea (an agent anchors on its initial opinion) in a **DeGroot** (repeated weighted averaging)
  style update, but in *log space*.
* **Why geometric (product) rather than arithmetic (average) pooling?** The product acts like an AND: if any confident agent says
  an option is nearly impossible, it stays unlikely (it "vetoes"). A linear average is more forgiving of one outlier. A FLOOR of
  0.02 stops a single 0.0 from being an absolute veto (a numerical and a robustness choice — call that out).
* The *geometric pool is also what you get if agents combine independent evidence* (Bayes with independent likelihoods)
  — which is exactly the assumption that fails if agents share a failure mode (section 2.1).

**In this repo:** `mamoe/beliefs.py` (pure functions, 100% unit-tested without any model).
**Say it like this:** "I separated the maths from the models so the dynamics are testable with scripted agents — I can prove convergence and stubbornness properties without running a VLM."

### 4.4 Where an agent's belief comes from (why it is not just "ask the LLM again")

* **VLM agent:** one prefill + 1 token; belief = next-token probabilities of each option (e.g. " red" vs " yellow").
  Second look reverses the option order — small models have **position bias** in forced-choice prompts.
* **Pixel agent:** soft pixel-share per candidate colour, tempered by image quality.
* **Geometry agent:** exact box geometry (abstains on colour).

The disagreement is therefore resolved with each agent's *own evidence*, not by repeating its own claim louder.

---

## 5. Calibration — the concept that decides whether any of this works

A confidence score is useful for combining answers only if it is **calibrated**: among predictions made with confidence 0.8,
about 80 % are right.

* **Reliability diagram:** bucket predictions by confidence, plot accuracy per bucket.
* **ECE (expected calibration error):** weighted average |accuracy − confidence| over buckets. (Known caveats: bin choice, sample size.)
* **Temperature scaling** (Guo et al. 2017 — **verify**): divide logits by T fitted on held-out data; one parameter, keeps accuracy.
* Small, quantised LMs are typically **over-confident** (and sometimes systematically on specific answer tokens).
* **Max-softmax of one token** (what I used) is a weak confidence; better: calibrated per-agent, or multiple samples/consistency.

Why this is central here: my concession rule is *confidence-driven*. An over-confident-but-wrong agent *wins debates*.
That is the failure mode the interviewer is fishing for. The measured numbers (confidence when right vs wrong, in
`outputs/eval_stress.md`) show which agents' confidence actually discriminates and which does not (the pixel agent: 0.738 right vs
0.741 wrong ⇒ its confidence carries no information).

**Say it like this:** "Debate quality is bounded by calibration. I'd calibrate each agent on held-out data per condition before letting confidence decide who concedes, and I'd audit concessions against ground truth."

---

## 6. When multi-agent debate does NOT help (know this cold)

| Failure mode | Mechanism | How to detect | Mitigation |
|---|---|---|---|
| **Correlated errors** | Same model family shares the mistake; debate reinforces it | Error-overlap matrix, oracle vs best-single | Add a *different-modality* expert |
| **Over-confident agent dominates** | Confidence-driven concession | Reliability diagram, "wrong-but-conceded-to" audit | Calibrate, cap peer influence, reliability from ground truth |
| **Sycophancy / herding** | Models tend to agree with the interlocutor | Concession rate when the peer is *known wrong* (inject a wrong peer) | Independent first opinions, require *new evidence* to change |
| **Position / order bias** | Forced-choice prompts favour first/last option | Swap option order, compare | Second look with reversed order (implemented) |
| **Majority of weak beats strong** | Vote counts heads, not quality | Compare vs best single | Trust weights; route by competence |
| **Cost blow-up** | Each round = more inference | Charged-ms log | Cheap path, round cap, budget |
| **Evaluation illusions** | Tiny N, tuned thresholds, leakage | Held-out conditions, CIs, paired tests | See section 8 |

A recent line of work reports that, on several benchmarks, multi-agent debate does **not** beat simple self-consistency/majority
vote at equal compute (**verify** — search "multi-agent debate vs self-consistency"). Knowing this and designing a
*vote-only baseline* (I did: the "vote only" row) is the staff-level move: **always isolate what the extra machinery adds.**

---

## 7. Real-time and tiny-device engineering (what "FDE edge-AI" interviewers care about)

| Concept | One-line explanation | In this repo |
|---|---|---|
| **Latency budget / anytime algorithm** | Return the best answer available by the deadline; degrade, don't overrun | `budget.py`, `degraded` flag |
| **Graceful degradation** | Skip debate/escalation when time is short, and *say so* | moderator, `min_debate_budget_ms` |
| **Newest-frame-wins queue** | Drop stale frames; latency matters more than completeness | `realtime.py` |
| **Temporal cache** | Don't re-ask about the same object in the next frame (IoU + appearance + TTL) | `TemporalCache` |
| **Progressive completion** | A degraded answer isn't cached, so the next frame retries | `_process` |
| **Quantisation trade-offs** | Measured: int8/fp16 vision encoder doesn't run on the CPU provider; q4 decoder 11.7 ms/token vs 41 fp32; bnb4 was *slower* | docs/BENCHMARKS |
| **Amdahl / parallel efficiency** | 8 threads: 2.9× faster for 2.7× the CPU (~36 % efficiency) → on a shared device, fewer threads | `scripts/thread_sweep.py` |
| **Tail latency (p95/p99)** | Averages hide the deadline misses that matter | `summary()` |
| **Emulating a small CPU** | Pinning to N logical CPUs is *not* an ARM/NPU: frequency, cache, memory differ — say "emulation" | `stream --cpus 2` |

**Say it like this:** "On the target hardware I'd budget the vision encoder first — it's about 600–1100 ms per crop here and dominates everything — so the product decisions are: crop count cap, cache TTL, and a deadline."

---

## 8. Evaluation methodology (this is where staff-level is judged)

* **N = 42, a handful of real objects, one labeller, synthetic items that favour the pixel agent.** State it up front.
  Differences of 1–2 items are noise. 95 % Wilson interval at p = 0.9, N = 42 is roughly ±9 points.
* **Paired comparison:** when two systems are tested on the *same* items, use McNemar (count only the items where they differ),
  not two separate accuracies.
* **Hold out the conditions you tune on:** thresholds were chosen on `dark`/`fog`; `dark_h`/`fog_h` are held out — and the
  held-out mild fog was *not* detected by the quality heuristic. Report that failure; it is a finding.
* **Baselines that isolate each ingredient:** single expert → dense ensemble → sparse top-k → +input-aware gate → vote-only vs
  debate. Each arrow answers one question.
* **Real data vs data you chose.** My first evaluation used hand-picked crops and synthetic shapes. On **real COCO images** (N = 59, boxes from the
  detector, colour from human captions) the result flipped: best single VLM 0.93, all-3 vote 0.97, top-2 vote-only 0.75, top-2 **with debate 0.63**.
  The pixel agent is 0.42 on real scenes (its box contains sky and road) but the gate trusted it (prior 0.85 set on easy data), and its confidence is uninformative
  (0.72 right vs 0.67 wrong). Use paired tests: top-2 mixtures vs the best VLM p < 0.01; debate vs vote-only 8 lost / 1 gained, p = 0.04. See `data/README.md`.
* **Leakage / contamination:** I had an actual bug where a cache keyed on Python's `id(image)` let a *new* frame inherit the
  *previous* frame's image-quality score (ids are recycled after an array is freed). It silently corrupted the experiment
  (debate looked 12 points worse than vote-only until fixed). Lesson to tell in an interview: **"A surprising result is a bug until proven otherwise — I replayed a single item in isolation, it disagreed with the batch run, and that found the state leak."**
  See `docs/03_WAR_STORY_STALE_CACHE.md`.

---

## 9. Likely follow-up questions (rehearse; full bank in `docs/02_INTERVIEW_QUESTION_BANK.md`)

1. Why is this better than Mixtral-style MoE / why is it *not* the same? (section 1)
2. Your two VLMs share weights' quantisation — why is that a weak diversity source? (section 2.2)
3. How do you know debate helps vs plain voting? Show me the baseline. (sections 6, 8)
4. What happens when the over-confident agent is wrong? (section 5)
5. How do you stop agents herding? (section 4.2 rule 1, 3)
6. What is the latency on a 2-core device, what dominates, what do you cut first? (section 7)
7. How would you learn the router instead of hand-tuning it? (contextual bandit / small classifier on features such as image quality, box size, label; train on ground truth; exploration)
8. How would you scale this to a fleet / production? (observability: the usage log; canary; shadow mode; drift on the quality score)

---

## 10. What to build next to move from "good project" to "staff-level signal"

Ordered by interview value per hour:

1. **Reliability diagram + ECE per agent** (1–2 h) — turns section 5 from words into a figure.
2. **Inject-a-wrong-peer test** (1 h): a scripted agent that is always confident and wrong; measure how often the real agents concede.
3. **Cost–accuracy Pareto plot** across all configs (1 h) — the one chart you'd show on a whiteboard.
4. **Fit the router** as a small classifier on (image quality, box area, label, expert) → expert correct; compare to the hand-built gate.
5. **Real footage run** of `stream` (not replayed stills) and report cache hit rate and p95 latency honestly.

---

## 11. Two-minute and ten-second versions

**10 seconds:** "A sparse mixture of independent agents that debate by exchanging beliefs, with a router for cost, a moderator that returns uncertainty, and a real-time budget — and an honest evaluation of when it does and doesn't help."

**2 minutes:** section 0 + one real transcript (`docs/01_PROTOCOL_WALKTHROUGH.md`) + the limitation you found yourself.

**What not to say:** "it's state of the art", "debate always improves accuracy", "this is production-ready on ARM" (it is an emulation on x86),
"the numbers prove…" with N = 42.
