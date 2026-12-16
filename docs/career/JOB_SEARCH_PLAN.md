# Job-search plan — staff machine vision / VLM / perception  &  forward-deployed edge-AI

*Prepared 2026-12-17. Live postings were pulled that day from public job-board APIs (Greenhouse, Lever, Ashby) for 14 companies — **not** from LinkedIn, and compensation figures below are rough estimates I could not verify live. Re-run `python scripts/find_jobs.py` weekly; postings disappear.*

## 1. Straight answer on “one month”

* **Realistic goal for 4 weeks:** be **in interview loops** for 4–8 well-matched roles, with a polished project, a tailored résumé and rehearsed stories. Offers usually come **4–10 weeks after first contact**, so the offer itself may land in February; that is normal, not failure.
* **Start applying this week**, not at the end of the month. Interviews are the long pole; preparation continues *while* the pipeline fills.
* **Calendar effect:** late Dec–early Jan is slow in Europe (holidays); recruiters answer again from ~6 January. Use the quiet days for the gaps in section 6 and for outreach drafts; send applications now so they are in the queue.
* Your strongest asset is **8 years from raw sensor to safety-constrained SoC**; the project's job is to show you are current in VLM/agentic work and can *measure and decide*. Lead with both.

## 2. Roles to search for (titles that match your profile)

| Track | Titles to search | Keywords inside postings |
|---|---|---|
| **Staff / principal machine vision & perception** | Staff/Principal ML Engineer – Perception · Staff Computer Vision Engineer · Perception Tech Lead · Sensor Fusion Engineer · Autonomy Performance Lead | multi-sensor fusion, BEV, tracking, radar, camera, 3D vision, validation, safety |
| **VLM / multimodal** | Applied Scientist/Engineer – Multimodal · VLM Engineer · Vision-Language Engineer · Embodied AI | VLM, vision-language, multimodal reasoning, distillation, evaluation |
| **Edge / on-device AI** | Edge AI Engineer · On-device ML Engineer · Inference/Model-Optimisation Engineer · Embedded ML | ONNX Runtime, TensorRT, quantisation, NPU, latency, C++ |
| **Forward-deployed** | Forward Deployed Engineer / AI Engineer · Deployment Strategist · Solutions Architect (vision/edge) · Customer Engineer | customer-facing, prototyping, integration, on-prem/edge, agentic |

## 3. Live postings snapshot (Europe/remote unless stated) — with an honest fit

Fit scale: **A** = apply now, strong match · **B** = realistic stretch, apply with a tailored story · **C** = long shot or different skill centre.
Full list: [live_roles_europe_2026-12-17.csv](live_roles_europe_2026-12-17.csv).

| Company | Role | Where | Fit | Why / what to emphasise | Link |
|---|---|---|---|---|---|
| **Helsing** | Multimodal Sensing and Fusion Engineer | Berlin · London · Munich | **A** | Camera + radar fusion, tracking, sensor-level knowledge is your résumé headline | https://jobs.ashbyhq.com/Helsing/edcf59bd-af9b-4b42-b73a-a8650f26bc74 |
| **Helsing** | Staff AI Research Engineer – 3D Computer Vision | Munich · Berlin · London · Paris | **B** | Staff title and 3D vision (your PointNet radar work, depth-based synthetic data); expect a research-leaning bar | https://jobs.ashbyhq.com/Helsing/edee8169-796f-400a-9ab1-ac968f71e614 |
| **Wayve** | Tech Lead – Autonomy Performance, Robotaxi | London | **A/B** | Automotive perception validation and performance; your ADAS/L3-testing background | https://jobs.ashbyhq.com/wayve/e457992b-17a7-44eb-8e08-0482a5632386 |
| **Palantir** | Forward Deployed AI Engineer | London | **A/B** | FDE title; build-with-customer, data + AI; heavy coding and decomposition interviews | https://jobs.lever.co/palantir/ff1029bd-bb6d-4d78-a03e-5f9744d0b798 |
| **Palantir** | Forward Deployed Software Engineer | London · Munich | **B** | Same loop; Munich is the German option | https://jobs.lever.co/palantir/a8eb96f4-e39b-4c0f-b42e-610165b88f34 |
| **OpenAI** | Forward Deployed Engineer | London · Munich · Paris · Zurich · Dublin | **B** | Customer-facing LLM/agent deployments; use your agent loop, evaluation thinking and measured trade-offs; less edge-vision | https://jobs.ashbyhq.com/openai/05223b5a-5ff1-4fe7-9f97-4ef7fc68b8ef (Munich) |
| **Anthropic** | Forward Deployed Engineer | London · Paris · Munich | **B** | Same pattern; strong emphasis on reliability and evaluation | https://job-boards.greenhouse.io/anthropic/jobs/5391016008 (Munich) |
| **Cohere** | Forward Deployed Engineer, Agentic Platform (Europe) | Europe | **B** | “Agentic” matches this project directly | https://jobs.ashbyhq.com/cohere/2d256112-b336-4539-8133-a0bf7f6698f0 |
| **Perplexity** | MTS, AI Inference Engineer | London | **C/B** | LLM serving (CUDA, vLLM-style); your ONNX/KV-cache loop is relevant but the stack differs | https://jobs.ashbyhq.com/Perplexity/e4777627-ff8f-4257-8612-3a016bb58592 |
| Scale AI | Forward Deployed roles | London | **C** | Mostly product/full-stack flavour | see CSV |
| *Reference (US relocation/visa)* | Zoox Sr Staff MLE – Perception (Boston/Foster City) · Torc Staff MLE BEV/multimodal perception & Sr MLE VLM (US remote) · Palantir Edge AI Systems / Tactical Edge (US) | US | — | Excellent match in content; relevant only if you would relocate to the US | find via `scripts/find_jobs.py --all-regions` |

**Reading the list honestly**
* The *closest* matches to “staff machine vision / perception” are the **defence-tech and autonomy** companies (Helsing, Wayve), not the LLM labs.
* The **FDE** openings at Palantir / OpenAI / Anthropic / Cohere are mostly **software + LLM application** roles; your edge-vision depth is a differentiator but you will be tested on general coding, API/system design and customer scenarios.
* **Defence employers** (Helsing, Palantir government roles): ask early about security-clearance/nationality requirements and make sure you are comfortable with the mission. Some “UK Government” roles typically require clearance eligibility.
* Not covered by this snapshot (check their careers pages manually): **Axelera AI, Hailo, Prophesee, Mistral, Hugging Face, Quantum Systems, NVIDIA, Qualcomm, Arm, Mobileye, Bosch, ZF, Valeo, ASML, Zeiss, Siemens, Aumovio-type automotive suppliers.** Edge-AI chip companies and automotive Tier-1s are likely the *highest probability* matches for your sensor-to-silicon background even if the headline pay is lower than the frontier labs.

## 4. Where the money is (qualitative, plus unverified ranges)

| Tier | Typical employers | Pay character |
|---|---|---|
| 1 | Frontier AI labs and Palantir-style FDE roles (European offices), top defence-tech scale-ups | Highest cash + equity; hardest and longest interviews |
| 2 | Autonomy / robotics / chip companies (Wayve, Helsing, Nvidia, Qualcomm, Mobileye, Axelera-type) | Strong; equity at scale-ups; staff titles available |
| 3 | Automotive Tier-1s and industrial vision | Stable, lower cash; strong for your background; best visa/relocation support |

*My rough, unverified European ranges for total yearly cash (check levels.fyi, Glassdoor, recruiters before negotiating):* senior perception/ML at Tier-1/industrial ≈ **€85–125k**; staff at scale-ups/defence-tech ≈ **€120–180k plus equity**; frontier-lab/Palantir-style FDE in Europe can be **materially higher** with equity. Switzerland and London are typically above Germany/Netherlands. Treat these as order-of-magnitude, not offers.

**Relocation basics (verify the current rules):** the **EU Blue Card** (Germany, Netherlands and others) generally needs a recognised degree plus an offer above a national salary threshold; the UK uses the **Skilled Worker** route with sponsorship. Ask every recruiter on the first call: *“Do you sponsor and relocate?”*

## 5. Four-week schedule (from 17 Dec; ~6 focused hours/day)

| Week | Dates | Build | Apply / network | Interview prep |
|---|---|---|---|---|
| **1** | 17–23 Dec | Run a **real YOLO** through the pipeline (README step 4); fill the detector rows in `docs/BENCHMARKS.md` | Rewrite résumé (section 7). Apply to the **A/B** roles above (≈10). Message 10 people (section 8). | Re-read notes 01, 05, 06; do questionnaire §B and §C aloud |
| **2** | 24–30 Dec (holidays) | Build the **C++ binary** (`cpp/README.md`); compare `--bench` with Python | Edit LinkedIn; draft referral messages; shortlist 20 more roles incl. chip / Tier-1 careers pages | Coding: 2 medium problems/day (Python + C++). Questionnaire §A, §D, §E |
| **3** | 31 Dec–6 Jan | One **device run** (Raspberry Pi or Jetson) with the same table, **or** a public labelled set → accuracy per question type | Follow up; apply to batch 2; first recruiter calls | ML system-design practice (2 designs) + §F; mock interview #1 |
| **4** | 7–13 Jan | Polish README + diagrams (`blockgram.drawio`); 3-minute demo video | Interviews start; keep the tracker current | §G (FDE) or §H (Staff) depending on loops; mock interview #2; negotiation notes |

**Daily template:** 2 h build/measure · 1.5 h coding or system design · 1 h applications + outreach · 1 h aloud-practice from the questionnaire · 0.5 h reading/notes.

## 6. The three gaps that matter most (close these, in this order)

1. **Run a real detector** and report latency/accuracy rows — right now the detector half is verified only with a synthetic ONNX graph.
2. **One real device number** (Pi/Jetson) or at least the C++ binary built and benchmarked — it turns “edge AI” from a claim into evidence.
3. **A small evaluation set** (public images, 30–50 crops) with accuracy per question type — hiring managers for Staff roles ask “how do you know it works?”

## 7. Résumé: two headline variants

*Edge / forward-deployed:* “ML engineer with 8 years taking vision models from raw sensor data to safety-constrained SoCs. Recently built an offline agentic detector + VLM system on ONNX Runtime (Python + C++) with measured latency/precision trade-offs.”

*Staff perception / VLM:* “Perception and sensor-fusion engineer (camera + radar, tracking, trajectory prediction) with 8 years on production ADAS. Built and benchmarked a KV-cache VLM inference stack on ONNX Runtime; led measurement-driven design decisions (mixed-precision quantisation, 3.5× faster decode).”

Fix before sending: put the **real end date** of your current role; clarify the “20–30 ms → 3–4 ms” ONNX claim with before/after numbers; add 2–3 *quantified* impact lines; remove long keyword lists and school-level awards; keep employer-confidential detail out of the project.

## 8. Outreach template (short, specific)

> Hi *Name* — I'm a perception/edge-AI engineer (8 yrs, camera+radar fusion to SoC deployment). I built an open project that runs a detector + a 256M VLM fully on ONNX Runtime with measured latency/quantisation trade-offs *(link)*. I'm interested in *role* at *company* — would you be open to a 15-minute chat about the team's perception stack?

Send to: the hiring manager, an engineer on the team, and a recruiter — each with a different first line. Track everything:

| Company | Role | Link | Applied | Contact | Referral? | Stage | Next action | Notes |
|---|---|---|---|---|---|---|---|---|

## 9. What to prepare per loop type

| Loop | Typical rounds | Prepare with |
|---|---|---|
| FDE (Palantir/OpenAI/Anthropic/Cohere) | recruiter → coding → decomposition/system design → customer scenario → values/behavioural | questionnaire §G, §C, §F; practise explaining trade-offs to non-experts |
| Staff perception (Helsing/Wayve/Tier-1/chip) | recruiter → technical deep-dive on past work → coding → ML system design → leadership | questionnaire §A, §B, §D, §H; your Continental stories (no confidential detail) |
| Edge / inference | C++ or Python coding → inference/quantisation deep-dive → system design | questionnaire §D, §E, §F; `docs/BENCHMARKS.md` |

## 10. Next concrete actions (today)

1. Export `yolov8n.onnx` (README step 4) and run `python -m edgevlm run --image ...\image_1.jpg ...`.
2. Apply to **Helsing – Multimodal Sensing and Fusion**, **Wayve – Autonomy Performance**, and **Palantir – FDE (London/Munich)**.
3. Open `blockgram.drawio` in VS Code and rehearse each page for 90 seconds.
4. Start the daily questionnaire practice (3 questions/day).

*I can also draft the tailored cover note and résumé bullets for any specific posting above if you paste the job description.*
