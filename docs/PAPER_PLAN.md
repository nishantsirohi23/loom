# Weft paper plan

A plan, not a result. Written 2026-10-25. Section 2 is the original seed 0 run; stage 1 results so far
(partial) are in WEFT.md section 7. Nothing here is settled until stages 1 and 1b are done. See WEFT.md for
the method.

## 1. Core claim

**Main claim (if stage 1 supports it):** letting image tokens compete for prompt-derived entity units
("routing"), learned end to end from the ordinary denoising loss with no layouts or masks, gives a
text-to-image model compositional generalisation: it draws colour-shape pairs it never saw in training,
and degrades more slowly as the number of objects grows.

Working title: *Routed entity conditioning: learned locality for compositional text-to-image generation.*

**Which claim we can make depends on the units ablation** (Weft without routing, same separate phrase
encoding and pointers):

| Stage 1 outcome | Claim | Paper |
|---|---|---|
| Weft beats both Loom and units on held-out pairs, beyond seed noise | Routing causes the gain (main claim) | Method paper |
| Units matches Weft | Separate, position-shared phrase encoding causes it; routing adds nothing measurable | Analysis paper on what gives compositional generalisation; weaker novelty (close to Structured Diffusion Guidance, but trained) |
| Gains do not replicate across seeds | None | Stop. Record the result in WEFT.md |

The secondary claim (length generalisation, more objects than trained on) is weaker: seed 0 failed the
pre-set +15 points at 5 objects (+4, w = 3). It stays in the paper only if stage 1 or 2 shows a clear,
seed-robust gain.

**Candidate claim from stage 1 (exploratory, 2026-10-25; WEFT.md section 7):** routing makes compositional
generalisation *reliable*. Loom sometimes collapses on a held-out pair (draws the new colour on a familiar
shape) and which pair varies by run; Weft never did. This was noticed after looking at the data, so it only
counts once stage 1b confirms it on fresh runs.

## 2. Evidence so far

From WEFT.md section 6 (Colab T4, 12k steps, 100 prompts per row, seed 0, old checker):

| Prompt | Loom, w = 3 | Weft, w = 3 |
|---|---|---|
| 1 / 2 / 3 objects | 97% / 88% / 71% | 100% / 92% / 80% |
| 4 / 5 / 6 objects | 56% / 34% / 3% | 57% / 38% / 27% |
| Held-out colour-shape pairs (2-3 objects) | 8% | **82%** |

Not yet used: seed 0's units run (`MyDrive/weft_test/compare_w3.md`), seed 2 (stopped with units at about
11,800 of 12,000 steps, never evaluated).

Checker note: the old `loom/checker.py` misread some squares as circles (95.6-99.2% on perfect renders,
now 99.6-100%). Every number above must be re-scored before it goes in a paper.

**Update after stage 1 (WEFT.md section 7):** re-scoring the original seed 0 Loom checkpoint reproduces this
table exactly (8% held-out with the old checker, 0% with the new one), so the measurement was right. But that
run is not typical: new Loom runs score 58-88% on held-out pairs, because Loom collapses on some pairs in
some runs and not others. The "82% vs 8%" contrast should not be quoted as Weft's effect.

## 3. Experiments

All runs report prompt-level accuracy per object count, object recall, swap rate, the compounding ratio
(prompt accuracy against per-object accuracy to the power N), and held-out pairs, at w = 1 and w = 3.
Error bars: mean and standard deviation over seeds, plus a bootstrap over prompts per seed.

### Stage 1. Settle the claim (MultiShape, this Mac)

| Run | Detail |
|---|---|
| Loom, units, Weft x seeds 0-7 | All trained from scratch with the same code (the earlier seed 0 and 2 checkpoints stay on Drive as a reproducibility check). Run as 15 Colab T4 sessions at the same time, 2 jobs each, main results within 5 hours: `colab/stage1/` (built by `colab/make_weft_jobs.py`), combined by `weft_stage1.py` |
| Re-score everything with the new checker | 700 prompts per model (`weft_exp.py eval`) |
| More test prompts for the key rows | 1,000 held-out-pair prompts and 300 per object count (was 100), to shrink the ±5-point row noise. Each checkpoint is also scored a second time with different sampling noise, to separate sampling noise from seed spread |
| Routing accuracy | For Weft: share of each detected object's image tokens routed to its own unit at t ≈ 0.6 (routes from `weft_exp.generate`, positions from the checker). A number, not just router pictures |
| Composable Diffusion baseline, seeds 0-5 | Loom trained with captions that mention one of the scene's objects; at sampling, combine the per-unit conditional scores (Liu et al., ECCV 2022). The standard score-composition route to attribute composition (`weft_exp.py --model compose`) |

**Decision rule, fixed now** (implemented in `weft_stage1.py`, guidance 3): the main claim survives if, averaged over at least 3 seeds, Weft beats units by at
least 10 points on held-out pairs **and** that gap is larger than 2 standard deviations of the seed spread.
If units is within that margin of Weft, switch to the analysis claim. If Weft's held-out gain over Loom
drops below 20 points, stop.

**Status (2026-10-25):** 18 of 30 jobs done (9 of 15 sessions; the other 6 stopped with errors). Not decidable
yet: only seeds 1 and 2 have Loom, units and Weft all finished. On the 4 paired seeds, Weft minus units on
held-out pairs is +7.1 ± 7.1 points at w = 3, short of this rule's bar. Results: WEFT.md section 7.

### Stage 1b. Collapse-rate test (pre-registered 2026-10-25, before any of its runs)

Stage 1 suggested a different effect from the one stage 1 was designed to test: Loom collapses on some
held-out pairs in some runs, Weft did not (WEFT.md section 7). Because that pattern was found by looking at
the data, it is tested here on fresh runs, with everything below fixed before they start.

**Hypotheses.** H1 (primary): Weft has fewer collapsed runs than Loom. H2 (secondary): Weft has fewer
collapsed runs than units.

**Definitions.**
- *Pair accuracy:* for one run and one held-out pair (cyan square, purple triangle, yellow circle), the share
  of held-out prompts containing that pair (about 333 of the 1,000 in `ms.test_suite(300, 1000)`) that are
  fully correct, at guidance 3, 50 Euler steps, sampling seed = training seed, scored by `loom/checker.py`.
- *Collapse:* pair accuracy below 50%.
- *Collapsed run:* a run with at least one collapsed pair.

**Runs.** Fresh seeds 8 to 19 for Loom, units and Weft: 36 runs, trained and evaluated exactly as stage 1
(12k steps, same flags, `weft_stage1_run.py`). As Colab sessions under 5 hours: 12 sessions of Weft + units
(one seed each) and 6 of Loom (two seeds each), 18 in all. Nothing already observed counts here: the original
seed 0 runs and all stage 1 seeds 0-7 (including stage 1 jobs not yet finished) are exploratory. A failed run
is resumed, never replaced by another seed; a run that cannot be finished is reported as missing.

**Analysis.**
- Primary: one-sided Fisher exact test on collapsed runs, Weft against Loom, α = 0.05.
- Secondary: the same test for Weft against units; collapse rate over all run-pair cells per model (36 each)
  with Wilson 95% intervals; the distribution of each run's lowest pair accuracy.
- Every run is reported.

**Decision.**
- *Reliability claim confirmed* if the primary test gives p < 0.05 **and** Weft has at most 1 collapsed run
  of 12. It becomes the paper's main claim; H2 decides whether it is credited to routing (H2 holds) or to
  separate phrase encoding (H2 fails).
- *Not confirmed* otherwise; the paper falls back to stage 1's outcome.
- Stage 1's mean-based rule above is still reported as written, whatever stage 1b shows.

**Power** (4,000 simulated experiments, one-sided Fisher exact, α = 0.05): with 12 runs per model, 0.95 if
Loom's true collapse rate is 0.67 (as observed, 4 of 6 runs) and Weft's 0.05; 0.75 at 0.5 against 0.05; only
0.37 at 0.4 against 0.1. With 8 runs per model these are 0.74, 0.46 and 0.19, hence 12.

**Code, fixed** (SHA-256, first 16 hex digits; identical to the code the stage 1 notebooks ran):

| File | Hash |
|---|---|
| `weft_exp.py` | c93b6426beb3408f |
| `weft/model.py` | 3f0b440ffcdae5e1 |
| `weft/multishape.py` | 0076acb76208ae89 |
| `loom/model.py` | be8ce380bd15af11 |
| `loom/flow.py` | 837abbdbb8493008 |
| `loom/data.py` | 06725df822257504 |
| `loom/checker.py` | d75ab9915be37017 |
| `weft_stage1_run.py` | 51d2e7b2b483deba |

The analysis script for this test is written and hashed before the sessions start, and must not be changed
after any stage 1b result is seen. The Composable Diffusion baseline is left out until it is fixed (it draws
extra objects; WEFT.md section 7).

**Analysis script, fixed 2026-10-25 before any stage 1b run:** `weft_stage1b.py`, SHA-256
`f3e7716da38e2eb817ca577ba0b4fe7ccd4aae69299c2da825228a8c3f9b7950`. It implements the definitions, tests and
decision above, refuses runs evaluated off-protocol, and lists missing runs. Checked on synthetic results only
(confirmed, Weft collapsing, no difference, missing runs, off-protocol).

**Where the runs execute (decided before any run):** on the Mac (M4 Max, PyTorch MPS) instead of Colab T4s,
through detached queues (`runs/weft_stage1b/queue_phaseA.sh`, then `queue_phaseB.sh` if the interim check
allows; the first queue, `queue.sh`, was stopped at 15:14 while weft_s8 was still training, and that run
continued unaffected), with the same code and flags, into
`runs/weft_stage1b/<model>_s<seed>/`. Stage 1 ran on CUDA; the change of hardware is recorded here as a
deviation from the Colab layout above, not from the test.

**Two phases (amendment, 2026-10-25 15:15, before any stage 1b result existed; only weft_s8 was training).**
To keep the Mac's runs to about 12 hours at a time, the 12 seeds run in two phases:
- *Phase A:* seeds 8-13 (Weft, units, Loom; about 12.5 h on the Mac).
- *Interim check, futility only,* using the collapsed-run counts that `weft_stage1b.py` reports:
  1. Weft has 2 or more collapsed runs: stop. The claim can no longer be confirmed (it allows at most 1 of 12).
  2. Loom has 0 collapsed runs: stop. With Weft at 0, the final test needs at least 4 collapsed Loom runs of 12,
     so all 4 would have to come from the last 6 seeds. (Non-binding.)
  3. Otherwise: phase B, seeds 14-19 (another 12.5 h), then the final analysis exactly as above (12 runs per
     model, one-sided Fisher exact, alpha 0.05).
- *No early stop for success.* Even the strongest phase A result (Loom 6 of 6, Weft 0 of 6, p = 0.0011) does
  not end the test early; it is decided only on all 12 runs. Stopping only for futility cannot raise the
  false-positive rate.
- If the test stops at the interim, the result is reported as "not confirmed (stopped for futility after
  phase A)", with all phase A runs shown.
- The check is automated (written 15:19, before any stage 1b run finished): `runs/weft_stage1b/interim.py`
  (SHA-256 `dc02180f5190013de47d4c4273e1857650a2d5ec2e8cb7851ab2a0277c1d0d80`) applies rules 1-2 with
  `weft_stage1b.py`'s own scoring, and `after_phaseA.sh` starts phase B only if it says continue. Verdict:
  `runs/weft_stage1b/INTERIM.md`.
- **Change at 15:20, still before any stage 1b result existed:** the owner chose to run phase B whatever the
  interim check says, so the Mac is not left idle. The check still runs and its verdict is recorded. Extra
  runs cannot raise the false-positive rate, and the decision rule is unchanged: if rule 1 fires at the
  interim, the final verdict is still "not confirmed" (Weft would already have 2 or more collapsed runs).
  Chain: `runs/weft_stage1b/after_phaseA_all.sh`. After phase B the same chain finishes the stage 1 jobs whose
  Colab sessions failed (Weft and units seeds 0, 3, 4, 6; Loom seeds 5, 6, 7; compose left out), on the Mac,
  into `runs/weft_stage1/`.

### Stage 2. Harder synthetic data and the locality analysis

Only if stage 1 keeps a claim.

| Experiment | Why reviewers will ask |
|---|---|
| More attributes per object: size, texture or pattern | Two attributes (colour, shape) is too easy to dismiss |
| Relations through the skeleton ("[E1] left of [E2]") | Tests that pointers carry relations without leaking attributes |
| Held-out triples, not only pairs (e.g. small cyan striped square) | Composition beyond one missing pair |
| Train on 1-3 objects, test on up to 8-10 | Length generalisation with a real margin |
| Oracle-locality upper bound | Weft with routing replaced by the true object masks from the renderer (Bradley's hand-imposed locality, 2509.16447). Shows how close learned routing gets to perfect locality |
| Locality measurement | How much each output region depends on each unit (gradients or unit ablation), for Loom, units and Weft. Links the result to locality theory |
| Optional: CLEVR | Needs an attribute classifier trained on CLEVR crops to score generations. Only if the 2D results leave reviewers an easy "toy" objection |

**Decision rule:** continue to stage 3 if the stage 1 claim holds on at least two of: more attributes,
relations, held-out triples. Otherwise write it up as a workshop paper and stop there.

### Stage 3. Real data

| Item | Plan |
|---|---|
| Data | COCO plus a larger permissive set (PD12M named in SCALE_PLAN.md, licence to verify). Entity units from captions: first a noun-phrase parser (free), then VLM structured captions for a subset if parse errors dominate (WEFT.md risk 1) |
| Model | Loom at 256px in a pretrained autoencoder's latent space (SCALE_PLAN phase 1), about 100M parameters, frozen pretrained text encoder (informed by the COCO text-encoder A/B) |
| Runs | Loom, units, Weft, 2 seeds each |
| Evaluation | GenEval / GenEval 2 (counts, colours, positions, binding), T2I-CompBench (attribute binding, spatial), FID and CLIP score on COCO val, a held-out-combination test built from captions never seen together |
| Baselines | Loom (joint attention), units (separate encoding, no routing), Composable Diffusion style composition, and published numbers for similar-size models where they exist |

### Things every stage reports
- All runs, including failed ones; the decision rules above are fixed before the runs.
- Training curves, sample grids, router maps.
- Code, data generators, checkpoints and evaluation scripts released with the paper.

## 4. Related work to cover (and the novelty check)

Before writing anything: a systematic search, not the few targeted searches done so far (WEFT.md
section 3). Search terms: entity routing, region-to-token assignment, slot-based text conditioning,
compositional generalisation in diffusion, held-out attribute pairs, attention restriction trained from
scratch. Papers already known, to read closely (names and venues to verify when citing):

| Group | Papers |
|---|---|
| Competitive assignment / slots | Slot Attention (2006.15055), Latent Slot Diffusion (2303.10834), SlotDiffusion (2305.11281) |
| Separate phrase encoding, composition | Structured Diffusion Guidance (2212.05032), Composable Diffusion (Liu et al., ECCV 2022) |
| Attention control for binding | Attend-and-Excite (Chefer et al., 2023), SynGen / linguistic binding (Rassin et al., NeurIPS 2023), TokenCompose (2312.03626), MaskAttn-SDXL (2509.15357), DeLeaker (ICLR 2026) |
| Theory and synthetic studies | Bradley, locality and compositional generation (2509.16447); Okawa et al., compositional abilities on a synthetic task (NeurIPS 2023) |
| Benchmarks | GenEval 2 (2512.16853), T2I-CompBench |
| Binding in language models | Feng and Steinhardt, binding IDs (2023) |

If the search finds prior work with prompt-derived units, competitive per-token routing and
from-scratch training, the paper becomes the analysis paper (or stops).

## 5. Venues and deadlines (to check)

Checked 2026-10-25. Only CVPR's 2027 date is official; the rest are estimates from a third-party tracker
(OpenCurious) based on the previous cycle. Confirm on each official site before planning around them.

| Venue | Deadline | Status | Fit |
|---|---|---|---|
| CVPR 2027 | 16 Nov 2026 AoE (registration 10 Nov) | Official | Too soon: stage 1 alone takes a week, and a main paper needs stages 2-3 |
| ICLR 2027 main | 25 Sep 2026 | Official, passed | n/a |
| ICLR 2027 workshops | Suggested paper deadline 1 Feb 2027; each workshop sets its own. Accepted workshops announced 29 Nov 2026 | Official guidance | **First target** (stages 1-2): pick a workshop on generative models or compositionality once the list is out |
| ICML 2027 | About 22 Jan 2027 (ICML 2026 was 28 Jan) | Estimate | Only if stage 2 finishes early with strong results; otherwise skip |
| ICCV 2027 | About 8 Mar 2027 | Estimate | Too early for stage 3 real-data results |
| NeurIPS 2027 | About 21 May 2027 (NeurIPS 2026 was 6 May) | Estimate | **Main-conference target** (stages 1-3) |
| ECCV | None in 2027 (even years only) | | n/a |

Workshops at CVPR 2027 and ICML 2027 are fallbacks; their paper deadlines are not out yet.

Sources: [CVPR 2027 call for papers](https://cvpr.thecvf.com/Conferences/2027/CallForPapers),
[ICLR 2027 workshop guidelines](https://iclr.cc/Conferences/2027/WorkshopGuidelines),
[ICLR 2027 dates](https://iclr.cc/Conferences/2027/Dates),
[ICML dates](https://icml.cc/Conferences/current/Dates),
[NeurIPS dates](https://neurips.cc/Conferences/current/Dates),
[OpenCurious ICML 2027](https://www.opencurious.com/ai-conference-deadlines/icml-2027),
[OpenCurious NeurIPS 2027](https://www.opencurious.com/ai-conference-deadlines/neurips-2027),
[OpenCurious ICCV 2027](https://www.opencurious.com/ai-conference-deadlines/iccv-2027).

## 6. Compute

Measured on this Mac (M4 Max, 2026-10-25): units 0.183 s/step, Weft 0.201 s/step at the Colab settings
(2.3x faster than a T4), so one 12k-step model takes about 37-40 minutes; evaluating one model (700 prompts,
w = 1 and 3) takes about 1-1.5 minutes.

| Stage | Compute | Where |
|---|---|---|
| 1 | 30 models (Loom, units, Weft x 8 seeds; compose x 6), 12k steps each, plus two scorings per model: 15 sessions x up to 5 h, about 75 T4-hours, all at the same time | Colab, 15 T4 sessions |
| 1b | 36 models (Loom, units, Weft x seeds 8-19): 18 sessions of about 4 h, about 72 T4-hours | Colab, 18 T4 sessions (15 at once, then 3) |
| 2 | Roughly 15-30 Mac-hours: 3 models x 3 seeds x 2-3 dataset variants, larger scenes may need more steps | This Mac (Colab as overflow) |
| 3 | About 100 H100-hours for 3 models x 2 seeds at 100M parameters (SCALE_PLAN's ladder: about 15 H100-hours per 100M model), plus captioning or parsing and evaluation | Rented GPUs or credits; price to check |

## 7. Timeline (from 2026-10-25)

| Dates | Work | Decision |
|---|---|---|
| 26 Oct - 1 Nov 2026 | Stage 1: 15 Colab sessions in one 5-hour window (8 seeds of Loom, units and Weft; 6 of compose), routing accuracy, sampling-noise check. 9 of 15 sessions done on 25 Oct; rerun the 6 failed ones. Then stage 1b: 18 sessions, seeds 8-19 | **D1 (1 Nov):** main claim, reliability claim (1b), analysis claim, or stop |
| 2 Nov - 13 Dec 2026 | Stage 2: harder data, oracle-locality bound, locality measurement. Systematic literature search in parallel | **D2 (13 Dec):** go to stage 3, or workshop paper only |
| 14 Dec 2026 - 31 Jan 2027 | Write the workshop paper (ICLR 2027 workshops, about 1 Feb). Start the stage 3 data pipeline (entity parsing, latent autoencoder, text encoder) | Workshop submitted |
| Feb - Apr 2027 | Stage 3 runs on rented GPUs, evaluation, baselines | **D3 (mid Apr):** results strong enough for a main venue? |
| May 2027 | Write and submit the main paper (NeurIPS 2027, about 21 May, to confirm) | Submitted |

## 8. Risks and where we would stop

| Risk | Effect | Mitigation |
|---|---|---|
| Units matches Weft | Routing is not the cause | Analysis paper instead (section 1) |
| Seed noise swamps the gains | No claim | 3 seeds, larger prompt sets; stop at D1 if it does not replicate |
| Prior work already does this | Novelty gone | Systematic search before writing (section 4) |
| Free-form captions do not split cleanly into entities | Stage 3 binding errors from parsing | Measure parse quality; VLM structured captions for a subset |
| "Toy data" objection | Workshop only | Stage 2 harder data, oracle bound, locality analysis; stage 3 for a main venue |
| Compute cost of stage 3 | Delay | Keep stage 3 at 100M parameters; apply for credits early (SCALE_PLAN) |

## 9. What exists already

- Method and kill-test design: WEFT.md.
- Code: `weft/model.py` (Weft and units modes), `weft/multishape.py` (data, test suite, scoring),
  `weft_exp.py` (train, eval, compare), `loom/checker.py` (programmatic scorer, improved 2026-10-24).
- Notebooks: `colab/weft_t4.ipynb` (seed 0) and `colab/weft_t4_seed2.ipynb`, built by
  `colab/make_weft_notebook.py --seed N --ablation`.
- Results: seed 0 in `MyDrive/weft_test`, seed 2 (incomplete) in `MyDrive/weft_test_seed2`.
