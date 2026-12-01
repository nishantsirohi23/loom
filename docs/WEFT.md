# Weft: routed entity conditioning for compositional text-to-image generation

A proposal with first results: the kill test (section 6) and partial stage 1 (section 7, which corrects
section 6). Loom (DESIGN.md) stays the baseline.

## 1. The problem it targets

Prompt-following fails on prompts with several requirements, and errors compound. On GenEval 2
(2512.16853, human-judged), the best models get each requirement ("atom") right 67-84% of the time but the
whole prompt right only 14-31%, and 0-4% at 10 atoms. That is worse than independent errors would give
(0.84^10 is about 17%), so the requirements interfere with each other.

Two lines of evidence point at the cause:

- **Leakage through shared conditioning.** Every image token attends to every text token. "Red" can bind to
  the wrong object, and in a text encoder that mixes tokens, the embedding of "square" already carries "red"
  from elsewhere in the sentence. Test-time fixes (Attend-and-Excite, SynGen, DeLeaker, ToMe) patch
  attention maps after the fact.
- **Locality theory.** Bradley (2509.16447, ICML 2026) proves that compositional generation corresponds to
  conditional scores that are local: each output region depends on few pixels and few conditioners. Models
  with local scores generalise to more objects than they were trained on (trained on 1-3 objects,
  generalising to 9). Models without them fail at 2-3. The paper's intervention imposes locality by hand,
  using ground-truth object positions. It names learned or architectural ways to get locality from text as
  open.

Weft makes the conditioning local and entity-bound by construction, learned end to end from the ordinary
denoising loss, with no layouts, masks or boxes.

## 2. The algorithm

### 2.1 Captions as entity units plus a skeleton

Each caption is split into:

- **Entity units** u_1..u_K: one noun phrase with its modifiers ("a small red circle").
- **A skeleton** u_0: the caption with each entity replaced by a pointer token ("[E1] to the left of [E2]"),
  plus anything that is not about one entity (style, scene).

Pointers are random identity vectors r_k drawn from a pool of M (for example 64) and re-shuffled for every
training example. They carry no meaning, only identity, like variables in a program. The same r_k is added
to every token of unit k and used in the skeleton. At scale the split comes from the structured VLM captions
in SCALE_PLAN.md; on our synthetic data it is exact.

### 2.2 Separate encoding

The text refiner encodes each unit on its own (attention is blocked between units), so the embedding of
"square" cannot carry "red" from another unit. The skeleton is encoded with the pointers, so relations
("[E1] left of [E2]") are available to every image token without exposing any entity's attributes.

### 2.3 Routed joint attention (the core)

In every transformer block, each image token i computes a soft assignment over the units, with the units
competing for it:

```
g_i = softmax_k( q_i . key_k / tau )      for k in {none, 1..K}
key_k = W_r [ pooled(unit k) + r_k ],   key_none learned
```

The assignment enters attention as a log-bias on image-to-text logits (and symmetrically text-to-image):

```
logit(image i -> text token j of unit k) += log g_ik
logit(image i -> skeleton token)         += 0          (skeleton is global)
logit(image i -> image j)                 unchanged    (global coherence)
logit(unit k token -> unit k' token)      = -inf for k != k'
```

So an image token receives attribute information only from the unit that won it. "Red" can only colour
regions that the red circle's unit claimed. Image tokens still attend to each other freely, so layout,
lighting and occlusion stay globally consistent.

Three properties follow:

1. **Binding on the direct paths.** Separate encoding closes the text-side path for leakage, and
   competition gates the direct text-to-image path. Information can still spread indirectly through
   image-to-image attention, so this is a strong inductive bias, not a guarantee.
2. **Permutation symmetry.** Units have no order embedding and share all weights, so a prompt with more
   units than seen in training uses the same mechanism. This is the property locality theory says makes
   length generalisation possible.
3. **The router is learned only from the denoising loss.** It cannot cheat by collapsing. Attributes reach
   the image only through units, so a token routed to the wrong unit, or to none, cannot get the information
   it needs and the loss goes up.

### 2.4 Training

The ordinary Loom objective (x-prediction with a velocity loss, logit-normal t), plus:

- **Caption dropout per unit**, not only per caption: each unit is dropped with probability p_u. This teaches
  the model what one entity contributes, and enables 2.6.
- **A light anti-collapse prior** on the batch-average assignment: a small KL toward a uniform share among
  present units. It is used only if the router collapses in practice.
- **Caption-first sampling** carries over unchanged (at the unit level).

### 2.5 Sampling

Standard flow sampling with classifier-free guidance. The unconditional branch drops all units and keeps the
skeleton.

### 2.6 Self-check at the deciding steps (optional)

Attributes are decided at t >= 0.6 (IDEAS.md lesson 2). At that point the router already shows which image
tokens each entity has claimed. If an entity holds almost no tokens it is about to be omitted, and the
sampler raises that unit's guidance weight (per-unit guidance costs one extra pass per flagged unit). This
replaces an external VLM verifier, which the survey found unreliable at high noise and easy to hack, with
the model's own binding state.

## 3. What is new and what is not

| Ingredient | Prior art | Difference in Weft |
|---|---|---|
| Competitive assignment | Slot Attention (2006.15055), Latent Slot Diffusion (2303.10834), SlotDiffusion (2305.11281): slots inferred from images, no text | Units come from the prompt; the image tokens compete for text units |
| Separate phrase encoding | Structured Diffusion Guidance (2212.05032): training-free, no routing | Learned end to end, with routing |
| Restricting text-image attention | TokenCompose (2312.03626): trained with segmentation masks; MaskAttn-SDXL (2509.15357): learned masks on a frozen model; DeLeaker (ICLR 2026): test time | No masks or layouts, trained from scratch, competition across entities |
| Locality for length generalisation | Bradley (2509.16447): hand-imposed from ground-truth positions | Learned from text, no positions given |
| Pointer identities | Binding IDs observed in language models (Feng and Steinhardt, 2023) | Used as an explicit mechanism for relations in generation |

Targeted searches (October 2026) found no paper combining prompt-derived entity units, competitive
per-token routing and from-scratch training. The novelty is the combination and the claim (learned routing
gives compositional and length generalisation in text-to-image), not the parts. This must be re-checked
before any write-up.

## 4. The kill test (one night on the Mac)

**Data: MultiShape**, an extension of ShapeWorld:

- Scenes with 1-6 objects, each with a colour, a shape and an optional size, listed in the caption, with an
  optional relation between two of them.
- Training uses 1-3 objects. Some colour-shape pairs are held out, as in ShapeWorld now.
- The existing programmatic checker (loom/checker.py) already detects every object's colour, shape and
  position.

**Runs:** Loom baseline vs Weft, same size (8.8M vs 9.1M), steps and data. An optional third run,
"units", keeps separate encoding and pointers but removes routing; it separates the effect of
routing from that of shared phrase positions (Loom never sees text positions beyond 3 objects).
Per-unit caption dropout (2.4) is not used here, because a dropped unit would teach the model that
unmentioned objects may appear, which this test scores as an error.

**Code:** `weft/multishape.py`, `weft/model.py`, `weft_exp.py`. Notebook: `colab/weft_t4.ipynb`, built by
`colab/make_weft_notebook.py`. Checked on CPU:
- outputs are identical under any permutation of the units;
- changing one unit's colour leaves every other unit's text features unchanged;
- absent units receive no routing mass;
- the full train, resume, eval and compare chain runs end to end.

**Measures:**

- Prompt-level accuracy at 1, 2, ... 6 objects.
- Per-object accuracy, and the compounding ratio (prompt accuracy vs per-object accuracy to the power N).
- Accuracy on held-out colour-shape pairs.
- Router maps (do units claim their objects?).

**Decision, fixed in advance:**

- **Continue** if Weft matches the baseline on 1-3 objects (within 2 points) and beats it by 15 or more
  points at 5 objects, or keeps compounding at or better than independence.
- **Kill** if the router collapses, or there is no gain beyond 3 objects.
- **If it passes:** faces (attributes as units; hair, hat, glasses and mouth are local), then the ImageNet
  and phase-1 text-to-image plan.

## 5. Risks

- **Free-form captions.** Natural captions do not always split into clean entities. This depends on a VLM's
  structured captions; parse errors become binding errors.
- **Interacting entities.** Some attributes are about the interaction ("a man holding a red umbrella"). The
  skeleton carries the verb, but entities that physically overlap compete for the same tokens. A token
  should be able to belong partly to two units, which the softmax allows.
- **Global attributes.** These (lighting, style, age of a single person) belong in the skeleton. Choosing
  what counts as an entity is a design decision.
- **Counting.** Counting ("three red circles") is one unit claiming several regions. Weft does not by
  itself teach the model to count.
- **The theory's gap.** Locality theory explains generalisation in small controlled settings. Whether it
  holds at text-to-image scale is exactly what is uncertain.

## 6. Results of the kill test (Colab T4, fp32, 12k steps each, 100 prompts per row)

**Note (2026-10-25):** these numbers reproduce exactly when the checkpoints are re-scored, but this Loom run
is not typical: in later runs Loom scores 58-88% on held-out pairs. See section 7 before quoting this table.

Prompt-level accuracy (object recall in brackets). Training used 1-3 objects and no held-out pairs.

| Prompt | Loom, w = 3 | Weft, w = 3 | Loom, w = 1 | Weft, w = 1 |
|---|---|---|---|---|
| 1 object | 97% (97%) | 100% (100%) | 98% (98%) | 100% (100%) |
| 2 objects | 88% (95%) | 92% (98%) | 89% (96%) | 91% (97%) |
| 3 objects | 71% (92%) | 80% (95%) | 74% (92%) | 73% (92%) |
| 4 objects | 56% (90%) | 57% (96%) | 37% (84%) | 61% (91%) |
| 5 objects | 34% (83%) | 38% (91%) | 12% (74%) | 27% (83%) |
| 6 objects | 3% (72%) | 27% (87%) | 0% (65%) | 9% (77%) |
| Held-out colour-shape pairs (2-3 objects) | 8% (61%) | **82% (96%)** | 1% (56%) | **70% (90%)** |

Swap rate (right colours and shapes, wrong pairing) was 0% for both at 2-3 objects.

**Against the rule fixed in advance:**

| Criterion | Result |
|---|---|
| 1-3 objects within 2 points of Loom | Pass: equal or better |
| +15 points at 5 objects (w = 3) | Fail: +4, within noise (about ±5 points per row). At w = 1 it is +15 |
| Compounding at or better than independent errors | Fail: Weft still falls faster than independence |

Not killed and not a clean pass. The length-generalisation gain is real only at 6 objects (w = 3) and
4-5 objects (w = 1).

**The striking result is compositional generalisation.** On colour-shape pairs never seen in training,
Weft gets 82% against Loom's 8%. Loom draws the held-out colour on a familiar shape (cyan circle for
"cyan square"). This was a supporting criterion, not the primary one.

**Open question:** without the "units" ablation it is unknown whether routing or the separate,
position-shared phrase encoding causes the gains.

## 7. Stage 1 results (partial, 2026-10-25)

**Setup** (PAPER_PLAN.md stage 1). 15 Colab T4 sessions; 9 finished (18
jobs), 6 stopped with errors and are to be rerun. Every model trained from scratch for 12k steps with the same
code (hashes in PAPER_PLAN.md stage 1b) and was scored with the improved checker on 2,800 prompts (300 per
object count 1-6, plus 1,000 with held-out pairs) at w = 1 and 3, then scored a second time with different
sampling noise. Finished seeds: Loom 0-4; units and Weft 1, 2, 5, 7; compose (Composable Diffusion
baseline) 0-4. Raw results and the combined report: `runs/weft_stage1/` (`STAGE1_RESULTS.md`).

### 7.1 Section 6 reproduces exactly, but its Loom run is not typical

The original seed 0 checkpoints, re-scored with today's code on the Mac:

- **Loom:** with the old checker, every number in section 6 comes back exactly (w = 3: 97 / 88 / 71 / 56 / 34 / 3%
  and 8% held-out; w = 1: 98 / 89 / 74 / 37 / 12 / 0% and 1% held-out). With the new checker held-out is 0% on
  section 6's prompts and 1.9% on stage 1's. Every held-out prompt failed the same way: the new colour drawn
  on a shape seen with that colour in training (the new checker reads cyan triangle for "cyan square", yellow
  triangle for "yellow circle", purple circle for "purple triangle"; section 6's "cyan circle" example came
  from the old checker).
- **Weft:** 79% held-out with the old checker on section 6's prompts (82% reported), 86% with the new one,
  90.7% on stage 1's prompts.

So section 6 measured those two runs correctly. But that Loom run was one where every held-out pair failed;
new Loom runs score 58-88% (below). "82% vs 8%" is not Weft's effect.

### 7.2 Main results (w = 3, mean ± SD over seeds)

| Prompt | Loom (5 seeds) | units (4) | Weft (4) | compose (5) |
|---|---|---|---|---|
| 1 object | 100.0 ± 0.0% | 100.0 ± 0.0% | 99.9 ± 0.2% | 34.9 ± 3.4% |
| 2 objects | 96.1 ± 1.4% | 95.2 ± 1.2% | 93.2 ± 2.7% | 43.9 ± 4.8% |
| 3 objects | 84.3 ± 4.9% | 86.2 ± 2.8% | 84.9 ± 2.9% | 28.5 ± 2.9% |
| 4 objects | 68.9 ± 3.8% | 67.2 ± 1.8% | 63.5 ± 2.6% | 8.1 ± 1.8% |
| 5 objects | 35.3 ± 8.8% | 40.3 ± 1.9% | 42.8 ± 1.6% | 1.0 ± 0.7% |
| 6 objects | 13.1 ± 7.8% | 24.1 ± 3.4% | 26.7 ± 3.9% | 0.1 ± 0.1% |
| Held-out pairs (2-3 objects) | 71.3 ± 13.1% | 81.2 ± 5.8% | **88.3 ± 2.3%** | 6.8 ± 3.4% |

At w = 1, held-out pairs: Loom 51.2 ± 16.9%, units 56.7 ± 12.5%, Weft 78.8 ± 5.8%. Swap rate (right colours
and shapes, wrong pairing) was 0% on held-out prompts for Loom, units and Weft.

**Against the stage 1 rule:** not decidable yet (only seeds 1 and 2 have all three models). Weft minus units on
held-out pairs, per paired seed at w = 3: +13.0, +13.4, +0.1, +1.7 points (mean +7.1, SD 7.1), short of the
+10-point, 2-SD bar. At w = 1: +30.8, +36.1, +9.5, +12.2 (mean +22.1, SD 13.3).

### 7.3 Per-pair collapse (found after looking at the data)

Accuracy on held-out prompts containing each pair, w = 3, new checker, stage 1 prompts (about 333 per pair):

| Run | cyan square | purple triangle | yellow circle |
|---|---|---|---|
| Loom, original seed 0 (section 6) | **5.9%** | **0.0%** | **0.0%** |
| Loom seed 0 | 80.6% | 80.5% | 83.4% |
| Loom seed 1 | 86.1% | **0.3%** | 89.6% |
| Loom seed 2 | 83.3% | 90.5% | **10.4%** |
| Loom seed 3 | 83.3% | 92.6% | 89.1% |
| Loom seed 4 | 85.5% | **26.6%** | 90.5% |
| units seeds 1, 2, 5, 7 | 84.6-88.6% | 51.8-91.1% | 55.6-88.2% |
| Weft, original seed 0 (section 6) | 89.8% | 92.9% | 89.3% |
| Weft seeds 1, 2, 5, 7 | 85.2-90.1% | 84.0-92.6% | 86.4-90.8% |

Loom learns each held-out pair either well (80-93%) or not at all (0-27%), and which pairs fail differs by
run: 4 of 6 Loom runs collapse (below 50%) on at least one pair, 6 of 18 run-pair cells. units never falls
below 50% but dips to 52-56% twice. Weft stays at 84% or above on every pair in all 5 runs. Loom seed 0 here
and the original seed 0 used the same code and seed and still differ completely, most likely because small
GPU numerical differences make two runs drift apart over 12,000 steps.

This suggests routing makes compositional generalisation *reliable* rather than better on average. It was
noticed after looking at the data, so it is a hypothesis until the pre-registered test on fresh seeds
(PAPER_PLAN.md stage 1b) confirms it.

### 7.4 Length generalisation comes from separate encoding, not routing

At 5 and 6 objects units and Weft are close (40.3 / 42.8% and 24.1 / 26.7%) and both beat Loom (35.3% and
13.1%). Routing adds nothing measurable there beyond separate, position-shared phrase encoding, which answers
section 6's open question for length (not for held-out pairs). At 4 objects Weft is slightly behind
(63.5% against Loom's 68.9%).

### 7.5 Routing accuracy: the locality is soft

Share of each found object's image tokens routed to that object's own unit at t ≈ 0.6 (Weft, 4 seeds, w = 3):
76% at 1 object, 58% at 2, 52% at 3, 46% at 4, 40% at 5, 39% at 6, and 55% on held-out pairs. (Check on
perfect maps: 0.97 perfect, 0.35 random, 0.00 when every object goes to the wrong unit. Tokens whose
strongest unit has less than 0.3 of the routing weight count as unrouted.) Units claim their objects only
partly, and less as objects are added: not the clean assignment section 2.3 describes. Whether sharper
routing would help is open.

### 7.6 Seed spread against sampling noise

Held-out pairs, w = 3, spread across training seeds against sampling noise (the same checkpoint scored twice):
Loom 13.1 against 0.6 points, units 5.8 against 0.8, Weft 2.3 against 0.8, compose 3.4 against 1.1. The
differences between runs are real; more seeds help far more than more prompts.

### 7.7 The Composable Diffusion baseline is not fair yet

`compose` (Loom trained on one-object captions; per-object predictions combined at sampling, Liu et al. 2022)
never learns "only these objects": 65% of its 1-object images and 81% of its held-out images contain extra
objects, so its strict accuracy is 35% at 1 object and 7% on held-out pairs. Even ignoring extras, it finds
only 56% of the requested objects on held-out pairs (Weft 97%). It needs a fairer design, or a score that
ignores extra objects, before it goes in a paper; it is left out of stage 1b.

### 7.8 What changes

- "82% vs 8%" (section 6) is one unusual Loom run, not Weft's effect.
- On average, Weft leads units by 7 points on held-out pairs at w = 3 (4 seeds), short of stage 1's bar;
  stage 1 is not decided until the remaining sessions finish.
- New candidate claim: routing prevents per-pair collapse. Pre-registered as PAPER_PLAN.md stage 1b (seeds
  8-19, one-sided Fisher exact test, fixed before any of those runs).
- Generalising to more objects comes from separate phrase encoding, not routing.
