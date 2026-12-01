# Idea log: what was tried beyond the Loom baseline, and what happened

Each idea: the mechanism, the closest prior work found, and the measured outcome. Tested on the toy benchmarks in this repo (ShapeWorld, CelebA 64x64 with attribute captions).

| # | Idea | Closest prior work | Outcome |
|---|---|---|---|
| 1 | Binding-margin loss: model must explain an image better under its caption than under a minimal edit | HardNeg-DiffusionITM (2305.16397) | Neutral. Discrimination up (94% vs 86% prefers true caption), generation unchanged (-1.0 to +1.3 points). The gradient mostly degraded wrong-caption predictions instead of improving the true one |
| 2 | Wrong-caption (contrastive negative) guidance | Contrastive Guidance (2402.13490), negative prompts | Harmful: -4 to -14 points (shapes), -0.8 (faces), worse realism |
| 3 | Few-step conversion by self-consistency (shortcut) | Shortcut models (2410.12557) | Collapsed to blur (8% at 4 steps). Fixed by teacher-trajectory targets (80% at 4 steps) |
| 4 | Autoguidance with a quickly trained small model | Autoguidance (2406.02507) | Harmful as tried: over-sharpened artifacts, adherence 36.5% |
| 5 | Joint-attribute score pushed toward the composition of single-attribute scores, weighted by rarity | CoInD (ICLR 2025): same core loss, also on CelebA | Not run: not novel |
| 6 | Model judges itself per attribute and adjusts guidance | Feedback Guidance (NeurIPS 2025), Dynamic Negative Guidance (ICLR 2025) | Not run as such: not novel |
| 7 | FACET parts 2-3: per-attribute guidance inside automatically measured decision windows | Semantic Guidance Tuning, guidance interval | Failed: every setting below the plain-CFG curve (best 76.8% at distance 27.9 vs CFG w=2 80.0% at 19.2). All windows start at t = 1, so the pushes pile up on structure-forming steps |
| 8 | FACET part 1: caption-first rebalancing (choose the caption, then a matching image) | Class-balanced sampling, JoyAI-Image; found later: IMBA loss (2507.13345, online concept-wise equalisation for T2I) and CABS (2511.20643, concept-aware batch sampling) are close prior art | **Works.** At equal training cost: w=2 78.5% vs 73.7%, w=3 86.3% vs 82.5%, slightly more realistic; young bald men 15.6% to 73.4% without breaking other combinations; closest to real rates for unstated attributes |
| 9 | Caption-information timestep sampling: train more where the caption explains the most error | Information-Theoretic Diffusion (2302.03792), adaptive timestep sampling (CVPR 2025) | Premise only partly holds: the caption explains 0.5-7% of error at every level; 53% of training loss already sits at t >= 0.6 vs 75.5% of the caption-removable loss. Expected gain modest; needs a control run against a plain logit-normal shift. Untested |
| 10 | Data-anchored early steps: use the exact caption-conditional data average for noisy steps, hand off to the network when few images contribute | Closed-form diffusion (2023), nearest-neighbour score estimators (2402.08018) | Premise fails: in 12,288 pixel dimensions the data posterior collapses to about 1 image by t = 0.85 (ESS 437 at t = 0.98, 27 at 0.95, 2.7 at 0.90). Attributes are decided at t = 0.6-1.0, where the data answer is a single training photo (copying). At t = 0.98 the network's caption effect is already 86% of the data's (cosine 0.89) |

## What worked

- The Loom core recipe (flow matching, x-prediction, single-stream transformer): 89% on shapes, 87% attribute adherence on faces.
- Teacher-trajectory few-step conversion: 80% at 4 steps vs 18% for the original model at equal cost.
- Data rebalancing plus longer training: young bald men 15.6% to 87.5%, and the whole adherence-vs-realism curve moved forward.
- Caption-first rebalancing (idea 8): the same kind of curve shift at equal training cost, without image rebalancing's side effects.

## Lessons that constrain future ideas

1. Pushing away from wrong captions loses to plain guidance toward the prompt, in every form tried.
2. Every attribute is decided in the noisiest 40% of sampling (t >= 0.6); all decision windows start at t = 1.
3. Under-conditioning happens exactly where the data has no usable average (ESS about 1), so the network must generalise there. There is no shortcut from the raw data at those noise levels.
4. The caption explains only a few percent of the denoising error at any noise level, so conditioning is learned from a weak signal.
5. The biggest gains came from data (balance, training length), not from model or sampler changes.
6. The captioning policy (what gets mentioned when) decides how the model fills in everything a prompt leaves out.
