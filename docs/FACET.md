# FACET: Facet-Aware Conditional Equalisation with Timed guidance

A proposal, not a result. Every part below is untested. Loom (DESIGN.md) stays the baseline.

## Why it exists

Our experiments left one failure unsolved: rare attribute combinations ("young man with a bald head", "young woman with gray hair"). The two things that helped each had a cost:

| Fix | Gain | Cost we measured |
|---|---|---|
| Plain guidance (w = 3) | Adherence 42% to 83% | Pushes every attribute at every step, so images become exaggerated (distance to real photos 13.7 to 26.3) |
| Image-level rebalancing | Young bald men 15.6% to 87.5% | Changes the base rate of attributes the prompt does not mention (unprompted hats appeared more often) |

FACET targets both costs: equalise rare combinations without touching what the prompt leaves unsaid, and push on each attribute only at the moment the model decides it.

## The algorithm

### Part 1. Specification-first sampling (training data)

Every training image has a structured description (facet -> value). Instead of drawing images and then writing captions, draw the caption first:

```
1. draw a specification s (a set of facet = value pairs; random size, as in Loom's mixed-length captions)
   from a tempered balanced distribution   q(s) proportional to n(s)^(-alpha)
   where n(s) = number of training images that satisfy s   (alpha = 0 natural, alpha = 1 uniform)
2. draw one image uniformly from the images that satisfy s
3. render a caption that states exactly s, nothing more
```

**Property.** For every caption, the images the model sees are an unbiased sample of the images matching that caption, so p(image | caption) is exactly the data's. Only how often each caption is practised changes. Facets the caption does not state keep their natural conditional rates.

Image-level rebalancing (what we ran) instead re-weights whole images by their full attribute group. For a caption that does not mention hats, that distorts p(hat | caption), which is the side effect we saw.

### Part 2. Facet decision windows (measured once, after training)

Each facet is decided at its own noise level; we measured that hats are decided in the noisiest steps. Find each facet's window automatically:

```
for each facet f, over a probe set of captions c and noise levels t:
    D_f(t) = mean || x_hat(x_t, t, c) - x_hat(x_t, t, flip_f(c)) ||^2 / || x_hat(x_t, t, c) - x_hat(x_t, t, null) ||^2
W_f = the noise levels where D_f(t) >= 0.5 * max_t D_f(t)
```

`flip_f(c)` changes only facet f, so D_f(t) is how much the model's prediction depends on f at noise level t. A high value means the facet is being decided there.

### Part 3. Windowed per-facet guidance (generation)

```
x_hat = x_c + (w_base - 1)(x_c - x_null)                               # mild global guidance, w_base about 1.5
      + sum over stated facets f:  1[t in W_f] * w_f * (x_c - x_flip_f(c))   # push on f only inside its window
```

Each facet gets a push away from its own minimal edit, only while it is being decided, and nothing afterwards. Extra cost: one more network call per facet, only inside that facet's window (batched with the others).

**Why it might work where our earlier attempt failed.** Wrong-caption guidance applied at every step to every facet over-drew objects and cost 4 to 14 points. Restricting each push to its decision window removes most of that overshoot, and keeping the global term mild keeps the realism of w around 1.5 instead of 3.

### Part 4. Window-focused training (optional)

When the sampled specification is rare, draw the training noise level t from the union of its facets' windows more often, so learning is spent where those facets are decided.

## Novelty status (evidence, not proof)

| Part | Closest prior work found | Difference |
|---|---|---|
| 1. Specification-first sampling | Class-balanced sampling (single class labels); JoyAI-Image (2605.04128, tag-based rebalancing of images); CBDM (CVPR 2023) and Oriented Calibration (ICLR 2024), both single-label | Balances partial, structured captions while keeping p(image given caption) exact |
| 2. Decision windows from flip sensitivity | Temporal Concept Dynamics (2512.08486) probes when concepts commit by switching prompts mid-sampling, for analysis and editing | A cheap sensitivity measure that feeds generation directly |
| 3. Windowed per-facet guidance | Semantic Guidance Tuning (2312.15964, per-concept gating with fixed warm-up); Dynamic Negative Guidance (ICLR 2025); Feedback Guidance (NeurIPS 2025, global scale); guidance interval (2404.07724, one global window) | Per-facet windows found automatically; minimal-edit negatives per facet |
| 4. Window-focused training | Not searched yet | |

About six targeted searches found no exact match for any part. That is evidence, not proof. A deeper search should come before any claim.

## Falsifiable predictions and tests (all runnable on the Mac)

| Test | Cost | FACET predicts | It fails if |
|---|---|---|---|
| Parts 2-3 on the existing 40k face model | About 30-40 min, no training | Better adherence at equal realism than any CFG setting we measured (beats the w = 2 / w = 3 curve) | Its point lies on or below the CFG curve |
| Part 1: retrain 16k steps with specification-first sampling | About 3.5 h | Rare prompts improve about as much as image rebalancing (young bald men well above 15.6%), while the rate of unprompted hats stays at the natural-data level | Rare prompts don't improve, or unprompted hats rise like image rebalancing |

## A correction to an earlier claim

I said rebalancing "amplified one demographic" for young bald men. More precisely, that skew is the composition of CelebA's own young-bald-men photos. Rebalancing made the model actually draw that group (before, it drew older bald men instead). Specification-first sampling keeps the data's p(image given caption) exactly, so it will not remove that skew either; only more diverse data can.

## Result of the parts 2-3 test (40k face model, 500 held-out prompts x 2 seeds)

Decision windows measured (t = 1 is pure noise): hair colour 0.88-1.0, hat and glasses 0.83-1.0, age 0.78-1.0, smiling and beard 0.68-1.0, gender 0.63-1.0. Every attribute is decided in the first, noisiest part of sampling, and every window starts at t = 1.

| Setting | All attributes correct | Distance to real photos (lower = more realistic) |
|---|---|---|
| Plain guidance w = 1 | 47.5% | 13.9 |
| Plain guidance w = 1.5 | 69.9% | 16.2 |
| Plain guidance w = 2 | 80.0% | 19.2 |
| Plain guidance w = 2.5 | 84.3% | 21.9 |
| Plain guidance w = 3 | 87.0% | 24.3 |
| FACET, base 1.5, per-facet 1.0 | 76.8% | 27.9 |
| FACET, base 1.5, per-facet 2.0 | 73.3% | 34.8 |
| FACET, base 1.0, per-facet 2.0 | 67.3% | 33.2 |
| Ablation: base 1.5, per-facet 1.0, no windows | 79.9% | 38.5 |

**Verdict: parts 2-3 fail.** Every FACET setting lies below the plain-guidance curve: less adherence and less realism than plain guidance at w = 2. The failure condition stated in advance is met.

What the ablation shows: windows do reduce the realism damage of per-facet pushes (distance 38.5 to 27.9 at a 3-point adherence cost), but not nearly enough. Because all windows start at t = 1, windowing cannot spread the pushes out; they all land on the structure-forming steps and add up. Pushing away from minimal-edit captions has now lost to plain guidance in every form tested (shapes, faces, always-on, windowed).

Part 1 (specification-first sampling) is a separate, training-time mechanism and remains untested.

## Result of the part 1 test: caption-first rebalancing (16k steps, alpha = 1, cap 10x)

Final design detail: which facets a caption states follows the natural mention plan of a random image (so unusual facet sets stay as rare as they naturally are), and only the stated facets' values are rebalanced. A first version that chose facet sets independently oversampled a few photos about 400x; this version's most-repeated photo appears 6 times per 20k draws (natural: 3).

**Overall (500 held-out prompts x 2 seeds), same steps and schedule as the natural-data run:**

| Guidance | Natural 16k: all correct / distance | Caption-first 16k |
|---|---|---|
| None | 42.1% / 13.7 | 42.0% / 13.2 |
| w = 2 | 73.7% / 20.2 | 78.5% / 19.1 |
| w = 3 | 82.5% / 26.3 | 86.3% / 25.3 |

With guidance it is 4-5 points better at prompt-following and slightly more realistic: the trade-off curve moved forward at equal training cost, close to the 40k rebalanced model (80.0% / 19.2, 87.0% / 24.3).

**Rare combinations (64 samples, w = 3):**

| Prompt | Natural 16k | Image-rebalanced 16k | Caption-first 16k |
|---|---|---|---|
| young man with a bald head | 15.6% | 84.4% | 73.4% |
| man with blond hair | 32.8% | 75.0% | 71.9% |
| older woman wearing a hat | 40.6% | 20.3% | 43.8% |
| woman with glasses | 100% | 100% | 100% |
| gray-hair prompts | 0% | 0% | 0% (judge blind) |

Prediction 1 holds: most of the rare-combination gain of image rebalancing (with a smaller exposure boost: 1.85% vs 2.49% young bald men in training), without breaking "older woman wearing a hat".

**Unmentioned attributes (prompts stating neither hats nor glasses; real matching photos: hats 3.4%, glasses 9.1%):**

| | Natural | Image-rebalanced | Caption-first |
|---|---|---|---|
| glasses, w = 1 / w = 3 | 0.9% / 1.0% | 3.9% / 0.8% | 5.4% / 6.1% |
| hats, w = 1 / w = 3 | 0.4% / 0.2% | 1.7% / 0.2% | 0.9% / 0.2% |

Prediction 2 could not be tested as stated, because of a confound: all models draw unmentioned attributes far below the real rate. The cause is the captioning policy. The natural caption generator mentions glasses 80% of the time when present, so "not mentioned" nearly always means "absent" in training, and the model learns that. Caption-first draws the mention plan from a different image than the one shown, which breaks that link, so it is the only model that keeps unmentioned glasses near the real rate, even under strong guidance. For hats all models stay low.

**Verdict: part 1 works.** Caption-first rebalancing improves overall prompt-following and realism at equal cost, fixes most rare combinations without the collateral damage of image rebalancing, and stays closest to real frequencies for unstated attributes. The larger lesson: how captions are written (what gets mentioned when) decides how the model treats everything a prompt leaves out.

Caveats: one run per method, 2 seeds; the caption distribution differs slightly from the natural run (mention choices are decoupled from the shown image), which is part of the method but means the gain cannot be attributed to rebalancing alone. Novelty: no exact precedent found in targeted searches; conceptually related to class-balanced sampling.
