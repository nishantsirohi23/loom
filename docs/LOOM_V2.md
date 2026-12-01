# Loom v2: the complete algorithm

A text-to-image generator: a single-stream transformer trained with clean-image flow matching on
**caption-first sampled data**, with classifier-free guidance and an optional few-step student.
This is the exact recipe behind our best models. Code references point to this repository.

---

## 0. Overview

```
TRAINING
  data:      structured descriptions --caption-first sampler--> (image, caption) pairs        [section 2]
  model:     caption tokens --text refiner--+
                                           +--> single-stream transformer --> clean image x_hat [sections 3-4]
             noisy image x_t --patch embed--+
  objective: velocity-space error of x_hat, logit-normal noise levels                         [section 5]

GENERATION
  noise --(50 Euler steps, classifier-free guidance w)--> image                               [section 7]
  noise --(1-8 steps of the guided few-step student)----> image                               [section 8]
```

## 1. Notation

| Symbol | Meaning |
|---|---|
| `x` | clean image, pixels in [-1, 1] (a latent at scale) |
| `eps` | standard Gaussian noise, same shape as `x` |
| `t` | noise level in [0, 1]; `t = 1` is pure noise |
| `x_t = (1 - t) x + t eps` | the noisy image |
| `c`, `c_null` | caption tokens; the empty caption (just `<bos>`) |
| `f(x_t, t, c)` | the network; predicts the clean image `x_hat` |
| `v = eps - x`, `v_hat = (x_t - x_hat) / t` | true and predicted velocity |
| `w` | guidance scale |

The one-step jump from noise level `t` to `s < t` along the predicted straight line:

```
x_s = (s / t) * x_t + (1 - s / t) * x_hat          (Euler / DDIM step; at s = 0 it returns x_hat)
```

---

## 2. Data: structured descriptions and caption-first sampling

### 2.1 Structured descriptions

Every training image `i` has a structured description `S_i`: facet -> value. On CelebA
(`loom/celeba.py: describe`) the facets are:

| Facet | Values | Notes |
|---|---|---|
| gender | man, woman | always stated |
| age | young, older | |
| expression | smiling, serious | |
| hair | black, blond, brown, gray, bald | only if exactly one colour label (or bald) |
| glasses, hat | true / false | stated as "with glasses" / "without glasses", etc. |
| beard | true / false | men only |
| mouth | open / closed | |
| bangs, lipstick, earrings, tie | true | stated only when present |

At scale, a vision-language model writes this description as JSON (objects, attributes,
relations, counts, visible text, style).

### 2.2 Rendering a caption

```
render(S, mentioned, order, opener):
    adjectives = [S.expression if "expression" in mentioned] + [S.age if "age" in mentioned]
    head       = adjectives + [S.gender]                     # e.g. "smiling young woman"
    clauses    = [clause(f, S[f]) for f in order if f in mentioned and f is not gender/age/expression]
    return opener + " a/an " + head + " " + " and ".join(clauses)
```

`opener` is one of "a photo of", "a portrait of", "a close-up photo of". Example:
`a portrait of a smiling young woman with blond hair and wearing a hat`.

### 2.3 Mention plan: which facets a caption states

`mention_plan(S)`: with probability 0.15 state only the gender; otherwise state each other facet
independently with probability

| age | expression | hair | glasses | hat | beard | mouth | bangs | lipstick | earrings | tie |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.6 | 0.6 | 0.8 if worn, else 0.35 | 0.8 if worn, else 0.3 | 0.5 | 0.3 | 0.5 | 0.4 | 0.3 | 0.5 |

Clause order is shuffled. This gives a natural mix of short and long captions.

### 2.4 Caption-first sampling (the Loom v2 data sampler)

Choose the caption first, then a real image that matches it (`loom/celeba.py: SpecFirstSampler`):

```
precompute V[i, j] = code of facet j's value in S_i (or -1 if the facet is absent)

sample one training example:
    j0        = a uniformly random training image
    mentioned = mention_plan(S_j0)               # WHICH facets: as often as they are naturally stated
    F         = the facets in `mentioned`
    groups    = images that have every facet in F, grouped by their values on F     (cached per F)
    n_g       = size of group g;   N_F = total images valid for F
    p_g       = n_g^(1 - alpha) normalised           # alpha = 1: uniform over value combinations
    repeat:  p_g = min(p_g, cap * n_g / N_F); renormalise       # cap = 10: no image > 10x its natural rate
    g         ~ p
    i         = a uniformly random image in group g
    order     = random permutation of S_i's clause facets
    caption   = render(S_i, mentioned, order, random opener)
    image     = image i, mirrored left-right with probability 0.5
```

**Properties:**
- For every caption, the images paired with it are an unbiased sample of the images matching it,
  so `p(image | caption)` is exactly the data's. Only how often each value combination is
  practised changes (rare combinations up to 10x more often).
- Which facets get mentioned is decided by a *different* image (`j0`) than the one shown (`i`), so
  "not mentioned" no longer implies "absent". Facets a prompt leaves out keep their natural rates.
- Unusual facet sets (for example a man with a beard wearing lipstick) stay as rare as they are
  naturally, so no photo is repeated excessively (most-drawn photo: 6 per 20k draws vs 3 natural).

### 2.5 Caption dropout (for classifier-free guidance)

With probability `p_uncond = 0.1` the caption is replaced by the empty caption `c_null`.

**Recommended fix (v2.1):** draw the image for a dropped caption **uniformly from the whole
dataset** (natural distribution), not from the caption-first sampler. The models trained so far
used caption-first images here, so their no-caption branch learned a rebalanced image mix; this
costs prompt-free FID (see section 10) without helping anything.

---

## 3. Text encoder

**Toy scale (as trained):** word-level tokens over a closed vocabulary (36 words on CelebA),
`<bos>` first, padded to 40 tokens with a key-padding mask. Then:

```
txt = Embedding(ids)                     # (B, L, D)
txt = RefinerBlock(RefinerBlock(txt))    # 2 pre-norm transformer blocks, bidirectional, no time modulation
RefinerBlock(h) = h + Attn(RMSNorm(h));  then  h + SwiGLU(RMSNorm(h))
```

The text tokens are encoded once per prompt and reused at every sampling step.

**At scale:** a frozen open LLM or VLM; concatenate `RMSNorm(h_k) * g_k` over several internal
layers `k` (learned gains `g_k`, initialised small), project to width `D`, then the same 2-block
refiner.

---

## 4. The network, layer by layer (`loom/model.py`)

**4.1 Image tokens** (bottleneck patch embedding):
```
P   = patchify(x_t)                                  # (B, N, 3 p^2), N = (H / p)^2
img = W_2 (W_1 P) + b_2                              # W_1: 3p^2 -> 128 (no bias), W_2: 128 -> D
```

**4.2 Conditioning vector** (shared by all blocks):
```
emb(s)  = Linear(SiLU(Linear([cos(1000 s f_i), sin(1000 s f_i)])))     f_i = 10000^(-i/128), i < 128
c       = emb_t(t)                    (+ emb_d(d) + emb_w(w / 10) in the few-step student, zero-initialised)
mod     = Linear(SiLU(c)) -> (shift1, scale1, gate1, shift2, scale2, gate2), each of size D   (zero-init)
```

**4.3 Positions** (2D rotary embedding):
```
image token at grid cell (r, col)  -> position (r, col)
text token i                       -> position (G + i, G + i)        # G = grid side: on the diagonal
per head: first half of the dimensions rotated by r * theta_j, second half by col * theta_j,
          theta_j = 10000^(-j / (d_head / 4))
```

**4.4 Joint block** (repeated `depth` times over `X = [txt ; img]`):
```
(sh1, sc1, g1, sh2, sc2, g2) = mod + offset_block                # per-block learned offset, init 0
h = RMSNorm(X) * (1 + sc1) + sh1;      X = X + g1 * Attention(h)
h = RMSNorm(X) * (1 + sc2) + sh2;      X = X + g2 * SwiGLU(h)

Attention(h): q, k, v = split(W_qkv h, heads);  q, k = RMSNorm(q), RMSNorm(k)      # QK-norm
              q, k = RoPE(q), RoPE(k);  A = softmax(q k^T / sqrt(d_head) + padding mask);  W_o (A v)
SwiGLU(h)   = W_3 (SiLU(W_1 h) * W_2 h),   hidden width = 8D/3 rounded up to a multiple of 64
```
Gates start at zero, so every block starts as the identity.

**4.5 Output head:**
```
(sh, sc) = Linear(SiLU(c))                                       # zero-init
x_hat    = unpatchify(W_out (RMSNorm(Y_img) * (1 + sc) + sh))    # W_out zero-init
```

**4.6 Sizes used:**

| | Width D | Depth | Heads | Patch | Text length | Parameters |
|---|---|---|---|---|---|---|
| Mac faces (64x64) | 256 | 12 | 4 | 4 | 40 | 12.0M |
| Colab faces (64x64) | 512 | 12 | 8 | 4 | 40 | 47.6M |
| Planned 4B (latent, 1024px) | about 3072 | about 30-32 | about 24 | 2 on latents | VLM tokens | about 4B |

---

## 5. Training objective

```
t      = sigmoid(0.4 + 1.0 * n),  n ~ N(0, 1)          # logit-normal, leaning toward noise
eps    ~ N(0, I)
x_t    = (1 - t) x + t eps
x_hat  = f(x_t, t, c)
L_flow = || (x_t - x_hat)/t - (eps - x) ||^2  =  || x_hat - x ||^2 / max(t, 0.05)^2       (mean over pixels)
```

**Extra high-noise copies (part of the validated recipe):** in each batch, `k = B/4` captioned
examples are added a second time with fresh noise at `t ~ Uniform(0.5, 1)`, where the caption
decides the most (all attribute decisions happen at t > 0.6). Their loss joins `L_flow`.

**At scale, add:** a resolution-dependent shift `t <- a t / (1 + (a - 1) t)` (a grows with
resolution), and REPA alignment of an early block to a frozen vision encoder for the first 30-40%
of training.

**Not used (tested, no benefit):** the binding-margin loss (`--bind`, off by default).

---

## 6. Training procedure (`train.py`, `colab/train_cloud.py`)

```
model, ema = Loom(...), copy(model)
opt   = AdamW(betas (0.9, 0.95), weight decay 0.01 on matrices, 0 on gains, biases and offsets)
lr(n) = peak * min(1, (n + 1) / warmup) * (0.1 + 0.9 * 0.5 * (1 + cos(pi * n / total)))   # cosine to 10%

for n in 1..total:
    batch of B = 128 from the caption-first sampler (section 2.4), 10% captions dropped (section 2.5)
    loss = L_flow(batch) + L_flow(k = 32 high-noise copies)
    backward; clip gradient norm to 1.0; opt.step()
    ema = lerp(ema, model, 1 - min(decay, (1 + n) / (10 + n)))
generate and evaluate with ema
```

| Setting | Mac faces | Colab faces |
|---|---|---|
| Peak learning rate | 4e-4 | 2e-4 |
| Warmup | 500 steps | 5,000 steps |
| Total steps | 16K / 40K | 300K |
| EMA decay | 0.9995 | 0.9999 |
| Precision | float32 (Apple GPU) | bf16 autocast (A100) |
| Compiler | torch.compile | torch.compile |

**Fault tolerance (cloud):** a full checkpoint (model, EMA, optimizer, schedule, step) every 5
minutes, written locally then copied to Google Drive in the background; on start, resume from the
newest readable checkpoint; a stop signal triggers a final save. Restarting with a different
`--steps` re-targets the cosine schedule so it still finishes its decline.

---

## 7. Generation: sampling and guidance

```
x = eps ~ N(0, I)
for i in 0..N-1 with t_i = 1 - i/N  (N = 50):
    t, s  = t_i, t_{i+1}
    x_c   = f(x, t, c)
    x_u   = f(x, t, c_null)
    x_hat = x_c + (w - 1) (x_c - x_u)
    x     = (s / t) x + (1 - s / t) x_hat
return x
```

- **Guidance scale:** `w = 2` balances prompt-following and realism; `w = 3` maximises
  prompt-following; `w = 1` (no guidance) is the most realistic and varied.
- **Tested and rejected:** guidance only on part of the noise range (at most +3 points at equal
  realism), a second-order Heun sampler (no gain at equal compute), pushing away from wrong-caption
  versions of the prompt (always worse), autoguidance with a quickly trained weak model (artifacts).

---

## 8. Few-step student (teacher-trajectory conversion, `distill.py --target teacher`)

The student `g(x_t, t, d, w, c)` jumps from `t` to `t - d` in one call with guidance built in:
`x_{t-d} = ((t - d) / t) x_t + (d / t) g`.

```
student = copy of the trained model (EMA weights) + zero-initialised emb_d, emb_w
for each step (batch from the same caption-first sampler):
    w ~ Uniform(1, 5)
    40% of samples, d = 0:     t ~ logit-normal;   target = x_c + (w - 1)(x_c - x_u)   from the frozen teacher
    60% of samples:            d ~ {1, 1/2, 1/4, 1/8};  t ~ {d, 2d, ..., 1};  s = t - d
                               x_end  = guided teacher Euler from t to s in K sub-steps (K = 4 or 8)
                               target = (x_end - (s / t) x_t) / (1 - s / t)
    loss = mean( || g - target ||^2 / max(t, 0.05)^2 )
AdamW lr 1e-4 (200-step warmup), EMA 0.999, 3-4K steps

sampling with N steps: d = 1/N, t_k = 1 - k/N, one network call per step, guidance scale w as input
```

**Do not** build the jump targets from the student's own half-jumps (shortcut self-consistency):
errors feed back into the targets and the student collapses to blurry images.

---

## 9. Evaluation protocol

| Measurement | How | What it answers |
|---|---|---|
| Prompt-following | 500 prompts from held-out faces (300 random, 100 with hats, 100 with glasses), each stating 5-7 facets; an attribute classifier ("judge", trained from scratch on the training photos) checks every stated facet | Does it draw what was asked? |
| Rare combinations | 6 prompts that are rare in the data, 64 samples each | Does it handle entangled attributes? |
| Judge distance | Frechet distance in the judge's features to real test photos | Realism (comparable only within our runs) |
| Unmentioned attributes | Hat and glasses rates for prompts that do not mention them, vs real matching photos | How it fills in what the prompt leaves out |
| Prompt-free FID-50K | 50K faces from the empty prompt vs 50K training photos, standard Inception features, the papers' 128x128 crop | Bridge to published unconditional CelebA results |
| Prompted FID | One face per held-out photo's own caption, vs those photos | Realism and variety under prompts |
| Caption-sampled FID | 50K faces from random real captions (natural proportions) vs the reference | A fair "random faces" FID for a prompt-driven model |
| Copy check | Distance to the closest training photo vs real held-out photos | Memorisation |

Run evaluation with TF32 or bf16 on NVIDIA GPUs; full float32 is about 3-5x slower.

---

## 10. Results so far

| | Mac Loom v2, 12M, 40K steps | Colab Loom v2, 47.6M, 300K steps |
|---|---|---|
| All attributes correct, w = 1 / 2 / 3 | 48.0% / 81.3% / 88.6% | 54.1% / 80.0% / 87.4% |
| Judge distance, w = 1 / 2 / 3 | 11.9 / 18.3 / 23.3 | 11.3 / 17.0 / 20.9 |
| Young man with a bald head | 96.9% | 92.2% |
| Few-step student (Mac): 1 / 4 / 8 calls at w = 2 | 74.9% / 79.9% / 82.3% (full model, 100 calls: 81.3%) | n/a |
| Prompt-free FID-50K | n/a | 6.27 (published CelebA 64x64: 1.60-3.26 at 500K steps) |

The two columns used different face crops and separately trained judges, so compare them with
care. Prompt-free FID is hurt by the weak no-caption branch (section 2.5); the caption-sampled FID
diagnostic will show by how much.

## 11. Known limitations

1. **Combinations with very few examples stay entangled** (young + gray hair: about 30-120 photos).
   Fix: more data or synthetic data for those combinations.
2. **The composition of small groups is reproduced faithfully,** including demographic skew
   (CelebA's young bald men). Fix: more diverse data, not sampling.
3. **Unmentioned attributes are under-drawn** when captions mention attributes mostly when present.
   Caption-first sampling reduces this; the captioning policy is the real lever.
4. **The no-caption branch** needs the v2.1 fix (section 2.5).
5. **Coarse captions** ("hat" covering caps, beanies, headscarves) make the model average different
   things; more precise captions fix it.

## 12. What is new, honestly

Everything except section 2.4 is a careful combination of published methods (flow matching,
clean-image prediction, single-stream transformers, QK-norm, RoPE, SwiGLU, adaLN, classifier-free
guidance, trajectory distillation). **Caption-first sampling** is the one addition that passed a fair
test; no exact precedent was found in targeted searches, but it is related to class-balanced sampling.
See IDEAS.md for everything that was tried, and DESIGN.md for the research behind each choice.
