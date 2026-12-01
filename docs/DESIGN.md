# Loom: the complete algorithm

A text-to-image generator, specified end to end: data, text encoding, image representation, network, training objective, training procedure, sampling, few-step conversion, post-training, and evaluation. Every component says what it does, why (with the evidence), and whether our own experiments have validated it.

All of `loom/` is written from scratch on PyTorch tensors and autograd. No diffusion or transformer libraries.

---

## 0. Status at a glance

| Component | Status | Evidence |
|---|---|---|
| Flow matching, x-prediction, v-loss | Validated (toy) | Shapes: 88-89% prompts fully correct; faces: 82.5% of prompts get every stated attribute right |
| Single-stream joint-attention transformer + text refiner | Validated (toy) | Text controls color, shape, relation, count, hair, glasses, hats |
| **Caption-first rebalancing (Loom v2 data sampler, default)** | **Validated (toy)** | Same training cost: w=2 78.5% vs 73.7%, w=3 86.3% vs 82.5%, slightly more realistic; young bald men 15.6% to 73.4% without breaking other combinations |
| Data rebalancing by attribute group (image-level) | Superseded by caption-first | Young bald men 15.6% to 87.5%; whole trade-off curve improved; amplifies small-group demographics |
| Generalisation to unseen combinations | Validated (toy) | 89-94% on color-shape pairs never seen in training |
| Classifier-free guidance | Validated, with a trade-off | Shapes best at w = 2; faces: adherence 42% to 83% from w = 1 to 3, but images drift from real-photo statistics (distance 13.7 to 26.3) |
| Guidance only in a middle noise interval | Trade-off | Protects counting, loses the relation gain |
| Binding-margin loss | Optional, off by default | Neutral overall (-1.0 to +1.3 points); counting under guidance +8 to +13; unseen combinations -1 to -5 |
| Contrastive negative guidance | Removed | Shapes: -3 to -10 points; faces: no gain (81.7% vs 82.5%), worse realism |
| Few-step conversion by self-consistency | Failed | Drifted to blurry, blocky images (6-8% correct) |
| Guidance interval, Heun sampler | No real gain | Interval: at most +3 points at equal realism; Heun: none at equal compute |
| Autoguidance (quick weak model) | Failed as tried | Over-sharpened images with artifacts; adherence 36.5% |
| Few-step conversion by teacher trajectories | Validated (toy, shapes and faces) | At equal network calls it beats the original model: 4 calls 80.0% vs 18.1%, 8 calls 83.0% vs 76.1% |
| **Full recipe on ImageNet 256 (class-conditional, 400K steps)** | **Validated at S and B size** | S: FID-50K 49.8 vs 58.9 for our SiT-S/2 reproduction (published: 57.6), better on every metric. B: 25.8 vs published SiT-B/2 33.0 and SiT-B/2 + REPA 24.4 |
| Latent autoencoder (SD-VAE) | Validated at S size | Used for the ImageNet run above |
| LLM text encoder, RL post-training | Not yet tested | Need cloud scale |

---

## 1. Notation

| Symbol | Meaning |
|---|---|
| `x` | clean image (pixels in [-1, 1], or an autoencoder latent at scale) |
| `eps` | Gaussian noise, same shape as `x` |
| `t` | noise level in [0, 1]; `t = 1` is pure noise, `t = 0` is the clean image |
| `x_t` | noisy image `(1 - t) x + t eps` |
| `c` | caption tokens; `c_null` is the empty caption (just the `<bos>` token) |
| `f(x_t, t, c)` | the network; it predicts the clean image `x_hat` |
| `v` | velocity `dx_t/dt = eps - x` |
| `w` | guidance scale |
| `D` | model width; `H` heads; `p` patch size; `G = image_size / p` grid side |

Two identities used everywhere:

```
v_hat = (x_t - x_hat) / t                                  velocity from a clean-image prediction
x_s   = (s / t) x_t + (1 - s / t) x_hat     for s < t       one deterministic jump from t to s
```

The second line is the Euler step of the flow ODE written in terms of `x_hat` (it is also the DDIM step). For `s = 0` it returns `x_hat` itself.

---

## 2. Data and captions

**What.** Every image gets a structured description (objects, attributes, relations, counts, any visible text, style), and captions are rendered from that structure at random lengths.

**Algorithm (Loom v2: caption-first sampling).** Choose the caption first, then an image that matches it:
```
each training example:
    j0        = a random image;  mentioned = mention_plan(S_j0)     # WHICH facets to state: as often as they
                                                                    # naturally get stated (keeps odd facet sets rare)
    groups    = training images grouped by their values on the mentioned facets
    g         = pick a group with probability proportional to n_g^(1 - alpha),  alpha = 1
                capped so no image is drawn more than 10x its natural rate (cap, renormalise, repeat)
    i         = a uniformly random image in g
    order     = random permutation of the clauses
    caption   = render(S_i, mentioned, order, random opener)
    negative  = render(flip(S_i, one mentioned facet), mentioned, order, same opener)
    with probability 0.10: caption = ""                             # for classifier-free guidance
```
Property: for every caption, the images paired with it are an unbiased sample of the images matching it, so p(image | caption) is exactly the data's. Only how often each caption is practised changes. Because the mention plan comes from a different image than the one shown, "not mentioned" no longer implies "absent".

Loom v1 instead drew an image first and captioned it (`mention_plan(S_i)`); image-level rebalancing re-weighted whole images by attribute group, which also changed the rates of attributes a prompt does not mention.

**Captioning policy is a design decision.** If captions mention an attribute mostly when it is present (as people do, and as v1 did: glasses stated 80% of the time when worn), the model learns "not mentioned means absent": all v1-style models drew unmentioned glasses at about 1% vs 9.1% in real matching photos. Decide deliberately how unstated attributes should behave, and caption accordingly.

**Hard negatives** are minimal edits of the structure: swap two objects' colours, swap shapes, flip a relation (left/right, above/below), change a count, toggle a stated attribute (glasses, hat, smiling, hair colour, gender, age). A candidate is rejected if its canonical meaning equals the original ("A left of B" equals "B right of A"), so a paraphrase is never used as a negative.

**Why.**
- Binding, spatial and negation failures trace to captions that never state those facts (SPRIGHT: recaptioning 0.25% of data with spatial facts gave +22%; SD3 GenEval 43.3 to 49.8 with VLM captions).
- Models trained only on long captions fail on short prompts (i1, 2606.11289: GenEval 0.17 on short prompts), so length is randomised.
- Structured captions make the hard negatives exact and free.

**At scale, additionally:** perceptual deduplication, safety and quality filters, keep some original alt-text (VLM captioners miss rare concepts), synthetic text-rendering images, aspect-ratio buckets.

**Toy instances.**
- ShapeWorld: procedurally rendered shapes, 7 colours, 3 shapes, single / pair-with-relation / count scenes. Three colour-shape pairs (purple triangle, yellow circle, cyan square) never appear in training.
- CelebA: 162,770 face photos at 64x64; 40 attributes become captions like `a photo of a smiling young woman with blond hair and wearing a hat`.

---

## 3. Text encoder

**Toy.** Word-level tokenizer (36-word closed vocabulary), sequence `<bos> w1 ... wn <pad>...`, a learned embedding, then a 2-block **text refiner** (pre-norm transformer blocks, bidirectional, padding masked), trained jointly with the generator.

**At scale.**
```
h_k   = hidden states of a frozen VLM (Qwen3-VL class) at K chosen intermediate layers
e     = concat_k RMSNorm(h_k) * g_k                # learned gains g_k start small (Sana: raw LLM
                                                   # features are large enough to NaN the loss)
e     = Linear(e)                                  # to model width D
txt   = Refiner(e)                                 # 2 bidirectional blocks
plus  : a byte-level glyph encoder for text inside quotation marks (Glyph-ByT5 style)
```

**Why.**
- CLIP behaves like a bag of words (poor binding, counting, spelling).
- LLM features need adaptation: causal masking and next-token training degrade prompt following when used raw (LI-DiT). Hence the refiner.
- Intermediate layers help (DiT-Air: layers 28+42 beat the last layer; FLUX.2 and Ideogram 4 stack several).
- Subword tokenizers do not see characters, so spelling needs a glyph path.

---

## 4. Image representation

**Toy:** raw pixels at 64x64.

**At scale:** a continuous autoencoder designed for the generator, not for reconstruction:

```
encoder E, decoder Dec, 16x spatial downsampling, about 64 channels
L_AE = reconstruction (L1 + perceptual) + small KL
     + alignment: cosine and distance-matrix match between E(x) and a frozen vision encoder's features
     + scale equivariance: Dec(downsample(E(x))) should equal downsample(x)
     + noise augmentation of latents fed to the decoder
then fine-tune the decoder only on text-heavy and face-heavy images
```

Or reuse an existing open autoencoder with these properties (check its licence).

**Why.**
- More channels reconstruct better but generate worse unless the latent is structured (VA-VAE: d16/d32/d64 gave gFID 8.3/10.9/17.2 unaligned; aligned reached 1.35).
- High-frequency energy in latents fights the coarse-to-fine order of generation (diffusability paper, 2502.14831).
- Semantic latents (RAE) converge fastest but reconstruct poorly (PSNR about 19 vs 31); an aligned VAE is the production consensus (FLUX.2, Qwen-Image-2.0, HunyuanImage 2.1).

**Fallback:** because the generator predicts clean images (section 6), the same recipe also runs in pixel space with large patches (JiT, HiDream-O1).

---

## 5. The network, layer by layer

```
INPUT  x_t (B, 3, H, W), t (B,), caption ids + mask (B, L)
```

**5.1 Image tokens (bottleneck patch embedding, JiT).**
```
P   = patchify(x_t)                     # (B, N, 3 p^2), N = G^2
img = W_2 (W_1 P) + b_2                  # W_1: 3p^2 -> 128 (no bias), W_2: 128 -> D
```

**5.2 Text tokens.** `txt = Refiner(Embed(ids))` (section 3), shape (B, L, D).

**5.3 Conditioning vector.**
```
emb(s) = MLP( [cos(1000 s * f_i), sin(1000 s * f_i)] ),   f_i = 10000^(-i/128),  i = 0..127
c      = emb_t(t)                                          (+ emb_d(d) + emb_w(w / 10) for the few-step student)
mod    = Linear(SiLU(c)) -> 6 vectors of size D            (shared by all blocks: adaLN-single)
```
`Linear` is zero-initialised; the `emb_d`, `emb_w` output layers are zero-initialised so they start as no-ops.

**5.4 Positions (2D RoPE, text on the diagonal).**
```
image token at grid cell (r, col)   -> position (r, col)
text token i                        -> position (G + i, G + i)
per head, dims split in half: the first half is rotated by angles r * theta_j,
the second half by col * theta_j,  theta_j = 10000^(-j / (d_head / 4))
rotation of a pair (a, b) by angle phi: (a cos phi - b sin phi, a sin phi + b cos phi)
```
Text on the diagonal behaves like 1D RoPE and can never collide with an image position (Qwen-Image MSRoPE).

**5.5 Joint block** (repeated `depth` times over the sequence `X = [txt; img]`, length L + N):
```
(sh1, sc1, g1, sh2, sc2, g2) = mod + offset_block          # offset_block: learned (6, D), init 0
h  = RMSNorm(X) * (1 + sc1) + sh1
X  = X + g1 * Attention(h)
h  = RMSNorm(X) * (1 + sc2) + sh2
X  = X + g2 * SwiGLU(h)

Attention(h):
    q, k, v = split(W_qkv h) into H heads of size d_head = D / H
    q, k    = RMSNorm(q), RMSNorm(k)                         # QK-norm, per head
    q, k    = RoPE(q), RoPE(k)
    A       = softmax(q k^T / sqrt(d_head) + mask)           # padding text keys masked out
    return W_o (A v)

SwiGLU(h) = W_3 ( SiLU(W_1 h) * (W_2 h) ),  hidden = 8D/3 rounded to 64
RMSNorm(z) = z / sqrt(mean(z^2) + 1e-6)     (computed in float32)
```
Gates start at zero, so every block starts as the identity (adaLN-Zero behaviour).

**5.6 Output head.**
```
Y     = image part of X
(sh, sc) = Linear(SiLU(c))                                  # zero-initialised
x_hat = unpatchify( W_out ( RMSNorm(Y) * (1 + sc) + sh ) )   # W_out zero-initialised
```

**Why each piece.**

| Piece | Reason |
|---|---|
| Single stream | Matches dual-stream MMDiT at scale with 30-66% fewer parameters (DiT-Air); frontier models moved to it (FLUX.2 73% single-stream, Z-Image, Qwen-Image-2.1, Ideogram 4) |
| Shared modulation | Same loss with about 30% fewer parameters (DiT-Air); used by FLUX.2, Z-Image |
| QK-norm | Without it attention logits grow and collapse entropy, breaking bf16 training (SD3) |
| Zero-init gates | Each block starts as identity; stable early training (DiT) |
| x-prediction head | See section 6 |

**Sizes used.** Shapes: D=256, depth 8, H=4, p=8 (8.8M params). Faces: D=256, depth 12, H=4, p=4 (12.0M params). At scale: about 1-2B parameters, see section 13.

---

## 6. Training objective

```
sample t    = sigmoid(mu + s * n),  n ~ N(0, 1)      mu = 0.4, s = 1.0   (logit-normal, noise-leaning)
            at scale: t = alpha t / (1 + (alpha - 1) t)   with alpha growing with resolution
sample eps  ~ N(0, I)
x_t         = (1 - t) x + t eps
x_hat       = f(x_t, t, c)
L_flow      = || (x_t - x_hat)/t - (eps - x) ||^2  =  || x_hat - x ||^2 / max(t, 0.05)^2
```

**Why.**
- Straight-path flow matching with logit-normal timesteps ranked first of 61 formulations in SD3's study. Learning signal sits at mid noise; near t = 0 or 1 the best prediction is a trivial mean.
- **Predict the clean image, measure the loss as velocity (JiT, 2511.13720).** Clean images lie on a low-dimensional manifold; noise and velocity fill every dimension of a patch. JiT-B/16: x-prediction FID 8.6, velocity 96.5, noise 372.
- The resolution shift: more pixels carry more redundancy, so the same t destroys less information (SD3; RAE's shift took gFID 23.1 to 4.8).
- Side benefit we measured: x-prediction makes few-step sampling easy. Our shapes model with only 8 Euler steps scores 83.6% vs 88.1% at 50.

**Optional: binding-margin loss** (off by default). For k = B/4 captioned samples, draw a separate high noise level and score the same noisy image under the true caption and under its hard negative:
```
t_b     ~ Uniform(0.5, 1)
L_pos   = L_flow(x, eps, t_b, c)
L_neg   = L_flow(x, eps, t_b, c_neg)            # same x_t, same noise
L_bind  = mean( max(0, (1 + m) L_pos - L_neg) ),  m = 0.1
L       = L_flow + lambda L_bind,                 lambda = 0.5
```
The denoising loss bounds -log p(x | c), so this asks the model to prefer the true caption over its minimal edit by a fixed likelihood ratio, only at the noise levels where layout and binding are decided.
- Measured (shapes, 3 seeds): preference for the true caption 94% vs 86% without it, but generation accuracy -1.0 to +1.3 points (noise). Counting under guidance +8 to +13 points; unseen combinations -1 to -5 points (the oversensitivity risk reported by Kamath et al.).
- Prior art: this is close to HardNeg-DiffusionITM (Krojer et al. 2023), which used `L_pos + clip(L_neg, lambda L_pos)` for image-text matching.
- Verdict: keep as an option to test where binding actually fails (multi-object real captions), not as a default.

---

## 7. Training procedure

```
model, ema = Loom(...), copy(model)
opt = AdamW(lr 4e-4, betas (0.9, 0.95), weight decay 0.01 on matrices only)
lr(step) = warmup over 500 steps, then cosine decay to 10%
for step in 1..S:
    x, c, c_neg = next batch (B = 128); random horizontal flip for faces
    drop 10% of captions to c_null
    loss = L_flow on the batch
         + L_flow on k = 32 extra high-noise copies (t ~ U(0.5, 1))   # data kept identical with/without L_bind
         [+ lambda L_bind if enabled]
    clip gradient norm to 1.0; opt.step()
    ema = lerp(ema, model, 1 - min(decay, (1 + step) / (10 + step)))   # decay 0.999 shapes, 0.9995 faces
evaluate and sample with the EMA weights
```

**Engineering.** `torch.compile` gives 1.9x on Apple MPS; bf16 autocast gave only 1-11% there, so float32 is used on the Mac. On NVIDIA GPUs use bf16.

**At scale, in stages** (every 2025-26 tech report converged on this):

| Stage | What | Why |
|---|---|---|
| A. Low-res pre-training | 256px, most of the compute; REPA alignment of an early block to a frozen vision encoder for the first 30-40%, then off | REPA gives 17.5x faster convergence but hurts late (HASTE) |
| B. Multi-resolution | 512 to 1024+, aspect buckets, larger shift | Resolution changes the effective noise level |
| C. SFT | A few thousand to tens of thousands of curated images | Selects a high-quality mode already learned (Emu quality tuning) |
| D. Preference / RL | Section 10 | Prompt adherence, text, aesthetics |
| E. Few-step conversion | Section 9 | 4-8 steps for deployment |

---

## 8. Sampling and guidance

```
x = eps ~ N(0, I)
for i in 0..N-1:                                   # N = 50, uniform times t_i = 1 - i/N
    t, s  = t_i, t_{i+1}
    x_c   = f(x, t, c)
    x_u   = f(x, t, c_null)
    x_hat = x_c + (w - 1)(x_c - x_u)   if t_lo <= t <= t_hi   else x_c
    x     = (s / t) x + (1 - s / t) x_hat
return x                                           # at s = 0 this is x_hat
```

**Defaults:** w = 2, full interval.

**Measured trade-off (shapes):** guidance improves relations (81% to 92% at w = 3) but over-draws objects and hurts counting (83% to 62%). Restricting guidance to the middle interval t in [0.1, 0.8] keeps counting (86%) but loses the relation gain (83%). Both are decided at high noise, so one interval cannot serve both. The best single setting was w = 2.

**Measured on faces (500 prompts x 2 seeds; "distance" = Frechet distance to real photos in the judge's features, lower is more realistic):**

| Setting | All attributes correct | Distance |
|---|---|---|
| No guidance | 42.1% | 13.7 |
| w = 2 | 73.7% | 20.2 |
| w = 3 | 82.5% | 26.3 |
| w = 3, middle interval [0.1, 0.8] | 70.2% | 18.9 |
| w = 3, skip the noisiest steps (t > 0.7) | 68.2% | 19.2 |
| w = 3, skip the cleanest steps (t < 0.3) | 78.0% | 23.8 |
| Heun, 25 steps, w = 3 (same calls as 50 Euler) | 80.5% | 25.5 |
| Heun, 25 steps, w = 2 | 72.4% | 19.5 |
| Autoguidance w = 2 (weak model: 4 layers, 3k steps) | 36.5% | 43.1 |
| Autoguidance w = 3 | 1.8% | 135.5 |
| w = 2 + autoguidance w = 2 | 47.3% | 46.2 |

- Every guidance variant moves along one trade-off curve (prompt-following vs realism). The interval buys at most about 3 points of adherence at equal realism, within noise.
- Attributes are decided early: dropping guidance at the noisiest steps costs the most (hats when asked 99.6% to 87.9%).
- Heun gives nothing at equal compute: with x-prediction the Euler step is already accurate. Keep Euler.
- Autoguidance failed here. The weak model was mainly blurrier than the main model, so extrapolating away from it over-sharpened images and added colour artifacts; and because the weak model sees the same prompt, it does not push toward the prompt. Autoguidance needs a weak model whose errors match the main model's (Karras et al. tuned this carefully); it stays a candidate for scale, not a default.

**Removed: contrastive negative guidance.** Adding `w_neg (x_c - mean_k f(x, t, c_neg_k))` with planner-made hard negatives lowered accuracy in every setting tested (-3 to -10 points, mostly counting). The research agrees in spirit: a 2026 re-test found no training-free CFG variant reliably beats plain CFG (2608.16786).

---

## 9. Few-step conversion (guided flow map)

The deployed model makes one network call per step, with the guidance scale as an input instead of a second unconditional pass.

```
student g(x_t, t, d, w, c), initialised from the trained model (new d, w embeddings zero-init)
one jump:  x_{t-d} = ((t - d) / t) x_t + (d / t) g

per batch, w ~ Uniform(1, 5):
  40% of samples, d = 0:
      target = x_c + (w - 1)(x_c - x_u)                         # teacher's guided prediction
  60% of samples, d in {1, 1/2, 1/4, 1/8}, t on the grid {d, 2d, ..., 1}:
      x_end  = integrate the guided teacher ODE from t to t - d in 8 Euler sub-steps
      target = (x_end - (s/t) x_t) / (1 - s/t),   s = t - d      # the g that makes one jump land on x_end
  loss = mean( || g - target ||^2 / max(t, 0.05)^2 )

sampling with N steps: d = 1/N, t_k = 1 - k/N, one call per step
```

**What failed first.** The first version made the d > 0 target out of two chained half-jumps of the student itself (shortcut self-consistency, Frans et al. 2024). The student fed its own errors back into its training targets, the d = 0 anchor was too weak, and outputs drifted to blurry, blocky images: 6-8% correct at 1-8 steps, and even the plain d = 0 prediction was destroyed (3.6%). The literature has the same warning: L2 self-distillation regresses to the mean and blurs.

**Why the fix works.** Targets come only from the frozen teacher, so nothing is self-referential. This is trajectory / progressive distillation (Salimans and Ho 2022), with the teacher's guidance baked in (Meng et al. 2023).

**At scale:** follow with a distribution-matching stage (DMD2 / Decoupled-DMD) for 1-4 step quality; production models ship 4-8 step distilled versions this way.

---

## 10. Post-training (scale only)

```
1. SFT on curated images.
2. Online RL, GRPO family (Flow-GRPO / DiffusionNFT style):
     sample a group of images per prompt (SDE sampling for exploration)
     rewards: pairwise preference model + programmatic checks (detector / VQA for counts,
              colours, relations; OCR for text) + aesthetic model
     advantage = group-relative; KL to the SFT model; importance-ratio control
3. Evaluate with judges and prompts that were NOT used as rewards.
```

**Why the guards.** Every learned reward gets exploited along its blind spot: HPS leads to oversaturation, VQA judges to typographic tricks, and GRPO's normalisation inflates tiny reward differences (Pref-GRPO, GRPO-Guard). Single-reward RL is the most common way to break a good model.

---

## 11. Inference pipeline (scale)

```
user prompt
  -> planner LLM: rewrite into the same structured caption format used in training
                  (fixes short-prompt mismatch; plans layout and counts)
  -> text encoder (section 3)
  -> few-step student, 4-8 steps, guidance scale as input (section 9)
  -> decoder (section 4)
  -> optional verifier: VLM checks counts and text; regenerate with a new seed on failure
```

Planner and verifier mirror what GPT-image-2, Nano Banana, Seedream and Qwen-Image now do.

---

## 12. Evaluation protocol

| Toy | How |
|---|---|
| ShapeWorld | Programmatic grader: palette match, connected components, shape features; checks exact objects, relation and count. Ceiling about 99% on real renders. 360 fixed prompts x 3 seeds. |
| CelebA | A from-scratch attribute classifier as judge (test accuracy: gender 98.7%, hat 98.9%, glasses 99.4%, smiling 93.3%, age 88.3%). Prompt adherence per attribute vs the same judge on real photos (the ceiling); Frechet distance in the judge's feature space (comparable only between our runs, not standard FID). |
| Caption sensitivity | How often the model's own loss prefers the true caption over its hard negative |

At scale: GenEval 2 / Soft-TIFA, DPG-Bench, OneIG, LongText for text, FD-DINOv2 for image quality, and human preference. Never evaluate on the same judges used as RL rewards.

---

## 13. Hyperparameters

| | Shapes (done) | Faces (done) | Scale (planned, estimates) |
|---|---|---|---|
| Resolution / space | 64px pixels | 64px pixels | 256 to 1024px, aligned AE latent |
| Patch, tokens | 8, 64 | 4, 256 | 2 on latent, 256 to 4096 |
| Width, depth, heads | 256, 8, 4 | 256, 12, 4 | about 1536-2048, 24-32, 16-24 |
| Parameters | 8.8M | 12.0M | about 1-2B |
| Text encoder | 2-block refiner, from scratch | same | frozen Qwen3-class VLM + 2-block refiner |
| Batch, steps | 128, 12k | 128, 16k | about 1-2k, a few hundred thousand |
| LR, schedule | 4e-4, warmup + cosine | same | about 1e-4 to 3e-4 |
| t sampling | logit-normal (0.4, 1.0) | same | logit-normal + resolution shift |
| Caption dropout | 10% | 10% | 10% |
| EMA | 0.999 | 0.9995 | post-hoc EMA (EDM2) |
| Guidance | w = 2 | w = 2 | tuned per stage |
| Compute | about 48 min on an M4 Max | about 3.3 h on an M4 Max | see section 14 |

---

## 14. Validation ladder and budget

| Step | Where | Question | Status / cost |
|---|---|---|---|
| 1. ShapeWorld | Mac | Does text conditioning work? Do the additions help? | Done |
| 2. CelebA 64px | Mac | Realistic images with text control? | Done: strong text control, realism limited by scale |
| 3. ImageNet 256, class-conditional | Rented GPUs | Competitive with SiT / REPA / JiT at matched compute? | Done on one H200, about 54 h: Loom-S FID 49.8 vs SiT-S/2 58.9; Loom-B 25.8 vs published SiT-B/2 33.0 and REPA 24.4 |
| 4. Scaling ladder, 3-4 sizes | Rented GPUs | Does loss fall predictably? Sets the big run's size | About $300-1,000 |
| 5. Text-to-image run | Rented GPUs | General prompts | About $2-10k |

Expectations: $2-10k gives a micro-budget model; the cheapest published from-scratch text-to-image model cost about $1,890 for COCO FID 12.7 (2407.15811). Frontier quality is far more: Z-Image used about 314K H800 GPU-hours.

---

## 15. What the experiments changed

1. **Wrong-caption guidance removed.** It hurt everywhere.
2. **Binding loss demoted to optional.** It does what it says (models prefer true captions more), but that did not turn into better images in a setting where binding rarely fails.
3. **Few-step conversion switched to teacher targets.** Self-consistency drifted into blur; teacher targets work (80% at 4 calls vs 18% for the original model at the same cost).
4. **Guidance strength lowered to w = 2,** and the interval is a known trade-off, not a free win.
5. **Data balance beat every model and sampling tweak.** Attributes that co-occur in the data stick together ("young" bald men came out middle-aged). Rebalancing by attribute group fixed it (15.6% to 87.5%) and moved the whole adherence-vs-realism curve, but it changed the default rate of unmentioned attributes and broke "older woman wearing a hat". (The demographic skew of the young bald men it drew is the composition of CelebA's own young-bald-men photos, not something rebalancing created.) At scale: rebalance with guardrails, state attributes explicitly in captions (including absences), and add data for combinations that barely exist.
6. **Caption-first rebalancing replaced image rebalancing (Loom v2).** Choosing the caption first and then a matching image keeps p(image | caption) exact; it gave the same kind of curve shift at equal training cost (w=2: 78.5% vs 73.7%), most of the rare-combination gain, and no collateral damage.
7. **Judges inherit data biases.** Our attribute judge could not see gray hair on young faces in real photos. Rare-case measurements need a check of the judge on real examples, or a second, independently trained judge, plus inspection by eye.

---

## 16. What is new here, honestly

Loom is a recombination of known methods chosen on evidence, not an algorithm built for the first time. The parts that looked new each have close prior work:

| Part | Closest prior work |
|---|---|
| Binding-margin loss | HardNeg-DiffusionITM (2305.16397) |
| Contrastive negative guidance | Contrastive Guidance (2402.13490), negative prompts |
| Guided flow map | Meng et al. 2023 (2210.03142), shortcut models (2410.12557), Align Your Flow (2506.14603), progressive distillation |
| Caption-first rebalancing (the one addition that passed its test) | Class-balanced sampling (single labels), JoyAI-Image (2605.04128, image-level tag rebalancing). No exact precedent found for balancing partial structured captions while keeping p(image given caption) exact |

What this project adds is measured evidence on whether those pieces help generation, with exact graders, before money is spent on scale.

---

## 17. Results so far

**Shapes (12k steps, 360 prompts x 3 seeds, fully-correct rate):**

| Setting | Baseline | + binding loss |
|---|---|---|
| No guidance | 85.0% | 84.0% |
| w = 2 | 87.9% | 89.2% |
| w = 3 | 86.9% | 87.6% |
| w = 3, middle interval | 86.8% | 86.2% |
| w = 3 + negative guidance 1.0 | 83.1% | 80.7% |
| w = 3 + negative guidance 2.0 | 76.9% | 73.8% |

Unseen colour-shape combinations: 89-94% with guidance.

**Few-step (shapes):** self-consistency student 5.6% / 6.6% / 8.3% / 8.1% at 1 / 2 / 4 / 8 steps (failed). The teacher alone at 8 Euler steps: 83.6%.

**Few-step, teacher-trajectory student (shapes, guidance w = 2, 3 seeds):**

| Steps | Original model (2 calls / step) | Student (1 call / step) |
|---|---|---|
| 1 | 0.0% | 41.2% |
| 2 | 18.1% | 67.6% |
| 4 | 76.1% | 80.0% |
| 8 | 85.7% | 83.0% |

At equal network calls the student wins clearly (4 calls: 80.0% vs 18.1%; 8 calls: 83.0% vs 76.1%). At equal steps the original is better only at 8 steps, where it uses twice the calls.

**Faces (16k steps, 3.3 h on an M4 Max; 500 prompts from held-out test faces x 2 seeds; judged by our attribute classifier):**

| | Real test photos | No guidance | w = 2 | w = 3 | w = 3 + negatives |
|---|---|---|---|---|---|
| All stated attributes correct | 63.6% | 42.1% | 73.7% | 82.5% | 81.7% |
| Hat when asked | 79.5% | 64.0% | 95.5% | 99.6% | 99.6% |
| Glasses when asked | 90.2% | 72.0% | 97.3% | 98.9% | 98.1% |
| Distance from real photos (judge features, lower is better) | 0.57 | 13.7 | 20.2 | 26.3 | 28.3 |

**Cloud run: Loom v2 on CelebA 64x64 with the papers' 128x128 face crop (47.6M parameters, 300K steps, batch 128, Colab A100, about 11 h):**

| | Value |
|---|---|
| Prompt-free FID-50K (empty prompt, 50 Euler steps; reference 50K training photos) | **6.27** (real test photos vs reference: 1.03) |
| Published, same protocol family | Min-SNR U-Net 1.60, Min-SNR ViT-S 2.14, U-ViT-S/4 2.87, DDIM 3.26, DDPM baselines 5.0-6.9 (all about 500K steps) |
| Prompt-following, no guidance / w=2 / w=3 (all stated attributes; judge distance) | 54.1% / 11.3, 80.0% / 17.0, 87.4% / 20.9 |
| Rare prompts: young bald man, man with blond hair, older woman wearing a hat | 92.2%, 85.9%, 40.6% |

Prompt-free FID trails every modern published result. Known handicaps: the unconditional branch got only 10% of training and, under caption-first sampling, learned a rebalanced image mix while FID compares against the natural mix; 300K vs 500K steps; transformer vs U-Net; a simple sampler. Caption-sampled FID-10K (generate from random real captions in natural proportions, w = 1, instead of the empty prompt): 6.06, so the weak unconditional branch explains only a small part of the gap. Prompted FID still pending. Fix for the next run: draw the caption-dropped examples from naturally sampled images.

**Faces, full Loom v2 stack (caption-first, 40k steps, 8.2 h on the Mac), vs image rebalancing at 40k:**

| | Image-rebalanced 40k | Loom v2 40k |
|---|---|---|
| No guidance: all correct / distance | 47.5% / 13.9 | 48.0% / 11.9 |
| w = 2 | 80.0% / 19.2 | 81.3% / 18.3 |
| w = 3 | 87.0% / 24.3 | 88.6% / 23.3 |
| Young man with a bald head | 87.5% | 96.9% |
| Older woman wearing a hat | 59.4% | 68.8% |
| Man with blond hair | 81.2% | 84.4% |
| Unprompted glasses, w = 1 / w = 3 (real photos 9.1%) | n/a | 6.5% / 5.0% |

**Autoguidance on Loom v2 40k** (weak model = the same run's step-16k checkpoint; all correct / distance): plain w = 2 81.3% / 18.3; autoguidance alone (w_weak = 1.5) 48.8% / 12.2; w = 1.5 + autoguidance 71.0% / 14.8; w = 2 + autoguidance 81.4% / 17.9; w = 2.5 + autoguidance 85.6% / 20.5. Every point lies on the plain-guidance trade-off curve (w = 3: 88.6% / 23.3), so autoguidance adds nothing here. Dropped.

**Stable Diffusion 1.5 on the same 500 prompts** (guidance 7.5, 25 steps, absent attributes in the negative prompt, 512px centre-cropped to 64px): the judge gives 42.0% all correct, but it misreads SD's images (black-and-white photos, different framing, children); in spot checks about half of its "wrong" verdicts were correct images. Graded by eye on 110 prompts (30 random, 40 hat, 40 glasses; one seed, unblinded), the two are close on prompt-following: Loom v2 about 28-29 / 30, 36 / 40, 33 / 40; SD about 28 / 30, 31-35 / 40, 32 / 40. SD is clearly more realistic. Our CelebA-trained judge is only valid for CelebA-like images; comparisons with other models need a neutral judge. Details: `runs/sd15_compare/by_eye_check.md`.

**Loom v2.1 at 128x128** (same 12M model, patch 8 so the token count is unchanged, caption-dropped examples drawn from naturally sampled images at 15%, 40k steps, 8.2 h; images shrunk to 64px for the judge, which adds no distance: real 128px photos shrunk to 64px score 0.98 vs 0.96 for real 64px photos):

| | Loom v2, 64px | Loom v2.1, 128px |
|---|---|---|
| No guidance: all correct / distance | 48.0% / 11.9 | 49.3% / 12.4 |
| w = 2 | 81.3% / 18.3 | 83.2% / 21.8 |
| w = 3 | 88.6% / 23.3 | 89.3% / 27.3 |
| Hat / glasses when asked, w = 2 | 94.7% / 97.3% | 97.3% / 99.2% |
| Young man with a bald head | 96.9% | 92.2% |
| Older woman wearing a hat | 68.8% | 51.6% |
| Man with blond hair | 84.4% | 79.7% |
| Unprompted hats / glasses, w = 1 (real photos 3.4% / 9.1%) | 1.0% / 6.5% | 0.6% / 6.1% |

More detail (hair, eyes, wrinkles) and slightly better prompt-following, but worse realism at 64px scale and more warped faces, especially with hats. Likely cause: the timestep distribution was not shifted for the higher resolution, so the high-noise regime that sets face shape gets less effective training (SD3 uses a shift of sqrt(pixel ratio) = 2 here). Sampling-only shift does not help (w = 2: shift 1.5 82.5% / 21.5, shift 2 82.5% / 21.7; w = 3 shift 2 87.5% / 27.3; rare prompts within noise; grids nearly identical, `runs/loomv21_128/shift_eval.txt`), so the flaw is in what the model learned. Remaining candidates: the training-time t distribution (shift 2 in training), or capacity (the same 12M network now emits 192 values per token instead of 48).

**Training-time shift test** (shift 2 = logit-normal mean 0.4 + ln 2; stopped at 16k of a 40k schedule and compared with the unshifted run's step-16k checkpoint; all correct / distance): no guidance 35.8% / 22.9 vs 40.6% / 13.9; w = 2 63.2% / 32.0 vs 75.2% / 24.3 (68.2% / 26.6 when also sampled with shift 2); w = 3 74.1% / 37.6 vs 81.7% / 30.7; older woman wearing a hat 6% vs 53%. Worse on every measure: softer detail, and the warped faces remain (`runs/loomv21_128_shift2/peeks/compare_unshifted_vs_shift2_16k.png`). The noise-level hypothesis is rejected; capacity is the remaining explanation, to be tested with the 47.6M model at 128px. Final loss 0.055 vs 0.084 at 64px is not a quality signal: at equal t a higher-resolution image keeps more signal. Grids: `runs/loomv21_128/peeks/`.

**Loom v2 few-step student (teacher-trajectory conversion, 3k steps, 55 min):**

| Network calls | Student (guidance built in), w = 2 | Full model + guidance, w = 2 |
|---|---|---|
| 1 | 74.9% / 30.4 | n/a |
| 2 | 79.5% / 26.2 | n/a |
| 4 | 79.9% / 23.9 | 63.0% / 39.4 (2 steps) |
| 8 | 82.3% / 20.2 | 71.3% / 32.3 (4 steps) |
| 100 | n/a | 81.3% / 18.3 (50 steps) |

At 8 steps the student matches the 100-call full model on prompt-following (82.3% vs 81.3%) with somewhat lower realism (20.2 vs 18.3), at 12.5x fewer network calls. One step already gives 74.9%, but the faces are soft and less varied (the regression-to-the-mean failure of single-step students).

**Faces, caption-first sampling (Loom v2, 16k steps, same schedule as the natural 16k run):** w=1 42.0% / 13.2, w=2 78.5% / 19.1, w=3 86.3% / 25.3 (natural 16k: 42.1% / 13.7, 73.7% / 20.2, 82.5% / 26.3). Rare prompts: young bald man 73.4%, man with blond hair 71.9%, older woman wearing a hat 43.8% (image rebalancing: 84.4%, 75.0%, 20.3%). Full details in FACET.md.

**Faces, overnight run (40k steps, 8.2 h, data rebalanced by attribute group, weight = group size^-0.5 capped at 10x) vs the 16k run on natural data:**

| | 16k, natural | 40k, rebalanced |
|---|---|---|
| No guidance: all attributes / distance | 42.1% / 13.7 | 47.5% / 13.9 |
| w = 2: all attributes / distance | 73.7% / 20.2 | 80.0% / 19.2 |
| w = 3: all attributes / distance | 82.5% / 26.3 | 87.0% / 24.3 |

At every guidance strength the overnight model follows prompts better, and with guidance it is also closer to real-photo statistics: the whole trade-off curve moved. Longer training and rebalancing are confounded in this comparison; the step-16k checkpoint isolates rebalancing for the rare prompts below.

**Rare combinations (64 samples per prompt, w = 3; share of training photos in brackets; last column = judge on real photos of that combination):**

| Prompt | 16k natural | 16k rebalanced | 40k rebalanced | Judge on real photos |
|---|---|---|---|---|
| young man with a bald head (0.55%) | 15.6% | 84.4% | 87.5% | 39% |
| man with blond hair (0.85%) | 32.8% | 75.0% | 81.2% | 22% |
| older woman wearing a hat (0.15%) | 40.6% | 20.3% | 59.4% | 23% |
| woman with glasses (1.32%) | 100% | 100% | 98.4% | 83% |
| young woman with gray hair (0.07%) | 0% | 0% | 0% | 0% |
| smiling young man with gray hair | 0% | 0% | 0% | 0% |

Rebalancing fixed the entangled "young + bald" and "man + blond" combinations. The gray-hair rows are unmeasurable: the judge itself never recognises gray hair on young faces in real photos, the same entanglement learned from the same data. By eye, rebalancing made those faces somewhat younger but often less gray; with about 30-120 training photos the combination stays entangled. Side effects of rebalancing: the young bald men came out almost entirely from one demographic (the composition of that small group got amplified), and attributes the prompt does not mention (hats, glasses) appear more often, because their base rate in training went up.

Guided samples score above the real photos because real photos carry label noise and ambiguous cases, while guidance makes each attribute obvious. The cost is realism and variety: the distance to real-photo statistics doubles from w = 1 to w = 3. Remaining failure: "young man with a bald head" comes out middle-aged (attributes entangled in the data). Snapshots across training are in `runs/celeba/peeks/`, final grid in `runs/celeba/eval/showcase.png`.

**ImageNet 256, class-conditional, S size (one H200, Oct 30-31).** Same protocol for both models: SD-VAE (ft-EMA) latents of the ADM center crop and its mirror, a fresh posterior sample each step, 400K steps, batch 256, AdamW lr 1e-4, EMA 0.9999, 10% label dropout. Scored without guidance on 50K samples with the official ADM evaluator against `VIRTUAL_imagenet256_labeled.npz`. SiT-S/2 is our re-implementation (DiT blocks, velocity objective, uniform t); Loom-S has the same width, depth and heads (384, 12, 6) with the Loom recipe (x-prediction with v-loss, logit-normal t, single-stream attention over a class token and the image tokens, 2D RoPE, RMSNorm, QK-norm, SwiGLU).

| Model | Sampler | FID-50K | sFID | IS | Precision | Recall |
|---|---|---|---|---|---|---|
| SiT-S/2, published | SDE 250 | 57.6 | | | | |
| SiT-S/2, ours | SDE 250 | 58.85 | 9.53 | 24.28 | 0.402 | 0.602 |
| **Loom-S** | SDE 250 | **49.85** | **8.42** | **28.07** | 0.445 | **0.617** |
| Loom-S | ODE 50 | 52.27 | 8.55 | 27.37 | **0.449** | 0.604 |

Our SiT-S/2 lands within 1.3 FID of the published number, so the data, VAE, sampler and evaluator are sound. Loom-S is 9.0 FID (15%) better at the same steps and batch, and with a 50-step ODE it still beats the baseline's 250-step SDE. At 100K steps (FID-10K, not comparable to FID-50K) the gap was already there: 77.8 vs 90.9. Caveats: one training seed per model; Loom-S is about 9% slower per step (5,920 vs 6,520 images/s alone on the H200); the gain is not yet attributed to components; and each component is a known improvement, so this validates the combination, not novelty. Grids: `runs/imagenet/early_100k_side_by_side.png`, `runs/imagenet/final_400k_side_by_side.png`; raw evaluator output in `runs/imagenet/fid_*.txt`. **B size (same protocol, width 768, 12 heads; Oct 31).** Compared with published numbers at 400K steps; we did not retrain SiT-B/2 (our S-size reproduction landed 1.3 FID worse than published, so the published B number is a fair reference).

| Model | Sampler | FID-50K | sFID | IS | Precision | Recall |
|---|---|---|---|---|---|---|
| SiT-B/2, published | SDE 250 | 33.0 | | | | |
| SiT-B/2 + REPA, published (aligns to a pretrained DINOv2 encoder) | SDE 250 | 24.4 | | | | |
| **Loom-B** | SDE 250 | **25.76** | 6.07 | 55.84 | 0.576 | 0.645 |
| Loom-B | ODE 50 | 28.13 | 6.17 | 53.13 | 0.569 | 0.634 |

Loom-B is 7.2 FID (22%) better than SiT-B/2 and 1.4 FID behind REPA, without any external encoder; the 50-step ODE also beats SiT-B/2's 250-step SDE. The relative gain grew with size (15% at S, 22% at B). REPA's alignment loss is orthogonal to the Loom changes and could be added on top. Same caveats as above (one seed, components not ablated). Grid: `runs/imagenet/loom_b_400k_preview.png`.

---

## 18. Code map

| File | What |
|---|---|
| `loom/model.py` | The transformer (section 5) |
| `loom/flow.py` | Objective, binding loss, guidance, samplers (sections 6, 8) |
| `loom/data.py`, `loom/checker.py` | ShapeWorld, hard negatives, programmatic grader |
| `loom/celeba.py` | CelebA preprocessing, attribute-to-caption grammar, negatives |
| `train.py` | Training (section 7), `--data shapes|celeba`, `--bind` |
| `distill.py` | Few-step conversion (section 9), `--target teacher|self` |
| `evaluate.py`, `eval_celeba.py` | Evaluation (section 12) |
| `cloud/` | ImageNet benchmark: `models.py` (SiT, LoomC), `prepare_imagenet.py`, `train.py`, `sample.py`, `preview.py`, `pipeline.sh`, `next_loom_b.sh` |

## Appendix: research basis

Five literature sweeps (to October 2026) informed every choice. Key sources: SD3 (2403.03206), JiT (2511.13720), REPA (2410.06940), HASTE (2505.16792), iREPA (2512.10794), VA-VAE (2501.01423), REPA-E (2504.10483), RAE (2510.11690), Scale-RAE (2601.16208), DiT-Air (2503.10618), Z-Image (2511.22699), Qwen-Image (2508.02324), guidance interval (2404.07724), CFG re-test (2608.16786), Decoupled MeanFlow (2510.24474), DMD2 (2405.14867), Flow-GRPO (2505.05470), Pref-GRPO (2508.20751), GenEval 2 (2512.16853), Kamath et al. (2409.17958), Krojer et al. (2305.16397).
