# Plan: from toy Loom to a 4B text-to-image model

Goal: a roughly 4B-parameter Loom model, trained on hundreds of millions of captioned images at up to
1024px, good enough for a fair visual side-by-side with open models like Stable Diffusion and FLUX.

Ground rules:
- Every phase ends with a go / stop check, so money is only spent after the previous step earned it.
- All costs are estimates (H100 at about $2-2.5 per hour), to be replaced by measured numbers.
- Items marked (verify) must be checked before relying on them.

---

## Phase 0. Validate the recipe (now, existing Colab credits)

| Task | Cost | Done when |
|---|---|---|
| Finish the CelebA diagnostics: prompted FID, caption-sampled FID, copy check | Already paid | We know whether the 6.27 prompt-free FID is only the weak no-caption branch |
| Fix the no-caption branch in code: caption-dropped examples drawn from naturally sampled photos | About a day of code | Fix tested on the Mac |
| ImageNet benchmark: Loom-S, 400K steps, against published SiT-S/2 (57.6) | About 21 A100-hours | Pipeline check passes; FID measured with the official evaluator |

**Go on if:** Loom-S scores about 57 or better and nothing in the diagnostics points to a basic flaw.

---

## Phase 1. Real text-to-image at small scale (about 1-2 months, about $5-15K)

The goal is not a good model yet. It's a pipeline that works on real data, and a scaling curve that predicts what 4B will do.

**Engineering (I can write most of this code):**
1. **Latent space.** Use an existing open autoencoder first (for example the one shipped with FLUX.2 [klein], license to check (verify)); train our own aligned autoencoder only if needed.
2. **Text encoder.** Frozen open LLM or VLM (Qwen3 class, Apache 2.0), several internal layers, plus Loom's 2-layer refiner.
3. **Multi-GPU training.** Sharded data-parallel training (FSDP), bf16, activation checkpointing, streaming data, aspect-ratio buckets, checkpoints to cloud storage with auto-resume (the same pattern as the Colab notebook).
4. **Structured captions.** A VLM writes a JSON description per image (objects, attributes, relations, counts, visible text, style), rendered to captions of random length. This is what caption-first sampling needs on open-domain data.
5. **Caption-first sampling for open-domain data.** Generalise from fixed face facets to structured fields (object types, attribute values, relation types).
6. **Evaluation harness.** GenEval / GenEval 2, DPG-Bench, T2I-CompBench, FD-DINOv2, a rare-combination test like our face one, and small blind human comparisons.

**Data:** 10-50M permissively licensed images. Candidates: PD12M, a public-domain set with captions (verify); license-filtered public pools; synthetic text-rendering images. Re-captioned in structured form.

**Scaling ladder at 256px**, each size trained near compute-optimal (about 200 image tokens per parameter, Abra 2026):

| Model | Training images (approx.) | H100-hours (approx.) |
|---|---|---|
| 100M | about 80M | about 15 |
| 300M | about 230M | about 110 |
| 1B | about 780M | about 1,300 |

Plus the same 300M run **without** caption-first sampling, as the controlled test of our one validated idea on real captions.

**Go on if:**
- quality improves smoothly and predictably with size (a clean scaling curve);
- at 1B, Loom matches or beats a standard baseline trained with the same compute on GenEval and DPG-Bench;
- caption-first sampling still helps on real captions.

**Stop or rethink if** the curve is erratic, or Loom loses to the baseline at equal compute.

---

## Phase 2. The data engine (2-3 months, in parallel with phase 1; about $20-60K plus any licensing)

| Step | What | Why |
|---|---|---|
| Sourcing | 300M to 1B image-text pairs: licensed stock, public-domain and permissive collections, carefully chosen synthetic data | Size and licensing are the main limits at this scale |
| **Safety filtering (mandatory)** | CSAM screening through established hash-matching services, NSFW filtering | Legal and ethical requirement; public web datasets have contained such material |
| Clean-up | Deduplication (perceptual hashes and embeddings), quality and aesthetic filtering, watermark detection, minimum resolution 512px | Duplicates cause memorisation; junk wastes compute |
| Captioning | Structured VLM captions for every image (about 10,000-30,000 GPU-hours) | Our experiments showed captions drive prompt-following and how unstated attributes behave |
| Balance | Caption-first sampling over the structured fields; explicit coverage of rare combinations | Our single most effective lever |
| Legal | Licence review, opt-out compliance | Required before training a model you intend to release |

**Go on if:** at least 300M images pass filtering and captioning, and the data audit passes.

---

## Phase 3. The 4B pre-training run (about 1-2 months on 64-128 H100s)

**Model** (Loom v2 recipe, scaled):
- **Generator:** single-stream transformer, width about 3072, about 30-32 layers, about 24 heads, about 4B parameters. QK-norm, shared modulation, 2D rotary positions with text on the diagonal, SwiGLU.
- **Objective:** clean-image prediction with a velocity loss, logit-normal timesteps with a resolution-dependent shift.
- **Training aid:** REPA alignment to a frozen vision encoder for the first 30-40% of training, then switched off.
- **Data:** caption-first sampling, with the no-caption branch on naturally sampled images.

**Stages:** 256px for about 60-70% of the compute, then 512px for about 20%, then 1024px with aspect-ratio buckets for about 10-15%.

**Compute:**
- **Minimum credible:** about 30,000-50,000 H100-hours, about $60-120K.
- **Frontier-quality:** about 150,000+ H100-hours, $300K or more. For reference, Z-Image 6B used about 314K H800-hours.

**Infrastructure:** a reserved multi-node cluster, sharded training, checkpoints every 30 minutes to object storage, live dashboards, automatic evaluation every few thousand steps.

**Go on if:** held-out evaluations improve steadily through each stage.

---

## Phase 4. Post-training (about 1 month, about 5-15% extra compute)

1. **Fine-tuning** on a few thousand to tens of thousands of curated, high-quality images.
2. **Preference and reinforcement learning** (GRPO-style or DiffusionNFT-style), with pairwise reward models, programmatic checks (counts, attributes, OCR for text) and guards against reward hacking (KL penalty, ratio control). Always judged by evaluators that were *not* used as rewards.
3. **Fast version:** teacher-trajectory conversion (validated on our toy models), then a distribution-matching stage for 4-8 step generation.

## Phase 5. Evaluation and release

Public benchmarks (GenEval 2, DPG-Bench, OneIG, LongText), human preference tests, safety red-teaming, a model card, and the licence decision.

---

## Budget and timeline (estimates)

| Phase | Cost | Time |
|---|---|---|
| 0. Validate | Existing credits | 2-4 weeks |
| 1. Small-scale text-to-image + scaling ladder | $5-15K | 1-2 months |
| 2. Data engine | $20-60K + licensing | 2-3 months (parallel) |
| 3. 4B pre-training | $60-120K minimum; $300K+ for frontier quality | 1-2 months |
| 4. Post-training | $10-50K | About 1 month |
| Contingency (failed runs, ablations) | +30-50% | n/a |
| **Total** | **about $100-250K for a credible 4B model; about $0.5-1M to compete with the best open models** | **About 6-9 months** |

**People:** realistically 3-6, covering distributed training, data pipelines, evaluation, and part-time safety and legal. I can write and debug most of the code, design and analyse the experiments, and draft documentation. Provisioning compute, signing data licences and making legal decisions need people.

**Funding routes to look into:** cloud-provider startup and AI credit programmes, academic compute grants, research partnerships. Check current terms; they change often.

---

## The next 2-4 weeks

1. Finish the CelebA diagnostics and fix the no-caption branch.
2. Run the ImageNet Loom-S benchmark on Colab.
3. Start phase 1 engineering on a single GPU: Loom in a latent space with a Qwen3-class text encoder, on a small permissive captioned dataset. Testable on Colab before any cluster is rented.
4. Apply for compute credits in parallel.
