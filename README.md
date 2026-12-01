<div align="center">

# Loom and Weft

### A Compact Flow-Matching Transformer and Routed Entity Conditioning for Compositional Image Generation

**Nishant Sirohi**

Technical report, December 2026

[Paper (LaTeX source)](paper/main.tex) · [Design document](docs/DESIGN.md) · [Weft](docs/WEFT.md) · [Negative results](docs/IDEAS.md) · [Raw results](results/)

</div>

<p align="center">
  <img src="paper/figures/imagenet_loom_s_and_b.jpg" width="100%" alt="Loom-S and Loom-B ImageNet 256 samples">
  <br><em>Class-conditional ImageNet 256×256 after 400K steps. Rows 1-2: Loom-S (23M parameters) without and with guidance. Rows 3-4: Loom-B (91M).</em>
</p>

## Abstract

We present **Loom**, a single-stream flow-matching transformer for image generation written from scratch in PyTorch. Loom combines:
- clean-image (x) prediction with a velocity-space loss;
- logit-normal timestep sampling;
- joint attention over condition and image tokens;
- shared adaptive normalisation;
- 2D rotary positions, QK-normalisation and SwiGLU.

Under an identical protocol on class-conditional ImageNet 256×256 (400K steps, batch 256, no guidance, FID-50K with the ADM evaluator):
- **Loom-S** reaches **FID 49.8** against 58.9 for our SiT-S/2 reproduction (57.6 published), with 30% fewer parameters.
- **Loom-B** reaches **25.8** against the published 33.0 of SiT-B/2. That is close to SiT-B/2 with representation alignment (24.4), without any pretrained encoder.

We then study text conditioning on small, controlled benchmarks with programmatic grading. On CelebA 64×64 with attribute captions, sampling captions first and images second raises accuracy on a rare attribute combination from 15.6% to 73.4% at equal training cost.

We introduce **Weft**: each entity phrase of a prompt is encoded separately, and image tokens compete for the phrases through a learned routing bias in attention. On a synthetic multi-object benchmark with colour-shape pairs held out of training, over four seeds:

| Model | Accuracy on held-out pairs |
|---|---|
| **Weft** | **88.3 ± 2.3%** |
| Ablation without routing | 81.2 ± 5.8% |
| Loom | 71.3 ± 13.1% |

The baseline's variance comes from runs that fail almost completely on individual held-out pairs, which Weft did not do in any run. **The Weft results are preliminary:** they did not meet our pre-registered decision rule, and a pre-registered replication has not been completed.

We release code, evaluation tools, raw results and a log of ten ideas that did not work.

## Results

### Class-conditional ImageNet 256×256

400K steps, batch 256, no guidance, 50K samples, official ADM evaluator. Both S-size models were trained with the same pipeline on one H200.

| Model | Params | Sampler | FID ↓ | sFID ↓ | IS ↑ | Precision ↑ | Recall ↑ |
|---|---|---|---|---|---|---|---|
| SiT-S/2, published | 33M | SDE 250 | 57.6 | | | | |
| SiT-S/2, our reproduction | 32.9M | SDE 250 | 58.85 | 9.53 | 24.28 | 0.402 | 0.602 |
| **Loom-S** | **23.1M** | SDE 250 | **49.85** | **8.42** | **28.07** | 0.445 | **0.617** |
| Loom-S | 23.1M | ODE 50 | 52.27 | 8.55 | 27.37 | **0.449** | 0.604 |
| SiT-B/2, published | 130M | SDE 250 | 33.0 | | | | |
| SiT-B/2 + REPA, published (uses DINOv2) | 130M | SDE 250 | 24.4 | | | | |
| **Loom-B** | **91.3M** | SDE 250 | **25.76** | 6.07 | 55.84 | 0.576 | 0.645 |
| Loom-B | 91.3M | ODE 50 | 28.13 | 6.17 | 53.13 | 0.569 | 0.634 |

- Our SiT-S/2 lands within 1.3 FID of the published number, which checks the pipeline.
- Loom's gain is 15% at S size and 22% at B size.
- Caveats: one training run per model, and the gain is not yet attributed to individual components.

<p align="center"><img src="paper/figures/imagenet_s_sit_vs_loom.jpg" width="100%" alt="SiT-S vs Loom-S"><br><em>SiT-S/2 (rows 1-2) vs Loom-S (rows 3-4), same classes and noise.</em></p>

### Text-conditioned faces (CelebA 64×64)

Captions are rendered from CelebA's attributes. An attribute classifier judges each face: a prompt counts as correct only if every stated attribute is recognised.

| Caption-first vs natural sampling (12M model, 16K steps, same cost) | Natural | Caption-first |
|---|---|---|
| All attributes correct, guidance 2 | 73.7% | **78.5%** |
| All attributes correct, guidance 3 | 82.5% | **86.3%** |
| "young man with a bald head" (0.55% of photos) | 15.6% | **73.4%** |
| "man with blond hair" (0.85% of photos) | 32.8% | **71.9%** |

<p align="center"><img src="paper/figures/celeba_showcase.jpg" width="70%" alt="Face samples"><br><em>Text-conditioned Loom on CelebA 64×64, one prompt per row.</em></p>

Also in the paper:
- **A larger 47.6M model:** 87.4% all-correct at guidance 3.
- **Few-step distillation:** with teacher-trajectory distillation, 8 network calls match the full 100-call model.
- **Higher resolution:** a 128px run improved detail but lost realism at this model size.
- **Judging an outside model:** our judge misreads Stable Diffusion's images, so judged scores against outside models can't be trusted.

### Weft: routed entity conditioning

<p align="center">
  <img src="paper/figures/heldout_pairs.png" width="48%" alt="Held-out pair accuracy">
  <img src="paper/figures/length_generalisation.png" width="48%" alt="Length generalisation">
</p>

**Left:** accuracy on each colour-shape pair never seen in training, one point per training run and pair. Loom usually learns each pair (80-93%) but in 3 of 5 runs fails almost completely on one of them. Weft stays at 84% or above on every pair in every run.

**Right:** all models are trained on 1-3 objects. Separate phrase encoding, with or without routing, degrades more slowly beyond that range.

| Prompt (guidance 3) | Loom (5 seeds) | Units, no routing (4) | Weft (4) |
|---|---|---|---|
| 1 / 2 / 3 objects | 100.0 / 96.1 / 84.3% | 100.0 / 95.2 / 86.2% | 99.9 / 93.2 / 84.9% |
| 4 / 5 / 6 objects | 68.9 / 35.3 / 13.1% | 67.2 / 40.3 / 24.1% | 63.5 / 42.8 / 26.7% |
| Held-out colour-shape pairs | 71.3 ± 13.1% | 81.2 ± 5.8% | **88.3 ± 2.3%** |

<p align="center"><img src="paper/figures/weft_routing_samples.png" width="45%" alt="Weft samples with routing maps"><br><em>Weft samples; under each image, every token is coloured by the object its routing chose.</em></p>

**Status:** the decision rule fixed before these runs asked for Weft to beat the no-routing ablation by 10+ points beyond seed noise; the observed margin is +7.1 ± 7.1. The reliability effect was found after looking at the data, and its pre-registered replication (12 fresh seeds per model) has not been completed. Treat Weft as a promising hypothesis, not an established result.

## Repository layout

```
loom/            Loom model, flow objective and samplers, ShapeWorld data and grader, CelebA and COCO pipelines
weft/            Weft model (routing and no-routing ablation) and the MultiShape benchmark
cloud/           ImageNet 256 benchmark: SiT and class-conditional Loom, latent preparation, training, sampling
colab/           Notebook generators for Google Colab (faces at 47.6M, Weft experiments)
train.py         Text-conditioned training (--data shapes | celeba | coco)
weft_exp.py      Weft experiments: train / eval / compare (Loom, units, Weft, Composable Diffusion)
eval_celeba.py   Face judge, adherence, rare combinations, unprompted attributes
evaluate.py, fid_celeba.py, prompted_eval.py, caption_fid.py, eval_coco.py, distill.py, sd_compare.py
docs/            Full design notes, Weft method and results log, ideas log, scaling and paper plans
results/         Raw evaluation outputs behind every number in the paper
paper/           LaTeX source and figures
```

`daes.py` and `facet.py` are kept as a record of two failed algorithms (see `docs/IDEAS.md` and `docs/FACET.md`).

## Reproducing

Python 3.12 and PyTorch 2.x. Install the dependencies with:

```bash
pip install -r requirements.txt
```

**Weft on MultiShape.** The data is generated on the fly. About 40 minutes per model on an M4 Max, or about 90 minutes on a Colab T4.

```bash
python weft_exp.py train --model loom  --run_dir runs/weft/loom  --seed 1
python weft_exp.py train --model units --run_dir runs/weft/units --seed 1
python weft_exp.py train --model weft  --run_dir runs/weft/weft  --seed 1
python weft_exp.py eval --run_dir runs/weft/weft --seed 1 --n_per_count 300 --n_heldout 1000
python weft_exp.py compare --run_dirs runs/weft/loom runs/weft/units runs/weft/weft
```

**ImageNet 256.** You need the ImageNet-1k training set (accept its licence on Hugging Face) and the ADM evaluator with `VIRTUAL_imagenet256_labeled.npz`. Loom-S trained at about 5,900 images per second on one H200, so 400K steps took about 5 hours.

```bash
python cloud/prepare_imagenet.py --src <imagenet parquet dir> --classes <classes.py> --out latents
python cloud/train.py --arch loom --size S --data latents --out runs/loom_s2
python cloud/sample.py --ckpt runs/loom_s2/ckpt.pt --out samples/loom_s2.npz --sampler sde --steps 250
```

**Faces.** `colab/loom_v2_celeba.ipynb` downloads CelebA (the `tpremoli/CelebA-attrs` parquet files on Hugging Face) and preprocesses it. To do it locally instead, put the parquet files in `data/celeba/raw` and run `python -m loom.celeba`. Then:

```bash
python train.py --data celeba --out runs/celeba --spec_first 1.0
python eval_celeba.py judge
python eval_celeba.py eval --ckpt runs/celeba/ckpt.pt
```

## Data and licences

- **Code:** MIT licence (see [LICENSE](LICENSE)).
- **Paper text and figures:** CC BY 4.0.
- **Not included:** no training data, CelebA images or model weights are in this repository. CelebA is licensed for non-commercial research only, and ImageNet and COCO have their own terms.
- **Figures** contain only generated images.

## Citation

```bibtex
@misc{sirohi2026loom,
  title  = {Loom and Weft: A Compact Flow-Matching Transformer and Routed Entity Conditioning for Compositional Image Generation},
  author = {Sirohi, Nishant},
  year   = {2026},
  note   = {Technical report},
  url    = {https://github.com/nishantsirohi23/loom}
}
```

## Acknowledgements

The code, experiments and this report were developed with substantial assistance from Claude (Anthropic), an AI assistant, which wrote much of the code and drafted text under the author's direction. All reported numbers were produced by the released code.
