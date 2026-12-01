# Stable Diffusion 1.5 vs Loom v2 (Mac, 40k steps, 12M): by-eye check

Judge scores (CelebA-trained attribute judge, 500 prompts): SD 1.5 all-facets 42.0%, Loom v2 w=2 81.3%.
These scores are not a fair comparison. The judge misreads SD's images (different framing, black-and-white
photos, children, a tighter or looser face). In 12 faces the judge marked as the wrong gender, about 7
were actually correct; in 12 marked as missing a hat, about 6 had one.

By-eye grading, all stated attributes per prompt, same prompts, one seed, 64x64, one grader, not blinded:

| Prompt set | Loom v2 (w=2) | SD 1.5 (guidance 7.5) |
|---|---|---|
| 30 random prompts (suite 0-29) | about 28-29 / 30 | about 28 / 30 |
| 40 hat prompts (suite 300-339) | about 36 / 40 | about 31-35 / 40 |
| 40 glasses prompts (suite 400-439) | about 33 / 40 | about 32 / 40 |

SD failure modes: faces off-centre or cut off (partly our fixed crop of its 512px image), black-and-white
vintage photos for hat prompts, hat left out, children for "young man", one wrong gender.
Loom failure modes: beard left out when asked, "glasses" drawn as sunglasses (CelebA's Eyeglasses label
includes sunglasses), occasional distorted faces.
Realism: SD clearly better (texture, lighting, detail).

Grids: loom_vs_sd_random_*.png, loom_vs_sd_hat_*.png, loom_vs_sd_glasses_*.png (left Loom, right SD).
Loom hat/glasses images were generated on CPU at w=2, 50 steps, seed 0 (prompts 300-339 and 400-439).
