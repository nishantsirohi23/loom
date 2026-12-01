"""Loom objective, guidance and samplers.

Convention: x_t = (1 - t) * x + t * eps,  t in [0, 1],  t = 1 is pure noise.
Velocity v = dx_t/dt = eps - x, and from a clean-image prediction x_hat:
    v_hat = (x_t - x_hat) / t
A deterministic jump from t to s < t along the predicted straight line is
    x_s = (s / t) * x_t + (1 - s / t) * x_hat          (DDIM / Euler step)
"""
from __future__ import annotations

import torch

T_EPS = 0.05  # clamp for 1/t, as in JiT


def logit_normal(n, mean, std, device, generator=None):
    """SD3 timestep density: concentrates training on mid noise levels, where the
    learning signal is (at t ~ 0 or 1 the optimal prediction is a trivial mean)."""
    return torch.sigmoid(torch.randn(n, device=device, generator=generator) * std + mean)


def shift_t(t, alpha):
    """Resolution / dimension shift (SD3, RAE): more redundant signals need more noise."""
    return alpha * t / (1 + (alpha - 1) * t)


def _bc(t):
    return t.view(-1, 1, 1, 1)


def interpolate(x, eps, t):
    return (1 - _bc(t)) * x + _bc(t) * eps


def step(x_t, x_hat, t, s):
    """Jump from t to s using the clean prediction (s, t are (B,) tensors)."""
    r = _bc(s / t)
    return r * x_t + (1 - r) * x_hat


def v_loss(x_hat, x, t):
    """Per-sample velocity-space MSE for an x-prediction network:
    ||v_hat - v||^2 = ||x_hat - x||^2 / t^2 (JiT: x-prediction with v-loss)."""
    w = 1.0 / t.clamp(min=T_EPS) ** 2
    return ((x_hat.float() - x.float()) ** 2).mean(dim=(1, 2, 3)) * w


def binding_margin_loss(loss_pos, loss_neg, margin):
    """Hinge on the denoising-loss ratio between the true caption and a hard-negative
    caption, evaluated on the same (x_t, t, eps).

    The denoising loss is a bound on -log p(x | c) (it is what Diffusion Classifier uses
    to classify), so  L(c_neg) - L(c) ~ log p(x|c) - log p(x|c_neg).  Requiring
    L(c_neg) >= (1 + margin) * L(c)  forces the model to assign the image a higher
    likelihood under its own caption than under the minimal edit of that caption that
    swaps an attribute binding, flips a relation, or changes a count. Bounded: once the
    margin is met the term is zero, so it cannot run away like an unbounded contrast.
    """
    return torch.relu(loss_pos * (1 + margin) - loss_neg).mean() if loss_pos.numel() else loss_pos.sum()


# --------------------------------------------------------------------------- guidance

def guided_prediction(model, x, t, txt, mask, null_txt, null_mask, w=1.0, interval=(0.0, 1.0),
                      neg_txt=None, neg_mask=None, w_neg=0.0, n_neg=1, weak=None, w_weak=1.0):
    """Classifier-free guidance in x-space (equivalent to v-space at a fixed t), applied only
    inside a noise interval (Kynkaanniemi et al. 2024), plus optional contrastive-negative
    guidance: push away from the predictions for hard-negative prompts.

        x_hat = x_c + (w - 1) (x_c - x_u) + w_neg (x_c - mean_k x_neg_k) + (w_weak - 1) (x_c - x_weak)

    neg_txt/neg_mask hold n_neg negatives per sample, laid out as (n_neg * B, L, D).
    weak = (weak_model, weak_txt, weak_mask) enables autoguidance (Karras et al. 2024): extrapolate
    away from a smaller, less-trained model given the SAME prompt. Its errors resemble the main
    model's but larger, so the difference points at error rather than at "more of the prompt".
    """
    B = x.shape[0]
    t_val = float(t[0])
    use_cfg = w != 1.0 and interval[0] <= t_val <= interval[1]
    use_neg = neg_txt is not None and w_neg != 0.0 and interval[0] <= t_val <= interval[1]
    xs, ts, txts, masks = [x], [t], [txt], [mask]
    if use_cfg:
        xs.append(x); ts.append(t); txts.append(null_txt); masks.append(null_mask)
    if use_neg:
        xs.append(x.repeat(n_neg, 1, 1, 1)); ts.append(t.repeat(n_neg)); txts.append(neg_txt); masks.append(neg_mask)
    out = model(torch.cat(xs), torch.cat(ts), mask=torch.cat(masks), txt=torch.cat(txts)).float()
    x_c = out[:B]
    x_hat = x_c
    i = B
    if use_cfg:
        x_u = out[i:i + B]
        i += B
        x_hat = x_hat + (w - 1.0) * (x_c - x_u)
    if use_neg:
        x_n = out[i:].view(n_neg, B, *x.shape[1:]).mean(0)
        x_hat = x_hat + w_neg * (x_c - x_n)
    if weak is not None and w_weak != 1.0 and interval[0] <= t_val <= interval[1]:
        weak_model, weak_txt, weak_mask = weak
        x_weak = weak_model(x, t, mask=weak_mask, txt=weak_txt).float()
        x_hat = x_hat + (w_weak - 1.0) * (x_c - x_weak)
    return x_hat


@torch.no_grad()
def sample(model, txt, mask, null_txt, null_mask, steps=50, w=1.0, interval=(0.0, 1.0),
           neg_txt=None, neg_mask=None, w_neg=0.0, n_neg=1, seed=0, shift=1.0,
           weak=None, w_weak=1.0, sampler="euler"):
    """Deterministic ODE sampler on the x-prediction flow.

    euler: x_s = (s/t) x_t + (1 - s/t) x_hat, one guided prediction per step.
    heun : second order; average the velocity at t and at the Euler proposal for s
           (two guided predictions per step, the last step stays Euler since v is undefined at s = 0).
    """
    B = txt.shape[0]
    dev = txt.device
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(B, 3, model.img_res, model.img_res, generator=g).to(dev)
    ts = shift_t(torch.linspace(1.0, 0.0, steps + 1), shift).tolist()

    def pred(x_in, t_in):
        return guided_prediction(model, x_in, t_in, txt, mask, null_txt, null_mask, w, interval,
                                 neg_txt, neg_mask, w_neg, n_neg, weak, w_weak)

    for i in range(steps):
        t = torch.full((B,), ts[i], device=dev)
        s = torch.full((B,), ts[i + 1], device=dev)
        x_hat = pred(x, t)
        x_next = step(x, x_hat, t, s)
        if sampler == "heun" and ts[i + 1] > 0:
            v1 = (x - x_hat) / t.view(-1, 1, 1, 1)
            v2 = (x_next - pred(x_next, s)) / s.view(-1, 1, 1, 1)
            x_next = x + (s - t).view(-1, 1, 1, 1) * 0.5 * (v1 + v2)
        x = x_next
    return x


@torch.no_grad()
def sample_flow_map(model, txt, mask, steps=4, w=1.0, seed=0):
    """Few-step sampler for the distilled flow-map student: one network evaluation per
    step, guidance baked in through the w input (no unconditional pass)."""
    B = txt.shape[0]
    dev = txt.device
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(B, 3, model.img_res, model.img_res, generator=g).to(dev)
    d = torch.full((B,), 1.0 / steps, device=dev)
    wv = torch.full((B,), float(w), device=dev)
    for k in range(steps):
        t = torch.full((B,), 1.0 - k / steps, device=dev)
        s = torch.full((B,), max(0.0, 1.0 - (k + 1) / steps), device=dev)
        x_hat = model(x, t, mask=mask, txt=txt, d=d, w=wv).float()
        x = step(x, x_hat, t, s)
    return x


def to_uint8(x):
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
