"""Training batches, dynamic (L2RW-inspired) synthetic weights and one guarded optimizer step."""
from contextlib import nullcontext

import numpy as np
import torch
from torch.func import functional_call
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import affine

from .models import MEAN, STD


def training_batch(images, seed, update, augmentation):
    """uint8 N x 224 x 224 -> normalized float N x 3 x 224 x 224 with optional mild affine.

    The affine parameters come from a local generator keyed by (seed, update), so a retried
    or resumed update sees exactly the same augmentation.
    """
    values = torch.from_numpy(np.asarray(images).copy()).unsqueeze(1).float().div(255)
    if augmentation:
        generator = np.random.default_rng(np.random.SeedSequence([seed, update, 314159]))
        low, high = augmentation['rotation_degrees']
        shift_low, shift_high = augmentation['translation_pixels']
        scale_low, scale_high = augmentation['scale']
        for position in range(len(values)):
            angle = float(generator.uniform(low, high))
            translation = generator.integers(shift_low, shift_high + 1, size=2).tolist()
            scale = float(generator.uniform(scale_low, scale_high))
            values[position] = affine(values[position], angle=angle, translate=translation, scale=scale,
                                      shear=[0., 0.], interpolation=InterpolationMode.BILINEAR, fill=[0.])
    return values.repeat(1, 3, 1, 1).sub(MEAN).div(STD)


def constrained_weights(scores, groups, strength, clamp):
    """Turn meta-scores into weights while keeping each label/view group's total weight in the batch."""
    weights = torch.ones_like(scores)
    for group in np.unique(groups):
        positions = torch.as_tensor(np.flatnonzero(groups == group), device=scores.device)
        positive = scores[positions].clamp_min(0)
        if positive.sum() > 0:
            normalized = (positive / positive.mean()).clamp(*clamp)
            weights[positions] = 1 + strength * (normalized / normalized.mean() - 1)
    return weights


def dynamic_weights(model, batch, targets, mask, reference, reference_targets, reference_mask, groups,
                    learning_rate, strength, clamp):
    """Weights for the 16 synthetic images from a virtual SGD step at epsilon = 0 (model is not changed).

    The virtual step is taken in eval mode and FP32; the reference batch is 16 real training images that are
    not in the current real batch. Real images keep weight 1.
    """
    parameters = dict(model.named_parameters())
    buffers = {name: value.clone() for name, value in model.named_buffers()}
    was_training = model.training
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if batch.is_cuda else []
    model.eval()
    try:
        epsilon = torch.zeros(16, device=batch.device, requires_grad=True)
        logits = functional_call(model, (parameters, buffers), (batch[16:],), strict=True)
        element = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets[16:], reduction='none')
        observed = mask.sum(0)
        synthetic_loss = (element * mask[16:] / observed.clamp_min(1))[..., observed > 0].mean(1)
        gradients = torch.autograd.grad((synthetic_loss * epsilon).sum(), tuple(parameters.values()), create_graph=True)
        virtual = {name: value - learning_rate * gradient for (name, value), gradient in zip(parameters.items(), gradients)}
        reference_logits = functional_call(model, (virtual, buffers), (reference,), strict=True)
        reference_element = torch.nn.functional.binary_cross_entropy_with_logits(reference_logits, reference_targets,
                                                                                 reduction='none')
        observed = reference_mask.sum(dim=0)
        reference_loss = ((reference_element * reference_mask).sum(dim=0) / observed.clamp_min(1))[observed > 0].mean()
        scores = -torch.autograd.grad(reference_loss, epsilon)[0].detach()
        if not torch.isfinite(scores).all():
            raise FloatingPointError('Nonfinite meta-gradient')
        return torch.cat((torch.ones(16, device=batch.device), constrained_weights(scores, groups, strength, clamp)))
    finally:
        model.train(was_training)
        torch.set_rng_state(cpu_rng)
        if batch.is_cuda:
            torch.cuda.set_rng_state_all(cuda_rng)


def outer_step(model, optimizer, scheduler, scaler, batch, targets, mask, weights):
    """One AdamW step on the weighted masked BCE. Returns (success, loss).

    With FP16 on GPU an overflowing step is skipped by the gradient scaler; it is then not counted,
    the learning rate does not advance and batch-norm buffers and RNG state are restored.
    """
    buffers = {name: value.clone() for name, value in model.named_buffers()}
    rng = (torch.get_rng_state(), torch.cuda.get_rng_state_all() if batch.is_cuda else [])
    optimizer.zero_grad(set_to_none=True)
    autocast = torch.autocast('cuda', dtype=torch.float16) if batch.is_cuda else nullcontext()
    with autocast:
        element = torch.nn.functional.binary_cross_entropy_with_logits(model(batch), targets, reduction='none')
        observed = mask.sum(0)
        loss = ((element * mask * weights[:, None]).sum(0) / observed.clamp_min(1))[observed > 0].mean()
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite training loss')
    old_scale = scaler.get_scale()
    scaler.scale(loss).backward()
    if batch.is_cuda:
        scaler.step(optimizer)
        scaler.update()
        success = scaler.get_scale() >= old_scale
    else:
        success = all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)
        if success:
            optimizer.step()
    if success:
        scheduler.step()
    else:
        for name, value in model.named_buffers():
            value.copy_(buffers[name])
        torch.set_rng_state(rng[0])
        if batch.is_cuda:
            torch.cuda.set_rng_state_all(rng[1])
    return bool(success), float(loss.detach())
