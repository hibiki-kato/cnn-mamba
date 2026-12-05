#!/usr/bin/env python3
"""Train the reproducible CNN--Mamba-k7 candidate classifier."""

import argparse
import itertools
import json
import logging
import math
import os
from pathlib import Path, PosixPath
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset

from .model import SpliceMamba
from .evidence_tracks import CHANNELS as EVIDENCE_CHANNELS, MODES as EVIDENCE_MODES
from .evidence_tracks import configure as configure_evidence, pack_window, unpack_evidence
from .window_storage import WindowStore
from .common import (
    BinnedPR,
    format_metrics,
    initialize_like_original,
    splice_candidate_masks,
    start_stop_candidate_masks,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "data" / "processed" / "w10"
DEFAULT_SEED = 42


def load_weights_checkpoint(path):
    """Safely load project checkpoints whose metadata may contain PosixPath."""
    with torch.serialization.safe_globals([PosixPath]):
        return torch.load(path, map_location="cpu", weights_only=True)


def ap_or_loss_stop_decision(
    history, patience, min_epochs=0, ap_delta=0.001, loss_delta=1e-5,
):
    """Stop once neither validation mean AP nor validation loss has improved.

    An epoch improves AP if it exceeds the best AP so far by more than
    ``ap_delta``, and improves loss if it is below the lowest loss so far by more
    than ``loss_delta``. Training stops when the latest improvement of either is
    ``patience`` or more epochs old and at least ``min_epochs`` epochs are done.
    LR reductions do not reset the count. ``history`` rows need ``epoch``,
    ``mean_AP`` and ``validation_loss``.
    """
    best_ap, best_loss = -math.inf, math.inf
    last_ap = last_loss = 0
    epoch = 0
    for row in history:
        epoch = int(row["epoch"])
        if row["mean_AP"] > best_ap + ap_delta:
            best_ap, last_ap = row["mean_AP"], epoch
        if row["validation_loss"] < best_loss - loss_delta:
            best_loss, last_loss = row["validation_loss"], epoch
    stale = epoch - max(last_ap, last_loss)
    return {
        "stop": epoch >= min_epochs and stale >= patience,
        "epoch": epoch, "stale_epochs": stale,
        "last_ap_improvement": last_ap, "last_loss_improvement": last_loss,
    }


def cosine_learning_rate(step, base_lr, schedule_steps, warmup_steps):
    """Warm up, cosine-decay to 0.1x, then remain at that floor."""
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = min(
        1.0,
        (step - warmup_steps) / max(schedule_steps - warmup_steps, 1),
    )
    return base_lr * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))


class PUDataset(Dataset):
    def __init__(
        self, directory, require_phase=False, require_cds=False,
        require_cds_boundary=False, require_start_stop_weights=False,
        start_stop_weight_root=None,
        propensity_root=None, require_splice_weights=False,
    ):
        directories = directory if isinstance(directory, (list, tuple)) else [directory]
        self._windows = WindowStore(directories)
        self.files = self._windows.files
        self.require_phase = require_phase
        self.require_cds = require_cds
        self.require_cds_boundary = require_cds_boundary
        self.require_splice_weights = require_splice_weights
        self.require_start_stop_weights = require_start_stop_weights
        self.start_stop_weight_root = (
            None if start_stop_weight_root is None
            else Path(start_stop_weight_root)
        )
        self.propensity_root = (
            None if propensity_root is None else Path(propensity_root)
        )
        if require_cds_boundary and not require_cds:
            raise ValueError("CDS boundary masks require CDS labels")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        with self._windows.load(index) as data:
            keys = (
                "sequence",
                "labels",
                "start_stop_labels",
                "splice_ignore",
                "start_stop_ignore",
                "reference_labels",
                "reference_start_stop_labels",
            )
            # Some regenerated baseline-only grids omit PU-ignore arrays. They
            # are unused in baseline mode, so materialize all-false masks while
            # preserving the historical tuple layout.
            sequence = data["sequence"]
            arrays = []
            for key in keys:
                legacy_key = {
                    "reference_labels": "chess_labels",
                    "reference_start_stop_labels": "chess_start_stop_labels",
                }.get(key)
                if key in data:
                    value = data[key]
                elif legacy_key is not None and legacy_key in data:
                    value = data[legacy_key]
                elif key in {"splice_ignore", "start_stop_ignore"}:
                    value = np.zeros_like(sequence)
                else:
                    raise KeyError(f"missing required array {key!r} in {self.files[index]}")
                arrays.append(torch.from_numpy(value.astype(np.int64, copy=False)))
            if self.require_phase:
                for key in (
                    "phase_labels", "phase_mask",
                    "reference_phase_labels", "reference_phase_mask",
                ):
                    if key not in data:
                        raise KeyError(
                            f"missing phase array {key!r} in {self.files[index]}; "
                            "regenerate with --include-phase-labels"
                        )
                    arrays.append(
                        torch.from_numpy(data[key].astype(np.int64, copy=False))
                    )
            if self.require_cds:
                for key in ("cds_labels", "reference_cds_labels"):
                    if key not in data:
                        raise KeyError(
                            f"missing CDS array {key!r} in {self.files[index]}; "
                            "regenerate with current prepare_droso"
                        )
                    arrays.append(
                        torch.from_numpy(data[key].astype(np.int64, copy=False))
                    )
            if self.require_phase and self.require_cds:
                for key in (
                    "joint_frame_mask", "reference_joint_frame_mask",
                ):
                    value = (
                        data[key] if key in data
                        else np.ones_like(sequence, dtype=np.bool_)
                    )
                    arrays.append(
                        torch.from_numpy(value.astype(np.int64, copy=False))
                    )
            if self.require_cds_boundary:
                for key in (
                    "cds_boundary_mask", "reference_cds_boundary_mask",
                ):
                    if key not in data:
                        raise KeyError(
                            f"missing CDS boundary array {key!r} in "
                            f"{self.files[index]}; regenerate with "
                            "--cds-boundary-radius"
                        )
                    arrays.append(
                        torch.from_numpy(data[key].astype(np.int64, copy=False))
                    )
            if self.require_splice_weights:
                value = data['splice_weights']
                if value.shape != sequence.shape:
                    raise ValueError(f'Wrong splice_weights shape in {self.files[index]}')
                arrays.append(torch.from_numpy(value.astype(np.float32, copy=False)))
            if self.require_start_stop_weights:
                key = "start_stop_weights"
                if key in data:
                    value = data[key]
                elif self.start_stop_weight_root is not None:
                    source = Path(self.files[index])
                    sidecar = (
                        self.start_stop_weight_root / source.parent.name / source.name
                    )
                    if not sidecar.is_file():
                        raise FileNotFoundError(
                            f"missing start/stop weight sidecar for {source}: {sidecar}"
                        )
                    with np.load(sidecar) as weight_data:
                        if key not in weight_data:
                            raise KeyError(f"missing {key!r} in {sidecar}")
                        value = weight_data[key]
                else:
                    raise KeyError(
                        f"missing training weight array {key!r} in "
                        f"{self.files[index]}; regenerate with "
                        "--label-policy task_soft or supply "
                        "--start-stop-weight-root"
                    )
                if value.shape != sequence.shape:
                    raise ValueError(
                        f"{self.files[index]} {key} shape {value.shape} != "
                        f"sequence shape {sequence.shape}"
                    )
                arrays.append(torch.from_numpy(
                    value.astype(np.float32, copy=False)
                ))
            if self.propensity_root is not None:
                source = Path(self.files[index])
                sidecar = self.propensity_root / source.parent.name / source.name
                if not sidecar.is_file():
                    raise FileNotFoundError(
                        f"missing propensity sidecar for {source}: {sidecar}"
                    )
                with np.load(sidecar) as propensity:
                    for key in ("splice_propensity", "start_stop_propensity"):
                        if key not in propensity:
                            raise KeyError(f"missing {key!r} in {sidecar}")
                        value = propensity[key]
                        if value.shape != sequence.shape:
                            raise ValueError(
                                f"{sidecar} {key} shape {value.shape} != "
                                f"sequence shape {sequence.shape}"
                            )
                        arrays.append(torch.from_numpy(
                            value.astype(np.int64, copy=False)
                        ))
            arrays[0] = pack_window(self.files[index], arrays[0])
            return tuple(arrays)


def batch_splice_weights(batch, args):
    if not args.use_splice_weights:
        return None
    trailing = int(args.use_start_stop_weights) + 2 * (args.candidate_propensity_root is not None)
    return batch[-1 - trailing]


def candidate_loss(
    logits, labels, sequence, task, ignore=None, negative_weight=1.0,
    propensity=None, propensity_negative_weight=1.0,
    candidate_weights=None,
):
    """Cross-entropy over canonical candidates and annotated positives.

    ``labels == 0`` is only an observed negative under incomplete EviAnn
    supervision: it can contain a real site that EviAnn missed.  A
    ``negative_weight`` below one downweights those unlabeled candidates while
    retaining unit weight for EviAnn positives.  The weighted mean is
    normalized by the sum of weights so the component's overall scale remains
    comparable across settings. ``candidate_weights`` optionally supplies a
    per-position training weight (for example 0.3 for medium-confidence
    positives); it is never used in validation. ``negative_weight=1`` with no
    candidate weights is exactly the legacy loss.
    """
    if task == "splice":
        first, second = splice_candidate_masks(sequence)
    else:
        first, second = start_stop_candidate_masks(sequence)
    positive = labels != 0
    mask = first | second | positive
    if ignore is not None:
        # Never suppress an EviAnn positive, even if annotations conflict.
        mask &= (~ignore.bool()) | positive
    if not mask.any():
        return logits.sum() * 0.0
    selected_logits = logits[mask]
    selected_labels = labels[mask]
    if candidate_weights is not None and candidate_weights.shape != labels.shape:
        raise ValueError(
            f"candidate_weights shape {candidate_weights.shape} != "
            f"labels shape {labels.shape}"
        )
    if candidate_weights is None and negative_weight == 1.0 and (
        propensity is None or propensity_negative_weight == 1.0
    ):
        return F.cross_entropy(selected_logits, selected_labels)
    per_candidate = F.cross_entropy(
        selected_logits, selected_labels, reduction="none"
    )
    weights = torch.where(
        selected_labels == 0,
        torch.as_tensor(
            negative_weight,
            dtype=per_candidate.dtype,
            device=per_candidate.device,
        ),
        torch.ones((), dtype=per_candidate.dtype, device=per_candidate.device),
    )
    if candidate_weights is not None:
        weights = weights * candidate_weights[mask].to(
            dtype=per_candidate.dtype, device=per_candidate.device
        )
    if propensity is not None and propensity_negative_weight != 1.0:
        selected_propensity = propensity.bool()[mask]
        selective = (selected_labels == 0) & selected_propensity
        weights = torch.where(
            selective,
            torch.as_tensor(
                propensity_negative_weight,
                dtype=per_candidate.dtype,
                device=per_candidate.device,
            ),
            weights,
        )
    return (per_candidate * weights).sum() / weights.sum().clamp_min(1.0)


def candidate_count(
    labels, sequence, task, ignore=None, negative_weight=1.0,
    propensity=None, propensity_negative_weight=1.0,
    candidate_weights=None,
):
    """Return the denominator that ``candidate_loss`` uses, without logits."""
    masks = (
        splice_candidate_masks if task == "splice"
        else start_stop_candidate_masks
    )
    first, second = masks(sequence)
    positive = labels != 0
    mask = first | second | positive
    if ignore is not None:
        mask &= (~ignore.bool()) | positive
    weights = torch.where(positive, 1.0, float(negative_weight))
    if candidate_weights is not None:
        weights = weights * candidate_weights
    if propensity is not None and propensity_negative_weight != 1.0:
        weights[~positive & propensity.bool()] = propensity_negative_weight
    return weights[mask].sum().item()


UNIT_SCALES = {"splice": 1.0, "start_stop": 1.0, "coding": 1.0, "noncoding": 1.0}

# New runs use BF16 autocast and one 8-window microbatch per update. On an A6000
# with the human 10 kb recipe this is about 1.5x faster than FP32 4 x 2.
RUNTIME_DEFAULTS = {"batch_size": 8, "grad_accum": 1, "amp": True, "amp_dtype": "bfloat16"}
# Settings of checkpoints written before these options were recorded.
LEGACY_RUNTIME = {"batch_size": 4, "grad_accum": 2, "amp": False, "amp_dtype": "float16"}


def resolve_runtime_defaults(args, saved_config=None):
    """Fill unset batch/precision options: new-run defaults, or the checkpoint's on resume."""
    for key, default in RUNTIME_DEFAULTS.items():
        if getattr(args, key) is None:
            value = default if saved_config is None else saved_config.get(key, LEGACY_RUNTIME[key])
            setattr(args, key, value)
    return args


def accumulation_groups(loader, grad_accum, count_fn):
    """Yield ``(batch, scales)`` so micro-batches accumulate like one batch.

    Each loss is a mean over its own positions, and their number differs
    between micro-batches. A scale is this micro-batch's count divided by the
    mean count of its accumulation group (exactly 1 when ``grad_accum == 1``).
    """
    iterator = iter(loader)
    while group := list(itertools.islice(iterator, grad_accum)):
        counts = [count_fn(batch) for batch in group]
        for batch, count in zip(group, counts):
            yield batch, {
                name: max(value, 1.0) * len(group)
                / max(sum(row[name] for row in counts), 1.0)
                for name, value in count.items()
            }


def masked_phase_loss(logits, labels, mask):
    mask = mask.bool()
    if not mask.any():
        return logits.sum() * 0.0
    return F.cross_entropy(logits[mask], labels[mask])


def group_balanced_joint_frame_loss(
    logits, phase_labels, phase_mask, cds_labels, noncoding_weight=0.1,
    valid_mask=None, coding_weight=1.0,
):
    """Four-state CE: non-CDS=0 and valid CDS phases=1/2/3.

    Coding and noncoding groups are averaged separately so their relative
    influence is controlled by ``noncoding_weight`` rather than genome-wide
    class prevalence. CDS bases with conflicting/unknown phase are excluded.
    """
    phase_mask = phase_mask.bool()
    cds_mask = cds_labels.bool()
    valid_mask = (
        torch.ones_like(cds_mask) if valid_mask is None
        else valid_mask.bool()
    )
    coding_mask = cds_mask & phase_mask & valid_mask
    noncoding_mask = (~cds_mask) & valid_mask
    loss = logits.sum() * 0.0
    if coding_mask.any():
        loss = loss + coding_weight * F.cross_entropy(
            logits[coding_mask], phase_labels[coding_mask] + 1
        )
    if noncoding_weight and noncoding_mask.any():
        targets = torch.zeros(
            int(noncoding_mask.sum().item()), dtype=torch.long,
            device=logits.device,
        )
        loss = loss + noncoding_weight * F.cross_entropy(
            logits[noncoding_mask], targets
        )
    return loss


def boundary_weighted_cds_loss(logits, labels, boundary_mask, far_weight=0.1):
    """Average CDS CE near transitions plus a downweighted far-region mean."""
    boundary_mask = boundary_mask.bool()
    far_mask = ~boundary_mask
    loss = logits.sum() * 0.0
    if boundary_mask.any():
        loss = loss + F.cross_entropy(
            logits[boundary_mask], labels[boundary_mask]
        )
    if far_weight and far_mask.any():
        loss = loss + far_weight * F.cross_entropy(
            logits[far_mask], labels[far_mask]
        )
    return loss


def shared_backbone_gradient_norm(loss, parameters, retain_graph=True):
    """Return the unscaled L2 gradient norm without modifying ``.grad`` fields."""
    gradients = torch.autograd.grad(
        loss, parameters, retain_graph=retain_graph, allow_unused=True
    )
    squared = torch.zeros((), device=loss.device, dtype=torch.float32)
    for gradient in gradients:
        if gradient is not None:
            squared += gradient.detach().float().square().sum()
    return float(squared.sqrt().item())


@torch.no_grad()
def evaluate(
    model, loader, device, use_amp, center_left=2500, center_right=7500,
    splice_loss_weight=0.25, phase_aux_weight=0.0, cds_aux_weight=0.0,
    cds_boundary_radius=0, cds_far_loss_weight=0.1,
    joint_frame_aux_weight=0.0, joint_noncoding_weight=0.1,
    *, amp_dtype=None, start_stop_loss_weight=1.0,
):
    model.eval()
    curves = {name: BinnedPR() for name in ("donor", "acceptor", "start", "stop")}
    cds_curve = BinnedPR() if cds_aux_weight > 0 else None
    joint_cds_curve = BinnedPR() if joint_frame_aux_weight > 0 else None
    totals = {
        "loss": 0.0, "splice": 0.0, "ss": 0.0,
        "phase": 0.0, "cds": 0.0, "joint_frame": 0.0,
    }
    batches = 0
    for batch in loader:
        sequence, evidence = unpack_evidence(batch[0].to(device, non_blocking=True))
        chess_splice = batch[5].to(device, non_blocking=True)
        chess_ss = batch[6].to(device, non_blocking=True)
        with autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            if (
                phase_aux_weight > 0 or cds_aux_weight > 0
                or joint_frame_aux_weight > 0
            ):
                outputs = model(
                    sequence, evidence=evidence, return_phase=phase_aux_weight > 0,
                    return_cds=cds_aux_weight > 0,
                    return_joint_frame=joint_frame_aux_weight > 0,
                )
                splice_logits, ss_logits = outputs[:2]
                output_index = 2
            else:
                splice_logits, ss_logits = model(sequence, evidence=evidence)
                outputs = None
                output_index = 2
            if phase_aux_weight > 0:
                phase_logits = outputs[output_index]
                output_index += 1
                reference_phase_labels = batch[9].to(device, non_blocking=True)
                reference_phase_mask = batch[10].to(device, non_blocking=True)
                phase_loss = masked_phase_loss(
                    phase_logits, reference_phase_labels, reference_phase_mask
                )
            else:
                phase_loss = splice_logits.sum() * 0.0
            if cds_aux_weight > 0:
                cds_logits = outputs[output_index]
                cds_index = 11 if phase_aux_weight > 0 else 7
                reference_cds = batch[cds_index + 1].to(
                    device, non_blocking=True
                )
                if cds_boundary_radius:
                    reference_cds_boundary = batch[cds_index + 3].to(
                        device, non_blocking=True
                    )
                    cds_loss = boundary_weighted_cds_loss(
                        cds_logits, reference_cds, reference_cds_boundary,
                        cds_far_loss_weight,
                    )
                else:
                    cds_loss = F.cross_entropy(
                        cds_logits.reshape(-1, 2), reference_cds.reshape(-1)
                    )
            else:
                cds_logits = None
                reference_cds = None
                cds_loss = splice_logits.sum() * 0.0
            if joint_frame_aux_weight > 0:
                joint_logits = outputs[output_index]
                reference_phase_labels = batch[9].to(
                    device, non_blocking=True
                )
                reference_phase_mask = batch[10].to(
                    device, non_blocking=True
                )
                reference_cds = batch[12].to(device, non_blocking=True)
                joint_frame_loss = group_balanced_joint_frame_loss(
                    joint_logits, reference_phase_labels,
                    reference_phase_mask, reference_cds,
                    joint_noncoding_weight,
                    batch[14].to(device, non_blocking=True),
                )
            else:
                joint_logits = None
                joint_frame_loss = splice_logits.sum() * 0.0
            splice_loss = candidate_loss(
                splice_logits, chess_splice, sequence, "splice"
            )
            ss_loss = candidate_loss(
                ss_logits, chess_ss, sequence, "start_stop"
            )
            loss = (
                splice_loss_weight * splice_loss + start_stop_loss_weight * ss_loss
                + phase_aux_weight * phase_loss
                + cds_aux_weight * cds_loss
                + joint_frame_aux_weight * joint_frame_loss
            )
        totals["loss"] += float(loss.item())
        totals["splice"] += float(splice_loss.item())
        totals["ss"] += float(ss_loss.item())
        totals["phase"] += float(phase_loss.item())
        totals["cds"] += float(cds_loss.item())
        totals["joint_frame"] += float(joint_frame_loss.item())
        batches += 1
        splice_probability = splice_logits.softmax(-1)
        ss_probability = ss_logits.softmax(-1)
        gt, ag = splice_candidate_masks(sequence)
        atg, stop = start_stop_candidate_masks(sequence)
        center = torch.zeros_like(sequence, dtype=torch.bool)
        center[..., center_left:center_right] = True
        for name, probability, labels, mask, cls in (
            ("donor", splice_probability, chess_splice, gt & center, 1),
            ("acceptor", splice_probability, chess_splice, ag & center, 2),
            ("start", ss_probability, chess_ss, atg & center, 1),
            ("stop", ss_probability, chess_ss, stop & center, 2),
        ):
            curves[name].add(probability[..., cls][mask].float(), labels[mask] == cls)
        if cds_curve is not None:
            cds_curve.add(
                cds_logits.softmax(-1)[..., 1][center].float(),
                reference_cds[center].bool(),
            )
        if joint_cds_curve is not None:
            joint_probability = joint_logits.softmax(-1)
            joint_cds_curve.add(
                (1.0 - joint_probability[..., 0])[center].float(),
                reference_cds[center].bool(),
            )
    metrics = {name: curve.metrics() for name, curve in curves.items()}
    if cds_curve is not None:
        metrics["cds"] = cds_curve.metrics()
    if joint_cds_curve is not None:
        metrics["joint_cds"] = joint_cds_curve.metrics()
    losses = {
        "loss": totals["loss"] / batches,
        "splice_loss": totals["splice"] / batches,
        "start_stop_loss": totals["ss"] / batches,
        "phase_loss": totals["phase"] / batches,
        "cds_loss": totals["cds"] / batches,
        "joint_frame_loss": totals["joint_frame"] / batches,
    }
    return metrics, losses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--mode", choices=("baseline", "ignore"), required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument(
        "--lr-scheduler", choices=("cosine", "plateau"), default="cosine",
        help=(
            "cosine: warm up, then decay over --scheduler-epochs. plateau: warm "
            "up for --plateau-warmup-steps, then multiply the LR by "
            "--plateau-factor after --plateau-patience epochs without a "
            "validation mean-AP gain above 1e-4."
        ),
    )
    parser.add_argument("--plateau-warmup-steps", type=int, default=200)
    parser.add_argument("--plateau-patience", type=int, default=2)
    parser.add_argument("--plateau-factor", type=float, default=0.5)
    parser.add_argument("--plateau-min-lr", type=float, default=3e-6)
    parser.add_argument(
        "--stop-patience", type=int, default=0,
        help=(
            "Stop after this many epochs in which neither validation mean AP "
            "rose by more than --stop-ap-delta nor validation loss fell by more "
            "than --stop-loss-delta; LR reductions do not reset the count. 0 "
            "disables it. With the plateau scheduler use --plateau-patience + 2 "
            "(4 by default) so a stalled run trains at least one epoch after the "
            "LR cut. Independent of --early-stopping-patience (AP only)."
        ),
    )
    parser.add_argument(
        "--stop-min-epochs", type=int, default=0,
        help="Never stop by --stop-patience before this many epochs.",
    )
    parser.add_argument("--stop-ap-delta", type=float, default=0.001)
    parser.add_argument("--stop-loss-delta", type=float, default=1e-5)
    parser.add_argument(
        "--scheduler-epochs", type=int,
        help=(
            "Epoch horizon for cosine LR decay. Defaults to --epochs. If the "
            "training maximum is longer, LR remains at 0.1x after this horizon."
        ),
    )
    parser.add_argument(
        "--batch-size", type=int,
        help="Windows per microbatch. Defaults to 8 for new runs or the checkpoint setting on resume.",
    )
    parser.add_argument(
        "--grad-accum", type=int,
        help="Microbatches per update. Defaults to 1 for new runs or the checkpoint setting on resume.",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument(
        "--backbone-lr-multiplier", type=float, default=1.0,
        help=(
            "Learning-rate multiplier for the transferred embedding, input "
            "projection, CNN-Mamba layers, and final norm. Newly initialized "
            "task branches and heads retain --lr."
        ),
    )
    parser.add_argument(
        "--freeze-pretrained-layers", type=int, default=0,
        help=(
            "Freeze the transferred embedding/input projection and this many "
            "lowest CNN-Mamba layers during the initial freeze epochs."
        ),
    )
    parser.add_argument(
        "--freeze-pretrained-epochs", type=int, default=0,
        help="Number of initial epochs before staged unfreezing.",
    )
    parser.add_argument(
        "--splice-loss-weight", type=float, default=0.25,
        help="Weight applied to splice loss; start/stop loss has weight 1.0.",
    )
    parser.add_argument(
        "--candidate-negative-weight", type=float, default=1.0,
        help=(
            "Training-only weight for canonical candidates not labeled by "
            "EviAnn. Positives retain weight 1.0; validation/test reference "
            "losses remain unweighted."
        ),
    )
    parser.add_argument(
        "--candidate-propensity-root", type=Path,
        help=(
            "Optional sidecar root containing train/test NPZ files with "
            "splice_propensity and start_stop_propensity masks."
        ),
    )
    parser.add_argument(
        "--candidate-propensity-negative-weight", type=float, default=1.0,
        help=(
            "Training weight applied only to EviAnn-unlabeled canonical "
            "candidates selected by propensity masks."
        ),
    )
    parser.add_argument(
        "--use-start-stop-weights", action="store_true",
        help=(
            "Read start_stop_weights from training NPZ files and apply them "
            "only to the start/stop candidate loss."
        ),
    )
    parser.add_argument(
        "--start-stop-weight-root", type=Path,
        help=(
            "Optional sidecar root containing split/name.npz files with a "
            "start_stop_weights array. Implies --use-start-stop-weights."
        ),
    )
    parser.add_argument(
        "--early-stopping-patience", type=int, default=0,
        help=(
            "Stop after this many consecutive epochs without sufficient "
            "validation mean-AP improvement; 0 disables early stopping."
        ),
    )
    parser.add_argument(
        "--early-stopping-min-delta", type=float, default=0.0,
        help="Minimum validation mean-AP increase that resets early stopping.",
    )
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED,
        help="Random seed used for initialization, shuffling, and epoch RNG.",
    )
    parser.add_argument(
        "--architecture", choices=("cnn_mamba", "mamba"), default="cnn_mamba"
    )
    parser.add_argument(
        "--d-model", type=int, default=192,
        help="Model width; checkpoints record it, so scorers rebuild the same width.",
    )
    parser.add_argument(
        "--use-splice-weights", action="store_true",
        help=(
            "Read a per-base splice_weights array (same shape as the sequence) "
            "from each training window and use it as the splice candidate weight, "
            "e.g. lower weights for evidence-only positives. Training only."
        ),
    )
    parser.add_argument(
        "--evidence-root", type=Path,
        help=(
            "Directory of per-base RNA/protein evidence tracks "
            "(see cnn_mamba.evidence_tracks); adds them as input channels."
        ),
    )
    parser.add_argument(
        "--evidence-mode", choices=tuple(EVIDENCE_MODES), default="full",
        help="Evidence groups kept at load time (off keeps the channels, all zero).",
    )
    parser.add_argument(
        "--evidence-chromosomes", type=Path,
        help=(
            "prepare_droso --chromosomes JSON mapping window-name chromosomes to "
            "track accessions (default: Drosophila names)."
        ),
    )
    parser.add_argument(
        "--evidence-channels", type=int, default=0,
        help="Evidence input width; set automatically with --evidence-root.",
    )
    parser.add_argument(
        "--evidence-dropout", type=float, default=0.0,
        help="Per-window probability of zeroing each evidence group (RNA, protein) in training.",
    )
    parser.add_argument(
        "--start-stop-loss-weight", type=float, default=1.0,
        help="Weight of the start/stop candidate loss (the splice weight is --splice-loss-weight).",
    )
    parser.add_argument("--cnn-kernel-size", type=int, default=7)
    parser.add_argument(
        "--frame-dilation", type=int, default=0,
        help="Optional codon-scale residual CNN dilation; 0 disables the branch.",
    )
    parser.add_argument(
        "--phase-aux-weight", type=float, default=0.0,
        help="Weight for masked three-class CDS reading-phase auxiliary loss.",
    )
    parser.add_argument(
        "--cds-aux-weight", type=float, default=0.0,
        help="Weight for dense CDS/non-CDS auxiliary cross-entropy loss.",
    )
    parser.add_argument(
        "--cds-boundary-radius", type=int, default=0,
        help=(
            "Use precomputed chromosome-aware CDS boundary masks with this "
            "radius; 0 retains the original dense CDS loss."
        ),
    )
    parser.add_argument(
        "--cds-far-loss-weight", type=float, default=0.1,
        help=(
            "Multiplier on the separately averaged CDS loss outside the "
            "boundary mask."
        ),
    )
    parser.add_argument(
        "--joint-frame-aux-weight", type=float, default=0.0,
        help=(
            "Weight for a four-state non-CDS/frame-0/frame-1/frame-2 "
            "auxiliary loss. This replaces the separate phase and CDS heads."
        ),
    )
    parser.add_argument(
        "--joint-noncoding-weight", type=float, default=0.1,
        help=(
            "Weight on the separately averaged non-CDS component within "
            "the four-state joint-frame loss."
        ),
    )
    parser.add_argument("--window-size", type=int, default=10000)
    parser.add_argument("--stride", type=int, default=5000)
    parser.add_argument(
        "--amp", action=argparse.BooleanOptionalAction,
        help="Autocast mixed precision. On by default for new runs; resume keeps the checkpoint setting.",
    )
    parser.add_argument(
        "--amp-dtype", choices=("float16", "bfloat16"),
        help="Autocast dtype. bfloat16 by default for new runs; resume keeps the checkpoint setting.",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Recompute CNN-Mamba blocks during backward to reduce activation memory.",
    )
    parser.add_argument(
        "--concurrent-directions", action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Run the forward and reverse Mamba scans of each block on separate "
            "CUDA streams (same results, faster on GPU)."
        ),
    )
    parser.add_argument(
        "--record-gradient-norms", action="store_true",
        help=(
            "On the first training batch of every epoch, record each loss "
            "component's L2 gradient norm over the shared core backbone."
        ),
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--init-checkpoint", type=Path,
        help=(
            "Initialize model weights from a compatible checkpoint while "
            "starting a fresh optimizer, scheduler, history, and epoch count."
        ),
    )
    parser.add_argument(
        "--init-backbone-checkpoint", type=Path,
        help=(
            "Initialize only embedding/input projection/CNN-Mamba/final norm "
            "from a pretraining checkpoint containing backbone_state_dict. "
            "All task-specific branches and heads remain freshly initialized."
        ),
    )
    parser.add_argument("--reference-name", default="RefSeq")
    parser.add_argument("--test-name", default="chr1")
    parser.add_argument(
        "--all-splits-as-train", action="store_true",
        help=(
            "Train a final model on train/val/test together. The epoch count must "
            "already have been selected by an earlier held-out experiment."
        ),
    )
    parser.add_argument(
        "--include-test-in-train",
        action="store_true",
        help=(
            "Merge the test folder into train while retaining the original "
            "validation folder for model selection. No test evaluation is run."
        ),
    )
    args = parser.parse_args()
    if args.all_splits_as_train and args.include_test_in_train:
        parser.error(
            "--all-splits-as-train and --include-test-in-train are mutually exclusive"
        )
    initialization_options = [
        args.resume,
        args.init_checkpoint is not None,
        args.init_backbone_checkpoint is not None,
    ]
    if sum(bool(value) for value in initialization_options) > 1:
        parser.error(
            "--resume, --init-checkpoint, and --init-backbone-checkpoint "
            "are mutually exclusive"
        )
    if args.init_checkpoint is not None and not args.init_checkpoint.is_file():
        parser.error(f"initialization checkpoint not found: {args.init_checkpoint}")
    if (
        args.init_backbone_checkpoint is not None
        and not args.init_backbone_checkpoint.is_file()
    ):
        parser.error(
            "backbone initialization checkpoint not found: "
            f"{args.init_backbone_checkpoint}"
        )
    for name in ("plateau_warmup_steps", "plateau_patience", "stop_patience", "stop_min_epochs"):
        if getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be non-negative")
    if not 0 < args.plateau_factor < 1:
        parser.error("--plateau-factor must be between 0 and 1")
    if args.plateau_min_lr < 0 or args.stop_ap_delta < 0 or args.stop_loss_delta < 0:
        parser.error("--plateau-min-lr and the stop deltas must be non-negative")
    if args.lr_scheduler == "plateau" and args.all_splits_as_train:
        parser.error("the plateau scheduler needs a held-out validation split")
    if args.stop_patience and args.all_splits_as_train:
        parser.error("--stop-patience needs a held-out validation split")
    if args.evidence_root is not None:
        if args.evidence_channels not in (0, EVIDENCE_CHANNELS):
            parser.error(f"--evidence-root tracks have {EVIDENCE_CHANNELS} channels")
        args.evidence_channels = EVIDENCE_CHANNELS
        configure_evidence(args.evidence_root, args.evidence_mode, args.evidence_chromosomes)
    elif args.evidence_channels and not os.environ.get("CNN_MAMBA_EVIDENCE_ROOT"):
        parser.error("--evidence-channels needs --evidence-root")
    if not 0 <= args.evidence_dropout < 1:
        parser.error("--evidence-dropout must be in [0, 1)")
    if args.d_model <= 0:
        parser.error("--d-model must be positive")
    if args.start_stop_loss_weight < 0:
        parser.error("--start-stop-loss-weight must be non-negative")
    if args.early_stopping_patience < 0:
        parser.error("--early-stopping-patience must be non-negative")
    if args.scheduler_epochs is not None and args.scheduler_epochs <= 0:
        parser.error("--scheduler-epochs must be positive")
    if args.early_stopping_min_delta < 0:
        parser.error("--early-stopping-min-delta must be non-negative")
    if args.backbone_lr_multiplier <= 0:
        parser.error("--backbone-lr-multiplier must be positive")
    if not 0 <= args.freeze_pretrained_layers <= 8:
        parser.error("--freeze-pretrained-layers must be between 0 and 8")
    if args.freeze_pretrained_epochs < 0:
        parser.error("--freeze-pretrained-epochs must be non-negative")
    if bool(args.freeze_pretrained_layers) != bool(args.freeze_pretrained_epochs):
        parser.error(
            "--freeze-pretrained-layers and --freeze-pretrained-epochs must "
            "both be zero or both be positive"
        )
    if args.freeze_pretrained_layers and args.init_backbone_checkpoint is None:
        parser.error("staged freezing requires --init-backbone-checkpoint")
    if not 0 < args.candidate_negative_weight <= 1:
        parser.error("--candidate-negative-weight must be in (0, 1]")
    if not 0 < args.candidate_propensity_negative_weight <= 1:
        parser.error(
            "--candidate-propensity-negative-weight must be in (0, 1]"
        )
    if (
        args.candidate_propensity_negative_weight < 1
        and args.candidate_propensity_root is None
    ):
        parser.error(
            "--candidate-propensity-negative-weight < 1 requires "
            "--candidate-propensity-root"
        )
    if args.frame_dilation < 0:
        parser.error("--frame-dilation must be non-negative")
    if args.phase_aux_weight < 0:
        parser.error("--phase-aux-weight must be non-negative")
    if args.cds_aux_weight < 0:
        parser.error("--cds-aux-weight must be non-negative")
    if args.cds_boundary_radius < 0:
        parser.error("--cds-boundary-radius must be non-negative")
    if args.cds_far_loss_weight < 0:
        parser.error("--cds-far-loss-weight must be non-negative")
    if args.joint_frame_aux_weight < 0:
        parser.error("--joint-frame-aux-weight must be non-negative")
    if args.joint_noncoding_weight < 0:
        parser.error("--joint-noncoding-weight must be non-negative")
    if args.cds_boundary_radius and args.cds_aux_weight <= 0:
        parser.error("--cds-boundary-radius requires --cds-aux-weight > 0")
    if args.joint_frame_aux_weight > 0 and (
        args.phase_aux_weight > 0 or args.cds_aux_weight > 0
    ):
        parser.error(
            "--joint-frame-aux-weight replaces --phase-aux-weight and "
            "--cds-aux-weight; do not enable them together"
        )
    if args.all_splits_as_train and args.early_stopping_patience:
        parser.error("early stopping requires a held-out validation split")
    if args.stride != args.window_size // 2:
        parser.error("this experiment requires stride = window_size / 2")
    center_left = (args.window_size - args.stride) // 2
    center_right = center_left + args.stride
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")
    output_dir = (args.output_dir or (
        ROOT / f"checkpoints_hsap_eviann_pu_pilot_{args.mode}"
    )).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    last_checkpoint = output_dir / "last_model.pt"
    saved = (
        load_weights_checkpoint(last_checkpoint)
        if args.resume and last_checkpoint.exists() else None
    )
    resolve_runtime_defaults(args, None if saved is None else saved.get("config", {}))
    amp_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}[args.amp_dtype]
    if args.amp and amp_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        parser.error("BF16 autocast requires a CUDA device with BF16 support")

    logger = logging.getLogger("eviann_pu_pilot")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    file_handler = logging.FileHandler(output_dir / "training_log.txt")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(logging.StreamHandler(sys.stdout))

    require_phase = (
        args.phase_aux_weight > 0 or args.joint_frame_aux_weight > 0
    )
    require_cds = (
        args.cds_aux_weight > 0 or args.joint_frame_aux_weight > 0
    )
    if args.start_stop_weight_root is not None:
        args.use_start_stop_weights = True
    if args.all_splits_as_train:
        train_data = PUDataset(
            [args.data_root / name for name in ("train", "val", "test")],
            require_phase=require_phase,
            require_cds=require_cds,
            require_cds_boundary=args.cds_boundary_radius > 0,
            require_splice_weights=args.use_splice_weights,
            require_start_stop_weights=args.use_start_stop_weights,
            start_stop_weight_root=args.start_stop_weight_root,
            propensity_root=args.candidate_propensity_root,
        )
        val_data = test_data = None
    elif args.include_test_in_train:
        train_data = PUDataset(
            [args.data_root / name for name in ("train", "test")],
            require_phase=require_phase,
            require_cds=require_cds,
            require_cds_boundary=args.cds_boundary_radius > 0,
            require_splice_weights=args.use_splice_weights,
            require_start_stop_weights=args.use_start_stop_weights,
            start_stop_weight_root=args.start_stop_weight_root,
            propensity_root=args.candidate_propensity_root,
        )
        val_data = PUDataset(
            args.data_root / "val", require_phase=require_phase,
            require_cds=require_cds,
            require_cds_boundary=args.cds_boundary_radius > 0,
        )
        test_data = None
    else:
        train_data = PUDataset(
            args.data_root / "train", require_phase=require_phase,
            require_cds=require_cds,
            require_cds_boundary=args.cds_boundary_radius > 0,
            require_splice_weights=args.use_splice_weights,
            require_start_stop_weights=args.use_start_stop_weights,
            start_stop_weight_root=args.start_stop_weight_root,
            propensity_root=args.candidate_propensity_root,
        )
        val_data = PUDataset(
            args.data_root / "val", require_phase=require_phase,
            require_cds=require_cds,
            require_cds_boundary=args.cds_boundary_radius > 0,
        )
        test_data = PUDataset(
            args.data_root / "test", require_phase=require_phase,
            require_cds=require_cds,
            require_cds_boundary=args.cds_boundary_radius > 0,
        )
    generator = torch.Generator().manual_seed(args.seed)
    loader_kwargs = dict(
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        prefetch_factor=2 if args.workers > 0 else None,
    )
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True, generator=generator,
        drop_last=True, **loader_kwargs
    )
    val_loader = None if val_data is None else DataLoader(
        val_data, batch_size=args.batch_size * 2, shuffle=False, **loader_kwargs
    )
    test_loader = None if test_data is None else DataLoader(
        test_data, batch_size=args.batch_size * 2, shuffle=False, **loader_kwargs
    )
    gradient_probe = None
    gradient_probe_file = None
    if args.record_gradient_norms:
        probe_data = PUDataset(
            args.data_root / "train",
            require_phase=require_phase,
            require_cds=require_cds,
            require_cds_boundary=args.cds_boundary_radius > 0,
            require_splice_weights=args.use_splice_weights,
            require_start_stop_weights=args.use_start_stop_weights,
            start_stop_weight_root=args.start_stop_weight_root,
            propensity_root=args.candidate_propensity_root,
        )
        for probe_index in range(len(probe_data)):
            candidate = probe_data[probe_index]
            phase_bases = int(candidate[8].sum()) if require_phase else 1
            cds_index = 11 if require_phase else 7
            cds_classes = (
                int(torch.unique(candidate[cds_index]).numel())
                if args.cds_aux_weight > 0 else 2
            )
            boundary_bases = (
                int(candidate[cds_index + 2].sum())
                if args.cds_boundary_radius else 1
            )
            if phase_bases > 100 and cds_classes == 2 and boundary_bases > 0:
                gradient_probe = candidate
                gradient_probe_file = probe_data.files[probe_index]
                break
        if gradient_probe is None:
            raise RuntimeError(
                "could not find a fixed gradient probe with phase labels and "
                "both CDS classes"
            )

    model = SpliceMamba(
        d_model=args.d_model,
        d_state=64,
        n_layers=8,
        dropout=0.1,
        architecture=args.architecture,
        cnn_kernel_size=args.cnn_kernel_size,
        frame_dilation=args.frame_dilation,
        phase_auxiliary=args.phase_aux_weight > 0,
        cds_auxiliary=args.cds_aux_weight > 0,
        joint_frame_auxiliary=args.joint_frame_aux_weight > 0,
        evidence_channels=args.evidence_channels,
        evidence_dropout=args.evidence_dropout,
    ).to(device)
    model.gradient_checkpointing = args.gradient_checkpointing
    model.set_concurrent_directions(args.concurrent_directions)
    initialize_like_original(model)
    backbone_prefixes = (
        "embedding.", "input_proj.", "layers.", "norms.", "final_norm.",
    )
    initialization = None
    if args.init_checkpoint is not None:
        initialized_from = load_weights_checkpoint(args.init_checkpoint)
        model.load_state_dict(initialized_from["model_state_dict"], strict=True)
        initialization = {
            "checkpoint": str(args.init_checkpoint.resolve()),
            "source_epoch": int(initialized_from["epoch"]),
            "source_best_validation_mean_AP": initialized_from.get(
                "best_validation_mean_AP"
            ),
            "loaded": "model_state_dict_only",
            "optimizer": "fresh",
            "scheduler": "fresh",
            "history": "fresh",
        }
    elif args.init_backbone_checkpoint is not None:
        initialized_from = torch.load(
            args.init_backbone_checkpoint, map_location="cpu", weights_only=False
        )
        if "backbone_state_dict" not in initialized_from:
            raise KeyError(
                f"{args.init_backbone_checkpoint} has no backbone_state_dict"
            )
        backbone_state = initialized_from["backbone_state_dict"]
        current_state = model.state_dict()
        expected = {
            name for name in current_state if name.startswith(backbone_prefixes)
        }
        supplied = set(backbone_state)
        if supplied != expected:
            raise RuntimeError(
                "pretrained backbone key mismatch: "
                f"missing={sorted(expected - supplied)} "
                f"unexpected={sorted(supplied - expected)}"
            )
        shape_mismatch = {
            name: (tuple(backbone_state[name].shape), tuple(current_state[name].shape))
            for name in expected
            if backbone_state[name].shape != current_state[name].shape
        }
        if shape_mismatch:
            raise RuntimeError(
                f"pretrained backbone shape mismatch: {shape_mismatch}"
            )
        incompatible = model.load_state_dict(backbone_state, strict=False)
        if incompatible.unexpected_keys:
            raise RuntimeError(
                f"unexpected backbone keys: {incompatible.unexpected_keys}"
            )
        initialization = {
            "checkpoint": str(args.init_backbone_checkpoint.resolve()),
            "source_schema": initialized_from.get("schema"),
            "source_epoch": int(initialized_from["epoch"]),
            "source_best_validation_loss": initialized_from.get(
                "best_validation_loss"
            ),
            "loaded": "shared_backbone_state_dict_only",
            "loaded_parameter_keys": len(backbone_state),
            "task_heads": "fresh",
            "optimizer": "fresh",
            "scheduler": "fresh",
            "history": "fresh",
        }
    excluded_from_shared = (
        "splice_head.", "start_stop_head.", "phase_head.", "cds_head.",
        "joint_frame_head.", "frame_branch.",
    )
    shared_backbone_parameters = tuple(
        parameter for name, parameter in model.named_parameters()
        if not name.startswith(excluded_from_shared)
    )
    shared_backbone_parameter_count = sum(
        parameter.numel() for parameter in shared_backbone_parameters
    )
    parameter_groups = {
        (False, True): [],
        (False, False): [],
        (True, True): [],
        (True, False): [],
    }
    for name, parameter in model.named_parameters():
        is_backbone = name.startswith(backbone_prefixes)
        use_decay = not (
            name.endswith(".bias") or "norm" in name.lower()
            or "embedding" in name.lower()
        )
        parameter_groups[(is_backbone, use_decay)].append(parameter)
    optimizer_groups = []
    for (is_backbone, use_decay), parameters in parameter_groups.items():
        if not parameters:
            continue
        multiplier = args.backbone_lr_multiplier if is_backbone else 1.0
        optimizer_groups.append({
            "params": parameters,
            "weight_decay": 1e-4 if use_decay else 0.0,
            "lr": args.lr * multiplier,
            "lr_multiplier": multiplier,
            "group_name": (
                ("backbone" if is_backbone else "head")
                + ("_decay" if use_decay else "_no_decay")
            ),
        })
    optimizer = torch.optim.AdamW(
        optimizer_groups, lr=args.lr, betas=(0.9, 0.95),
    )
    frozen_prefixes = (
        ("embedding.", "input_proj.") + tuple(
            prefix
            for layer_index in range(args.freeze_pretrained_layers)
            for prefix in (f"layers.{layer_index}.", f"norms.{layer_index}.")
        )
        if args.freeze_pretrained_layers else ()
    )
    frozen_parameters = tuple(
        (name, parameter) for name, parameter in model.named_parameters()
        if frozen_prefixes and name.startswith(frozen_prefixes)
    )
    frozen_parameter_count = sum(
        parameter.numel() for _, parameter in frozen_parameters
    )
    use_scaler = args.amp and amp_dtype == torch.float16
    scaler = GradScaler(enabled=use_scaler)
    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    scheduler_epochs = args.scheduler_epochs or args.epochs
    scheduler_steps = scheduler_epochs * steps_per_epoch
    warmup = max(20, min(200, scheduler_steps // 10))
    if args.lr_scheduler == 'plateau':
        warmup = args.plateau_warmup_steps
    plateau = (torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=args.plateau_factor,
        patience=args.plateau_patience, threshold=1e-4, threshold_mode='abs',
        min_lr=[
            args.plateau_min_lr * g.get('lr_multiplier', 1.0)
            for g in optimizer.param_groups
        ],
    ) if args.lr_scheduler == 'plateau' else None)
    plateau_base_lr = args.lr

    def scheduled_lr(step):
        if plateau is not None:
            return plateau_base_lr * min((step + 1) / max(warmup, 1), 1.0)
        return cosine_learning_rate(step, args.lr, scheduler_steps, warmup)

    history, best_score, optimizer_step, start_epoch = [], -1.0, 0, 1
    epochs_without_improvement = 0
    if saved is not None:
        model.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        if saved.get('config', {}).get('lr_scheduler', 'cosine') != args.lr_scheduler:
            raise ValueError('cannot resume with a different LR scheduler')
        if plateau is not None:
            plateau.load_state_dict(saved['plateau_scheduler_state_dict'])
            plateau_base_lr = saved['plateau_base_lr']
        if use_scaler and saved.get("scaler_state_dict"):
            scaler.load_state_dict(saved["scaler_state_dict"])
        if "data_generator_state" in saved:
            generator.set_state(saved["data_generator_state"])
        history = saved.get("history", [])
        saved_best = saved.get("best_validation_mean_AP")
        best_score = float(
            saved_best if saved_best is not None else max(
                (row.get("mean_AP", -1.0) for row in history if row.get("mean_AP") is not None),
                default=-1.0,
            )
        )
        epochs_without_improvement = int(saved.get("epochs_without_improvement", 0))
        optimizer_step = int(saved.get("optimizer_step", saved["epoch"] * steps_per_epoch))
        start_epoch = int(saved["epoch"]) + 1

    logger.info(
        f"mode={args.mode} device={torch.cuda.get_device_name(0)} train={len(train_data):,} "
        f"val={len(val_data) if val_data is not None else 0:,} "
        f"test={len(test_data) if test_data is not None else 0:,} epochs={args.epochs} "
        f"scheduler_epochs={scheduler_epochs} scheduler_steps={scheduler_steps} "
        f"start_epoch={start_epoch} early_stopping_patience={args.early_stopping_patience} "
        f"early_stopping_min_delta={args.early_stopping_min_delta:g} "
        f"candidate_negative_weight={args.candidate_negative_weight:g} "
        f"candidate_propensity_root={args.candidate_propensity_root} "
        f"candidate_propensity_negative_weight="
        f"{args.candidate_propensity_negative_weight:g} "
        f"use_start_stop_weights={args.use_start_stop_weights} "
        f"frame_dilation={args.frame_dilation} phase_aux_weight={args.phase_aux_weight:g} "
        f"cds_aux_weight={args.cds_aux_weight:g} "
        f"cds_boundary_radius={args.cds_boundary_radius} "
        f"cds_far_loss_weight={args.cds_far_loss_weight:g} "
        f"joint_frame_aux_weight={args.joint_frame_aux_weight:g} "
        f"joint_noncoding_weight={args.joint_noncoding_weight:g} "
        f"backbone_lr_multiplier={args.backbone_lr_multiplier:g} "
        f"freeze_pretrained_layers={args.freeze_pretrained_layers} "
        f"freeze_pretrained_epochs={args.freeze_pretrained_epochs} "
        f"frozen_parameter_count={frozen_parameter_count:,} "
        f"record_gradient_norms={args.record_gradient_norms} "
        f"shared_backbone_parameters={shared_backbone_parameter_count:,} "
        f"gradient_probe={gradient_probe_file}"
    )
    if initialization is not None:
        logger.info(
            f"initialized {initialization['loaded']} from "
            f"{initialization['checkpoint']} epoch={initialization['source_epoch']}; "
            "optimizer/scheduler/history start fresh"
        )

    def measure_gradient_probe(epoch, use_ignore):
        cuda_device_index = (
            device.index if device.index is not None
            else torch.cuda.current_device()
        )
        with torch.random.fork_rng(devices=[cuda_device_index]):
            torch.manual_seed(args.seed + epoch)
            torch.cuda.manual_seed_all(args.seed + epoch)
            probe_batch = tuple(
                tensor.unsqueeze(0).to(device, non_blocking=True)
                for tensor in gradient_probe
            )
            probe_sequence, probe_evidence = unpack_evidence(probe_batch[0])
            with autocast("cuda", dtype=amp_dtype, enabled=args.amp):
                probe_outputs = model(
                    probe_sequence, evidence=probe_evidence,
                    return_phase=args.phase_aux_weight > 0,
                    return_cds=args.cds_aux_weight > 0,
                    return_joint_frame=args.joint_frame_aux_weight > 0,
                )
                probe_splice, probe_ss = probe_outputs[:2]
                probe_output_index = 2
                if args.phase_aux_weight > 0:
                    probe_phase = probe_outputs[probe_output_index]
                    probe_output_index += 1
                    probe_phase_loss = masked_phase_loss(
                        probe_phase, probe_batch[7], probe_batch[8]
                    )
                else:
                    probe_phase_loss = probe_splice.sum() * 0.0
                cds_index = 11 if args.phase_aux_weight > 0 else 7
                if args.cds_aux_weight > 0:
                    probe_cds = probe_outputs[probe_output_index]
                    probe_output_index += 1
                    if args.cds_boundary_radius:
                        probe_cds_loss = boundary_weighted_cds_loss(
                            probe_cds, probe_batch[cds_index],
                            probe_batch[cds_index + 2],
                            args.cds_far_loss_weight,
                        )
                    else:
                        probe_cds_loss = F.cross_entropy(
                            probe_cds.reshape(-1, 2),
                            probe_batch[cds_index].reshape(-1),
                        )
                else:
                    probe_cds_loss = probe_splice.sum() * 0.0
                if args.joint_frame_aux_weight > 0:
                    probe_joint = probe_outputs[probe_output_index]
                    probe_joint_loss = group_balanced_joint_frame_loss(
                        probe_joint, probe_batch[7], probe_batch[8],
                        probe_batch[11], args.joint_noncoding_weight,
                        probe_batch[13],
                    )
                else:
                    probe_joint_loss = probe_splice.sum() * 0.0
                probe_splice_loss = candidate_loss(
                    probe_splice, probe_batch[1], probe_sequence, "splice",
                    probe_batch[3] if use_ignore else None,
                    args.candidate_negative_weight,
                    probe_batch[-2] if args.candidate_propensity_root else None,
                    args.candidate_propensity_negative_weight,
                    batch_splice_weights(probe_batch, args),
                )
                probe_ss_loss = candidate_loss(
                    probe_ss, probe_batch[2], probe_sequence, "start_stop",
                    probe_batch[4] if use_ignore else None,
                    args.candidate_negative_weight,
                    probe_batch[-1] if args.candidate_propensity_root else None,
                    args.candidate_propensity_negative_weight,
                    probe_batch[-3 if args.candidate_propensity_root else -1]
                    if args.use_start_stop_weights else None,
                )
            component_losses = (
                ("splice", probe_splice_loss, args.splice_loss_weight),
                ("start_stop", probe_ss_loss, args.start_stop_loss_weight),
                ("phase", probe_phase_loss, args.phase_aux_weight),
                ("cds", probe_cds_loss, args.cds_aux_weight),
                (
                    "joint_frame", probe_joint_loss,
                    args.joint_frame_aux_weight,
                ),
            )
            norms = {}
            for index, (name, component_loss, weight) in enumerate(
                component_losses
            ):
                raw_norm = shared_backbone_gradient_norm(
                    component_loss, shared_backbone_parameters,
                    retain_graph=index < len(component_losses) - 1,
                )
                norms[name] = {
                    "raw": raw_norm,
                    "weight": float(weight),
                    "weighted": abs(float(weight)) * raw_norm,
                    "backward_scaled": (
                        abs(float(weight)) * raw_norm / args.grad_accum
                    ),
                }
        return norms

    def batch_counts(batch):
        use_ignore = args.mode == "ignore"
        use_propensity = args.candidate_propensity_root is not None
        counts = {
            "splice": candidate_count(
                batch[1], batch[0], "splice",
                batch[3] if use_ignore else None,
                args.candidate_negative_weight,
                batch[-2] if use_propensity else None,
                args.candidate_propensity_negative_weight,
            ),
            "start_stop": candidate_count(
                batch[2], batch[0], "start_stop",
                batch[4] if use_ignore else None,
                args.candidate_negative_weight,
                batch[-1] if use_propensity else None,
                args.candidate_propensity_negative_weight,
                batch[-3 if use_propensity else -1]
                if args.use_start_stop_weights else None,
            ),
        }
        if args.joint_frame_aux_weight > 0:
            cds, valid = batch[11].bool(), batch[13].bool()
            counts["coding"] = (cds & batch[8].bool() & valid).sum().item()
            counts["noncoding"] = (~cds & valid).sum().item()
        return counts

    run_start = time.time()
    early_stopped = (
        args.early_stopping_patience > 0
        and epochs_without_improvement >= args.early_stopping_patience
    )
    stopped_epoch = int(history[-1]["epoch"]) if early_stopped else None
    if early_stopped:
        logger.info(
            f"Run already early-stopped at epoch {stopped_epoch}; "
            "skipping additional training"
        )
    epoch_iterator = () if early_stopped else range(start_epoch, args.epochs + 1)
    for epoch in epoch_iterator:
        freeze_active = epoch <= args.freeze_pretrained_epochs
        for _, parameter in frozen_parameters:
            parameter.requires_grad_(not freeze_active)
        if frozen_parameters:
            logger.info(
                f"epoch={epoch} staged_freeze_active={freeze_active} "
                f"frozen_parameters={frozen_parameter_count:,}"
            )
        model.train()
        optimizer.zero_grad(set_to_none=True)
        totals = {
            "loss": 0.0, "splice": 0.0, "ss": 0.0,
            "phase": 0.0, "cds": 0.0, "joint_frame": 0.0,
        }
        accumulated = 0
        epoch_gradient_norms = None
        epoch_start = time.time()
        groups = (
            ((batch, UNIT_SCALES) for batch in train_loader)
            if args.grad_accum == 1
            # Counting runs on the CPU every batch; with one microbatch each
            # scale is exactly 1, so skip it.
            else accumulation_groups(train_loader, args.grad_accum, batch_counts)
        )
        for batch_index, (batch, scales) in enumerate(groups, 1):
            sequence, splice_labels, ss_labels, splice_ignore, ss_ignore = (
                tensor.to(device, non_blocking=True) for tensor in batch[:5]
            )
            sequence, evidence = unpack_evidence(sequence)
            if args.candidate_propensity_root is not None:
                splice_propensity = batch[-2].to(device, non_blocking=True)
                ss_propensity = batch[-1].to(device, non_blocking=True)
            else:
                splice_propensity = ss_propensity = None
            splice_candidate_weights = batch_splice_weights(batch, args)
            if splice_candidate_weights is not None:
                splice_candidate_weights = splice_candidate_weights.to(device, non_blocking=True)
            ss_candidate_weights = (
                batch[-3 if args.candidate_propensity_root is not None else -1].to(
                    device, non_blocking=True
                )
                if args.use_start_stop_weights else None
            )
            lr = scheduled_lr(optimizer_step)
            for group in optimizer.param_groups:
                group["lr"] = lr * group.get("lr_multiplier", 1.0)
            use_ignore = args.mode == "ignore"
            if args.record_gradient_norms and batch_index == 1:
                epoch_gradient_norms = measure_gradient_probe(epoch, use_ignore)
                torch.cuda.empty_cache()
                logger.info(
                    f"epoch={epoch} shared-backbone gradient norms (weighted): "
                    + " ".join(
                        f"{name}={values['weighted']:.6g}"
                        for name, values in epoch_gradient_norms.items()
                    )
                )
            with autocast("cuda", dtype=amp_dtype, enabled=args.amp):
                if (
                    args.phase_aux_weight > 0 or args.cds_aux_weight > 0
                    or args.joint_frame_aux_weight > 0
                ):
                    outputs = model(
                        sequence, evidence=evidence, return_phase=args.phase_aux_weight > 0,
                        return_cds=args.cds_aux_weight > 0,
                        return_joint_frame=args.joint_frame_aux_weight > 0,
                    )
                    splice_logits, ss_logits = outputs[:2]
                    output_index = 2
                else:
                    splice_logits, ss_logits = model(sequence, evidence=evidence)
                    outputs = None
                    output_index = 2
                if args.phase_aux_weight > 0:
                    phase_logits = outputs[output_index]
                    output_index += 1
                    phase_labels = batch[7].to(device, non_blocking=True)
                    phase_mask = batch[8].to(device, non_blocking=True)
                    phase_loss = masked_phase_loss(
                        phase_logits, phase_labels, phase_mask
                    )
                else:
                    phase_loss = splice_logits.sum() * 0.0
                if args.cds_aux_weight > 0:
                    cds_logits = outputs[output_index]
                    output_index += 1
                    cds_index = 11 if args.phase_aux_weight > 0 else 7
                    cds_labels = batch[cds_index].to(device, non_blocking=True)
                    if args.cds_boundary_radius:
                        cds_boundary = batch[cds_index + 2].to(
                            device, non_blocking=True
                        )
                        cds_loss = boundary_weighted_cds_loss(
                            cds_logits, cds_labels, cds_boundary,
                            args.cds_far_loss_weight,
                        )
                    else:
                        cds_loss = F.cross_entropy(
                            cds_logits.reshape(-1, 2), cds_labels.reshape(-1)
                        )
                else:
                    cds_loss = splice_logits.sum() * 0.0
                if args.joint_frame_aux_weight > 0:
                    joint_logits = outputs[output_index]
                    joint_frame_loss = group_balanced_joint_frame_loss(
                        joint_logits,
                        batch[7].to(device, non_blocking=True),
                        batch[8].to(device, non_blocking=True),
                        batch[11].to(device, non_blocking=True),
                        args.joint_noncoding_weight * scales["noncoding"],
                        batch[13].to(device, non_blocking=True),
                        scales["coding"],
                    )
                else:
                    joint_frame_loss = splice_logits.sum() * 0.0
                splice_loss = scales["splice"] * candidate_loss(
                    splice_logits, splice_labels, sequence, "splice",
                    splice_ignore if use_ignore else None,
                    args.candidate_negative_weight,
                    splice_propensity,
                    args.candidate_propensity_negative_weight,
                    splice_candidate_weights,
                )
                ss_loss = scales["start_stop"] * candidate_loss(
                    ss_logits, ss_labels, sequence, "start_stop",
                    ss_ignore if use_ignore else None,
                    args.candidate_negative_weight,
                    ss_propensity,
                    args.candidate_propensity_negative_weight,
                    ss_candidate_weights,
                )
                loss = (
                    args.splice_loss_weight * splice_loss
                    + args.start_stop_loss_weight * ss_loss
                    + args.phase_aux_weight * phase_loss
                    + args.cds_aux_weight * cds_loss
                    + args.joint_frame_aux_weight * joint_frame_loss
                )
            if not torch.isfinite(loss):
                logger.warning(
                    f"non-finite loss at epoch={epoch} batch={batch_index}; "
                    "clearing gradients and skipping batch"
                )
                optimizer.zero_grad(set_to_none=True)
                accumulated = 0
                continue
            scaled = loss / args.grad_accum
            (scaler.scale(scaled) if use_scaler else scaled).backward()
            accumulated += 1
            if accumulated == args.grad_accum:
                if use_scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if use_scaler:
                    scaler.step(optimizer); scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accumulated = 0
                optimizer_step += 1
            totals["loss"] += float(loss.item())
            totals["splice"] += float(splice_loss.item())
            totals["ss"] += float(ss_loss.item())
            totals["phase"] += float(phase_loss.item())
            totals["cds"] += float(cds_loss.item())
            totals["joint_frame"] += float(joint_frame_loss.item())
            if batch_index % 500 == 0:
                logger.info(
                    f"epoch={epoch} batch={batch_index:,}/{len(train_loader):,} "
                    f"loss={totals['loss']/batch_index:.5f} lr={lr:.2e}"
                )
        if accumulated:
            if use_scaler:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if use_scaler:
                scaler.step(optimizer); scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_step += 1

        if args.all_splits_as_train:
            metrics, validation_losses = None, None
        else:
            metrics, validation_losses = evaluate(
                model, val_loader, device, args.amp, center_left, center_right,
                args.splice_loss_weight,
                args.phase_aux_weight,
                args.cds_aux_weight,
                args.cds_boundary_radius,
                args.cds_far_loss_weight,
                args.joint_frame_aux_weight,
                args.joint_noncoding_weight,
                amp_dtype=amp_dtype,
                start_stop_loss_weight=args.start_stop_loss_weight,
            )
        mean_ap = None if metrics is None else sum(
            metrics[name]["AP"]
            for name in ("donor", "acceptor", "start", "stop")
        ) / 4
        row = {
            "epoch": epoch,
            "train_loss": totals["loss"] / len(train_loader),
            "train_splice_loss": totals["splice"] / len(train_loader),
            "train_start_stop_loss": totals["ss"] / len(train_loader),
            "train_phase_loss": totals["phase"] / len(train_loader),
            "train_cds_loss": totals["cds"] / len(train_loader),
            "train_joint_frame_loss": (
                totals["joint_frame"] / len(train_loader)
            ),
            "validation_loss": None if validation_losses is None else validation_losses["loss"],
            "validation_splice_loss": (
                None if validation_losses is None else validation_losses["splice_loss"]
            ),
            "validation_start_stop_loss": (
                None if validation_losses is None else validation_losses["start_stop_loss"]
            ),
            "validation_phase_loss": (
                None if validation_losses is None else validation_losses["phase_loss"]
            ),
            "validation_cds_loss": (
                None if validation_losses is None else validation_losses["cds_loss"]
            ),
            "validation_joint_frame_loss": (
                None if validation_losses is None
                else validation_losses["joint_frame_loss"]
            ),
            "validation_cds": (
                None if metrics is None else metrics.get("cds")
            ),
            "validation_joint_cds": (
                None if metrics is None else metrics.get("joint_cds")
            ),
            "train_shared_backbone_gradient_norms": epoch_gradient_norms,
            "shared_backbone_parameter_count": shared_backbone_parameter_count,
            "backbone_learning_rate": lr * args.backbone_lr_multiplier,
            "head_learning_rate": lr,
            "staged_freeze_active": freeze_active,
            "frozen_pretrained_parameter_count": (
                frozen_parameter_count if freeze_active else 0
            ),
            "gradient_probe_file": gradient_probe_file,
            "validation_reference": metrics,
            "mean_AP": mean_ap,
            "epoch_seconds": time.time() - epoch_start,
        }
        history.append(row)
        improved = (
            metrics is None
            or mean_ap > best_score + args.early_stopping_min_delta
        )
        if metrics is not None:
            if improved:
                best_score = mean_ap
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
        if plateau is not None and metrics is not None and optimizer_step >= warmup:
            before = [group['lr'] for group in optimizer.param_groups]
            plateau.step(mean_ap)
            after = [group['lr'] for group in optimizer.param_groups]
            reduced = any(new < old for old, new in zip(before, after))
            if reduced:
                plateau_base_lr = max(
                    args.plateau_min_lr, plateau_base_lr * args.plateau_factor
                )
            row['plateau_lr_reduced'] = reduced
            row['next_base_learning_rate'] = plateau_base_lr
            logger.info(f'plateau: reduced={reduced} next_base_lr={plateau_base_lr:.3g}')
        if metrics is not None and args.stop_patience > 0:
            row['ap_or_loss_stop'] = ap_or_loss_stop_decision(
                history, args.stop_patience, args.stop_min_epochs,
                args.stop_ap_delta, args.stop_loss_delta,
            )
            logger.info(f"AP-or-loss stop check: {row['ap_or_loss_stop']}")
        if metrics is None:
            logger.info(
                f"Epoch {epoch}: train loss={row['train_loss']:.5f}; "
                "no held-out evaluation (final all-chromosome training)"
            )
        else:
            logger.info(
                f"Epoch {epoch}: train loss={row['train_loss']:.5f}; "
                f"validation loss={row['validation_loss']:.5f}; "
                f"mean {args.reference_name} AP={mean_ap:.4f}\n    "
                + format_metrics(metrics).replace("\n", "\n    ")
            )
            if "cds" in metrics:
                cds = metrics["cds"]
                logger.info(
                    f"    CDS AP={cds['AP']:.4f} F1={cds['F1']:.4f} "
                    f"P={cds['P']:.4f} R={cds['R']:.4f} "
                    f"thr={cds['threshold']:.4f}"
                )
            if "joint_cds" in metrics:
                joint_cds = metrics["joint_cds"]
                logger.info(
                    f"    Joint CDS AP={joint_cds['AP']:.4f} "
                    f"F1={joint_cds['F1']:.4f} "
                    f"P={joint_cds['P']:.4f} R={joint_cds['R']:.4f} "
                    f"thr={joint_cds['threshold']:.4f}"
                )
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "plateau_scheduler_state_dict": None if plateau is None else plateau.state_dict(),
            "plateau_base_lr": plateau_base_lr,
            "scaler_state_dict": scaler.state_dict(),
            "data_generator_state": generator.get_state(),
            "optimizer_step": optimizer_step,
            "history": history,
            "mean_AP": mean_ap,
            "best_validation_mean_AP": None if metrics is None else best_score,
            "epochs_without_improvement": epochs_without_improvement,
            "config": {
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            } | {
                "data_root": str(args.data_root), "output_dir": str(output_dir),
                "init_checkpoint": (
                    None if args.init_checkpoint is None
                    else str(args.init_checkpoint.resolve())
                ),
                "init_backbone_checkpoint": (
                    None if args.init_backbone_checkpoint is None
                    else str(args.init_backbone_checkpoint.resolve())
                ),
                "initialization": initialization,
                "d_model": args.d_model, "d_state": 64, "n_layers": 8, "dropout": 0.1,
                "regime": "chrxtrain" if args.include_test_in_train else "heldout",
            },
        }
        torch.save(checkpoint, output_dir / "last_model.pt")
        epoch_dir = output_dir / "epoch_checkpoints"
        epoch_dir.mkdir(exist_ok=True)
        epoch_width = max(3, len(str(args.epochs)))
        torch.save(checkpoint, epoch_dir / f"epoch_{epoch:0{epoch_width}d}.pt")
        if improved:
            torch.save(checkpoint, output_dir / "best_model.pt")
        if (
            metrics is not None
            and args.early_stopping_patience > 0
            and epochs_without_improvement >= args.early_stopping_patience
        ):
            early_stopped = True
            stopped_epoch = epoch
            logger.info(
                f"Early stopping at epoch {epoch}: no validation mean-AP "
                f"improvement > {args.early_stopping_min_delta:g} for "
                f"{epochs_without_improvement} consecutive epochs; "
                f"best={best_score:.6f}"
            )
            break
        if row.get('ap_or_loss_stop', {}).get('stop'):
            early_stopped = True
            stopped_epoch = epoch
            logger.info(
                f"Early stopping at epoch {epoch}: neither validation mean AP nor "
                f"validation loss improved for {row['ap_or_loss_stop']['stale_epochs']} "
                f"epochs; {row['ap_or_loss_stop']}"
            )
            break

    test_metrics = None
    test_losses = None
    if test_loader is not None:
        saved = load_weights_checkpoint(output_dir / "best_model.pt")
        model.load_state_dict(saved["model_state_dict"])
        model.to(device)
        test_metrics, test_losses = evaluate(
            model, test_loader, device, args.amp, center_left, center_right,
            args.splice_loss_weight,
            args.phase_aux_weight,
            args.cds_aux_weight,
            args.cds_boundary_radius,
            args.cds_far_loss_weight,
            args.joint_frame_aux_weight,
            args.joint_noncoding_weight,
            amp_dtype=amp_dtype,
            start_stop_loss_weight=args.start_stop_loss_weight,
        )
    result = {
        "mode": args.mode,
        "best_validation_mean_AP": None if args.all_splits_as_train else best_score,
        "history": history,
        "test_reference": test_metrics,
        "test_losses": test_losses,
        "early_stopped": early_stopped,
        "stopped_epoch": stopped_epoch,
        "epochs_without_improvement": epochs_without_improvement,
        "elapsed_seconds": time.time() - run_start,
    }
    (output_dir / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    if test_metrics is not None:
        logger.info(f"{args.test_name} {args.reference_name}\n" + format_metrics(test_metrics))
    logger.info(f"finished in {(time.time() - run_start)/3600:.2f} h")


if __name__ == "__main__":
    main()
