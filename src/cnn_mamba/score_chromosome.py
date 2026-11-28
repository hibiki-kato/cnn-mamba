#!/usr/bin/env python3
"""Score every plus-strand canonical candidate on Dmel chrX at checkpoint geometry."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import pysam
import torch

from .model import model_from_checkpoint
from .inference import add_batch_arguments, add_device_argument, configure_batch_size, configure_threads, resolve_device, inference_precision, completed_output, prepare_inference_model
from .evidence_tracks import configure as configure_evidence, scoring_evidence

ENCODE = np.full(256, 4, dtype=np.uint8)
for _base, _value in (("A", 0), ("C", 1), ("G", 2), ("T", 3)):
    ENCODE[ord(_base)] = _value
A, C, G, T = 0, 1, 2, 3
TASKS = ("donor", "acceptor", "start", "stop")
LENGTHS = {"donor": 2, "acceptor": 2, "start": 3, "stop": 3}


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.tmp.", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    except Exception:
        Path(name).unlink(missing_ok=True)
        raise


def encode(text: str):
    return ENCODE[np.frombuffer(text.encode("ascii"), dtype=np.uint8)]


def masks(sequence):
    donor = np.zeros(len(sequence), dtype=bool)
    acceptor = np.zeros(len(sequence), dtype=bool)
    start = np.zeros(len(sequence), dtype=bool)
    stop = np.zeros(len(sequence), dtype=bool)
    donor[:-1] = (sequence[:-1] == G) & (sequence[1:] == T)
    acceptor[:-1] = (sequence[:-1] == A) & (sequence[1:] == G)
    start[:-2] = (sequence[:-2] == A) & (sequence[1:-1] == T) & (sequence[2:] == G)
    x0, x1, x2 = sequence[:-2], sequence[1:-1], sequence[2:]
    stop[:-2] = ((x0 == T) & (x1 == A) & ((x2 == A) | (x2 == G))) | ((x0 == T) & (x1 == G) & (x2 == A))
    return {"donor": donor, "acceptor": acceptor, "start": start, "stop": stop}


def count_candidates(fasta, chrom, length, chunk=5_000_000):
    counts = {name: 0 for name in TASKS}
    for start in range(0, length, chunk):
        end = min(length, start + chunk)
        sequence = encode(fasta.fetch(chrom, start, min(length, end + 2)).upper())
        local = masks(sequence)
        for name in TASKS:
            counts[name] += int(local[name][:end-start].sum())
    return counts


def keep_bounds(index, number, window, stride):
    flank = (window - stride) // 2
    if number == 1:
        return 0, window
    if index == 0:
        return 0, window - flank
    if index == number - 1:
        return flank, window
    return flank, window - flank


class SiteWriter:
    """Candidate-site arrays of one chromosome, filled window by window."""

    def __init__(self, output_dir, fasta, chrom, chrom_len):
        self.output_dir, self.chrom_len = output_dir, chrom_len
        output_dir.mkdir(parents=True, exist_ok=True)
        self.counts = count_candidates(fasta, chrom, chrom_len)
        self.offsets = {name: 0 for name in TASKS}

        def memmap(name, dtype, count):
            return np.lib.format.open_memmap(output_dir / name, mode="w+", dtype=dtype, shape=(count,))

        self.arrays = {
            name: {"positions": memmap(f"{name}_positions0.npy", np.uint32, count),
                   "scores": memmap(f"{name}_scores.npy", np.float32, count)}
            for name, count in self.counts.items()
        }
        self.arrays["stop"]["motif_code"] = memmap("stop_motif_codes.npy", np.uint8, self.counts["stop"])

    def add(self, start, sequence, left, right, splice, start_stop):
        """Write the owned candidates of one window from (length, class) probabilities."""
        local_masks = masks(sequence)
        for name in TASKS:
            valid_right = min(right, self.chrom_len - start - LENGTHS[name] + 1)
            if valid_right <= left:
                continue
            positions = np.flatnonzero(local_masks[name][left:valid_right]) + left
            count = len(positions)
            if not count:
                continue
            destination = slice(self.offsets[name], self.offsets[name] + count)
            self.arrays[name]["positions"][destination] = start + positions
            probs = splice if name in ("donor", "acceptor") else start_stop
            cls = 1 if name in ("donor", "start") else 2
            self.arrays[name]["scores"][destination] = probs[positions, cls]
            if name == "stop":
                middle, last = sequence[positions + 1], sequence[positions + 2]
                self.arrays[name]["motif_code"][destination] = np.where(
                    middle == G, 2, np.where(last == G, 1, 0)).astype(np.uint8)
            self.offsets[name] += count

    def finish(self, args, checkpoint, device, batch_size, window, stride, started):
        for name in TASKS:
            if self.offsets[name] != self.counts[name]:
                raise RuntimeError(f"{name}: wrote {self.offsets[name]}, expected {self.counts[name]}")
            for array in self.arrays[name].values():
                array.flush()
        metadata = {
            "device": str(device), "backend": "torch", "precision": args.precision, "compile_scan": args.compile_scan, "threads": torch.get_num_threads(), "batch_size": batch_size,
            "schema": "droso_chrx_all_candidate_scores_v1", "checkpoint": str(args.checkpoint.resolve()),
            "checkpoint_step": checkpoint.get("optimizer_step"),
            "checkpoint_epoch": (
                int(checkpoint["epoch"]) if checkpoint.get("epoch") is not None else None
            ),
            "fasta": str(args.fasta.resolve()), "chromosome": args.display_chrom,
            "fasta_sequence_name": args.chrom, "chromosome_length": self.chrom_len,
            "strand": "+", "window_size": window, "stride": stride,
            "ownership": "midpoint partition of 50%-overlap windows; chromosome edges retained",
            "position_convention": "zero-based genomic start of motif",
            "candidate_counts": self.counts, "written_counts": self.offsets,
            "regime": checkpoint["config"].get("regime", "unspecified"),
            "elapsed_seconds": time.time() - started,
        }
        atomic_json(self.output_dir / "metadata.json", metadata)
        atomic_json(self.output_dir / ".complete.json", {"schema": "droso_score_complete_v1", "counts": self.offsets})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fasta", type=Path, required=True)
    parser.add_argument("--chrom", required=True, help="FASTA accession/sequence name")
    parser.add_argument("--display-chrom", default="chrX")
    add_batch_arguments(parser)
    add_device_argument(parser)
    parser.add_argument(
        "--evidence-root", type=Path,
        help="Evidence tracks for a checkpoint trained with --evidence-root (plus strand of --chrom).",
    )
    parser.add_argument(
        "--evidence-mode", choices=("full", "off", "rna", "protein"), default="full",
    )
    args = parser.parse_args()
    if args.evidence_root is not None:
        configure_evidence(args.evidence_root, args.evidence_mode)
    if completed_output(args.output_dir, args.precision, args.compile_scan):
        print(f"already complete: {args.output_dir}", flush=True)
        return
    device = resolve_device(args.device)
    configure_threads(args.threads, device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    window = int(checkpoint["config"]["window_size"])
    stride = int(checkpoint["config"]["stride"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = model_from_checkpoint(checkpoint, device).eval()
    model = prepare_inference_model(model, device, args.precision, args.compile_scan)
    batch_size = configure_batch_size(args, model, window, device)
    print(f"device={device} backend=torch batch_size={batch_size}", flush=True)
    fasta = pysam.FastaFile(str(args.fasta))
    chrom_len = fasta.get_reference_length(args.chrom)
    writer = SiteWriter(args.output_dir, fasta, args.chrom, chrom_len)
    starts = list(range(0, chrom_len, stride))
    started = time.time()
    for batch_start in range(0, len(starts), batch_size):
        batch_starts = starts[batch_start:batch_start + batch_size]
        encoded = []
        for start in batch_starts:
            text = fasta.fetch(args.chrom, start, min(chrom_len, start + window)).upper()
            encoded.append(encode(text + "N" * (window - len(text))))
        encoded = np.stack(encoded)
        tensor = torch.from_numpy(encoded).long().to(device)
        with torch.inference_mode(), inference_precision(args.precision, device):
            splice, start_stop = model(tensor, evidence=scoring_evidence(
                args.chrom, batch_starts, window, device))
            splice, start_stop = splice.float().softmax(-1).cpu().numpy(), start_stop.float().softmax(-1).cpu().numpy()
        for local_index, (start, sequence) in enumerate(zip(batch_starts, encoded)):
            index = batch_start + local_index
            left, right = keep_bounds(index, len(starts), window, stride)
            writer.add(start, sequence, left, right, splice[local_index], start_stop[local_index])
        done = min(batch_start + batch_size, len(starts))
        if done % 500 < batch_size or done == len(starts):
            print(f"processed={done:,}/{len(starts):,}", flush=True)
    fasta.close()
    writer.finish(args, checkpoint, device, batch_size, window, stride, started)
    print(f"complete: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
