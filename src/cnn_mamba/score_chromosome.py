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
from .evidence_tracks import configure as configure_evidence, scoring_evidence

PRECISIONS = {"bf16": torch.bfloat16, "fp32": None}


def add_precision_argument(parser):
    parser.add_argument(
        "--precision", choices=tuple(PRECISIONS), default="bf16",
        help="Forward-pass precision. bf16 (default) autocasts on CUDA, about 1.7x faster than fp32.",
    )


def forward_precision(precision: str):
    """Autocast context for the model forward; outputs are cast back to FP32 by callers."""
    dtype = PRECISIONS[precision]
    return torch.autocast("cuda", dtype=dtype, enabled=dtype is not None)


def check_complete_precision(output_dir: Path, precision: str) -> bool:
    """Return True if output_dir is complete with this precision; refuse a different one."""
    if not (output_dir / ".complete.json").is_file():
        return False
    metadata = json.loads((output_dir / "metadata.json").read_text())
    previous = metadata.get("precision", "fp32")
    if previous != precision:
        raise SystemExit(
            f"{output_dir} is complete at precision {previous}, not {precision}; "
            "use another output directory"
        )
    return True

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


class SiteScoreWriter:
    """Store every canonical plus-strand candidate's probability from scored windows."""

    def __init__(self, output_dir: Path, fasta, chrom: str, chrom_len: int):
        self.output_dir = output_dir
        self.chrom_len = chrom_len
        self.counts = count_candidates(fasta, chrom, chrom_len)
        output_dir.mkdir(parents=True, exist_ok=True)
        self.arrays = {}
        for name, count in self.counts.items():
            self.arrays[name] = {
                "positions": np.lib.format.open_memmap(output_dir / f"{name}_positions0.npy", mode="w+", dtype=np.uint32, shape=(count,)),
                "scores": np.lib.format.open_memmap(output_dir / f"{name}_scores.npy", mode="w+", dtype=np.float32, shape=(count,)),
            }
        self.arrays["stop"]["motif_code"] = np.lib.format.open_memmap(output_dir / "stop_motif_codes.npy", mode="w+", dtype=np.uint8, shape=(self.counts["stop"],))
        self.offsets = {name: 0 for name in TASKS}

    def add(self, start, sequence, splice, start_stop, left, right):
        """Write one window's owned [left, right) candidates; probabilities are (length, 3)."""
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
                self.arrays[name]["motif_code"][destination] = np.where(middle == G, 2, np.where(last == G, 1, 0)).astype(np.uint8)
            self.offsets[name] += count

    def finish(self, metadata: dict) -> None:
        for name in TASKS:
            if self.offsets[name] != self.counts[name]:
                raise RuntimeError(f"{name}: wrote {self.offsets[name]}, expected {self.counts[name]}")
            for array in self.arrays[name].values():
                array.flush()
        metadata = metadata | {"candidate_counts": self.counts, "written_counts": self.offsets}
        atomic_json(self.output_dir / "metadata.json", metadata)
        atomic_json(self.output_dir / ".complete.json", {"schema": "droso_score_complete_v1", "counts": self.offsets})


def site_metadata(checkpoint, checkpoint_path: Path, fasta_path: Path, display_chrom: str,
                  chrom: str, chrom_len: int, window: int, stride: int, started: float,
                  precision: str = "fp32") -> dict:
    return {
        "precision": precision,
        "schema": "droso_chrx_all_candidate_scores_v1", "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_step": checkpoint["optimizer_step"],
        "checkpoint_epoch": (
            int(checkpoint["epoch"]) if checkpoint.get("epoch") is not None else None
        ),
        "fasta": str(fasta_path.resolve()), "chromosome": display_chrom,
        "fasta_sequence_name": chrom, "chromosome_length": chrom_len,
        "strand": "+", "window_size": window, "stride": stride,
        "ownership": "midpoint partition of 50%-overlap windows; chromosome edges retained",
        "position_convention": "zero-based genomic start of motif",
        "regime": checkpoint["config"].get("regime", "unspecified"),
        "elapsed_seconds": time.time() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fasta", type=Path, required=True)
    parser.add_argument("--chrom", required=True, help="FASTA accession/sequence name")
    parser.add_argument("--display-chrom", default="chrX")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument(
        "--evidence-root", type=Path,
        help="Evidence tracks for a checkpoint trained with --evidence-root (plus strand of --chrom).",
    )
    parser.add_argument(
        "--evidence-mode", choices=("full", "off", "rna", "protein"), default="full",
    )
    add_precision_argument(parser)
    args = parser.parse_args()
    if args.evidence_root is not None:
        configure_evidence(args.evidence_root, args.evidence_mode)
    if check_complete_precision(args.output_dir, args.precision):
        print(f"already complete: {args.output_dir}", flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    window = int(checkpoint["config"]["window_size"])
    stride = int(checkpoint["config"]["stride"])
    batch_size = args.batch_size or ({5000: 8, 10000: 4, 20000: 2}.get(window, 1))
    device = torch.device("cuda")
    model = model_from_checkpoint(checkpoint, device).eval()
    fasta = pysam.FastaFile(str(args.fasta))
    chrom_len = fasta.get_reference_length(args.chrom)
    writer = SiteScoreWriter(args.output_dir, fasta, args.chrom, chrom_len)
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
        with torch.inference_mode():
            with forward_precision(args.precision):
                splice, start_stop = model(tensor, evidence=scoring_evidence(
                    args.chrom, batch_starts, window, device))
            splice = splice.float().softmax(-1).cpu().numpy()
            start_stop = start_stop.float().softmax(-1).cpu().numpy()
        for local_index, (start, sequence) in enumerate(zip(batch_starts, encoded)):
            left, right = keep_bounds(batch_start + local_index, len(starts), window, stride)
            writer.add(start, sequence, splice[local_index], start_stop[local_index], left, right)
        done = min(batch_start + batch_size, len(starts))
        if done % 500 < batch_size or done == len(starts):
            print(f"processed={done:,}/{len(starts):,}", flush=True)
    fasta.close()
    writer.finish(site_metadata(
        checkpoint, args.checkpoint, args.fasta, args.display_chrom, args.chrom,
        chrom_len, window, stride, started, args.precision,
    ))
    print(f"complete: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
