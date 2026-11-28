"""Per-base RNA/protein evidence tracks as extra CNN-Mamba input channels.

Tracks are stored in genome orientation as ``<root>/<accession>.<plus|minus>.npy``
(uint8, shape [chromosome length, PER_STRAND]) with a ``meta.json`` listing the
channels. A window gets CHANNELS (24) inputs in transcript orientation: 11
same-strand, 11 opposite-strand, and two group-presence flags.

``configure`` (the trainer's and scorers' ``--evidence-root``) sets
``CNN_MAMBA_EVIDENCE_ROOT``, ``CNN_MAMBA_EVIDENCE_MODE`` (full, off, rna or
protein; removes groups deterministically at load time) and
``CNN_MAMBA_EVIDENCE_CHROMOSOMES`` (a prepare_droso ``--chromosomes`` JSON whose
``accessions`` map window-name chromosomes to track accessions; Drosophila
names by default). Environment variables reach DataLoader worker processes.
"""

import json
import os
from pathlib import Path

import numpy as np
import torch

PER_STRAND = (
    "rna_donor", "rna_acceptor", "rna_intron", "rna_exon_cov",
    "prot_cds", "prot_frame0", "prot_frame1", "prot_frame2", "prot_intron",
    "prot_nterm", "prot_cterm",
)
K = len(PER_STRAND)
CHANNELS = 2 * K + 2
RNA_PRESENT, PROTEIN_PRESENT = 2 * K, 2 * K + 1
_RNA = [i for i, name in enumerate(PER_STRAND) if name.startswith("rna")]
_PROTEIN = [i for i, name in enumerate(PER_STRAND) if name.startswith("prot")]
GROUPS = {
    "rna": _RNA + [K + i for i in _RNA] + [RNA_PRESENT],
    "protein": _PROTEIN + [K + i for i in _PROTEIN] + [PROTEIN_PRESENT],
}
MODES = {"full": ("rna", "protein"), "off": (), "rna": ("rna",), "protein": ("protein",)}


class EvidenceTracks:
    def __init__(self, root, mode="full", aliases=None):
        self.root = Path(root)
        self.aliases = dict(aliases or {})
        meta = json.loads((self.root / "meta.json").read_text())
        if tuple(meta["channels"]) != PER_STRAND:
            raise ValueError(f"track channels differ from this module: {meta['channels']}")
        if mode not in MODES:
            raise ValueError(f"unknown evidence mode {mode!r}")
        self.mode = mode
        self.dropped = [i for group in GROUPS if group not in MODES[mode] for i in GROUPS[group]]
        self._arrays = {}

    def _track(self, accession, strand):
        key = (accession, strand)
        if key not in self._arrays:
            name = "plus" if strand == "+" else "minus"
            self._arrays[key] = np.load(self.root / f"{accession}.{name}.npy", mmap_mode="r")
        return self._arrays[key]

    def window(self, accession, strand, start, length):
        """Return uint8 [length, CHANNELS] in transcript orientation; zero past the end."""
        accession = self.aliases.get(accession, accession)
        out = np.zeros((length, CHANNELS), dtype=np.uint8)
        plus, minus = self._track(accession, "+"), self._track(accession, "-")
        end = min(start + length, plus.shape[0])
        if end > start:
            same, opposite = (plus, minus) if strand == "+" else (minus, plus)
            out[: end - start, :K] = same[start:end]
            out[: end - start, K:2 * K] = opposite[start:end]
        out[:, RNA_PRESENT] = out[:, PROTEIN_PRESENT] = 255
        if strand == "-":
            # Minus windows are reverse complements of genome[start:start+length].
            out = out[::-1].copy()
        out[:, self.dropped] = 0
        return out


_TRACKS = None


def configure(root, mode="full", chromosomes=None):
    """Turn evidence input on for this process and its DataLoader workers."""
    global _TRACKS
    if mode not in MODES:
        raise ValueError(f"unknown evidence mode {mode!r}")
    os.environ["CNN_MAMBA_EVIDENCE_ROOT"] = str(root)
    os.environ["CNN_MAMBA_EVIDENCE_MODE"] = mode
    if chromosomes is not None:
        os.environ["CNN_MAMBA_EVIDENCE_CHROMOSOMES"] = str(chromosomes)
    _TRACKS = None
    return tracks()


def tracks():
    """Process-wide tracks from the environment, or None when evidence input is off."""
    global _TRACKS
    root = os.environ.get("CNN_MAMBA_EVIDENCE_ROOT")
    if not root:
        return None
    if _TRACKS is None:
        chromosomes = os.environ.get("CNN_MAMBA_EVIDENCE_CHROMOSOMES")
        if chromosomes:
            aliases = json.loads(Path(chromosomes).read_text())["accessions"]
        else:
            from .prepare_droso import CHROMS as aliases
        _TRACKS = EvidenceTracks(
            root, os.environ.get("CNN_MAMBA_EVIDENCE_MODE", "full"), aliases,
        )
    return _TRACKS


def pack_window(path, sequence):
    """Append evidence channels to a window's token array, using its file name.

    Window files are named ``<chromosome>_<plus|minus>_<start>.npz``.
    """
    source = tracks()
    if source is None:
        return sequence
    name, orientation, start = Path(path).stem.rsplit("_", 2)
    strand = "+" if orientation == "plus" else "-"
    evidence = source.window(name, strand, int(start), len(sequence))
    return torch.cat([sequence.unsqueeze(-1), torch.from_numpy(evidence.astype(np.int64))], -1)


def unpack_evidence(sequence):
    if sequence.dim() == 3:
        return sequence[..., 0], sequence[..., 1:]
    return sequence, None


def scoring_evidence(accession, starts, length, device):
    """Plus-strand evidence for chromosome scoring windows, or None."""
    source = tracks()
    if source is None:
        return None
    batch = np.stack([source.window(accession, "+", start, length) for start in starts])
    return torch.from_numpy(batch).to(device)


def drop_groups(evidence, probability):
    """Zero each evidence group per window with the given probability (training only)."""
    keep = torch.ones_like(evidence[:, :1, :])
    for indices in GROUPS.values():
        mask = (torch.rand(evidence.shape[0], 1, 1, device=evidence.device) >= probability)
        keep[..., indices] = keep[..., indices] * mask.to(keep.dtype)
    return evidence * keep
