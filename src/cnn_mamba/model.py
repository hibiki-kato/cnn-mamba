"""CNN--bidirectional-Mamba model used by the Drosophila experiments."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .evidence_tracks import drop_groups
from .mamba3_torch import Mamba3Torch


def _mamba3_class(backend):
    if backend == "torch":
        return Mamba3Torch
    if backend == "triton":
        try:
            from mamba_ssm import Mamba3
        except ImportError as error:
            raise ImportError(
                "Triton training requires the pinned Mamba3 environment; "
                "see environment.yml. For inference use backend='torch'."
            ) from error
        return Mamba3
    raise ValueError(f"unsupported Mamba3 backend: {backend}")


_DIRECTION_STREAMS = {}


def _direction_stream(device):
    """One side stream per CUDA device, shared by every block."""
    if device not in _DIRECTION_STREAMS:
        _DIRECTION_STREAMS[device] = torch.cuda.Stream(device=device)
    return _DIRECTION_STREAMS[device]


class BiMamba3Block(nn.Module):
    def __init__(self, d_model: int, d_state: int, headdim: int, backend="torch"):
        super().__init__()
        self.backend = backend
        self.fuse_directions = False
        Mamba3 = _mamba3_class(backend)
        self.fw = Mamba3(d_model=d_model, d_state=d_state, headdim=headdim)
        self.bw = Mamba3(d_model=d_model, d_state=d_state, headdim=headdim)
        # Issue the reverse scan on a second CUDA stream so both directions
        # can occupy the GPU at once. Autograd replays each op's backward on
        # the stream used in forward, so the backward overlaps as well.
        self.concurrent_directions = False

    def forward(self, x):
        if self.fuse_directions:
            from .mamba3_native import fused_bidirectional
            return fused_bidirectional(self, x)
        if x.device.type == "cpu" and not torch.is_grad_enabled() and self.backend == "torch":
            kernel = self.fw.cpu_kernel()
            if kernel is not None:
                out = self.fw.forward_kernel(kernel, x, torch.empty_like(x))
                return self.bw.forward_kernel(kernel, x, out, reverse=True, accumulate=True)
        if not (self.concurrent_directions and x.is_cuda):
            return self.fw(x) + self.bw(x.flip(1)).flip(1)
        current = torch.cuda.current_stream(x.device)
        side = _direction_stream(x.device)
        side.wait_stream(current)
        with torch.cuda.stream(side):
            x.record_stream(side)
            reverse = self.bw(x.flip(1)).flip(1)
        forward = self.fw(x)
        current.wait_stream(side)
        reverse.record_stream(current)
        return forward + reverse


class CNNBiMamba3Block(nn.Module):
    def __init__(self, d_model, d_state, headdim, dropout, kernel_size=7,
                 backend="torch"):
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("cnn_kernel_size must be a positive odd integer")
        self.cnn_norm = nn.LayerNorm(d_model)
        self.depthwise = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size,
            padding=kernel_size // 2, groups=d_model,
        )
        self.pointwise = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.cnn_drop = nn.Dropout(dropout)
        self.mamba_norm = nn.LayerNorm(d_model)
        self.mamba = BiMamba3Block(d_model, d_state, headdim, backend)
        self.mamba_drop = nn.Dropout(dropout)
        nn.init.ones_(self.cnn_norm.weight)
        nn.init.zeros_(self.cnn_norm.bias)
        nn.init.ones_(self.mamba_norm.weight)
        nn.init.zeros_(self.mamba_norm.bias)
        nn.init.trunc_normal_(self.depthwise.weight, std=0.02)
        nn.init.zeros_(self.depthwise.bias)
        nn.init.trunc_normal_(self.pointwise.weight, std=0.02)
        nn.init.zeros_(self.pointwise.bias)

    def forward(self, x):
        y = self._cnn(x)
        if not torch.is_grad_enabled() and not self.training:  # fresh tensors: add in place
            x = y.contiguous().add_(x)
            return self.mamba(self.mamba_norm(x)).add_(x)
        x = x + self.cnn_drop(y)
        return x + self.mamba_drop(self.mamba(self.mamba_norm(x)))

    def _cnn(self, x):
        """(batch, length, channels) -> same; avoids sequence transposes on CPU inference."""
        y = self.cnn_norm(x)
        fast = x.device.type == "cpu" and not torch.is_grad_enabled()
        kernel = self.mamba.fw.cpu_kernel() if fast and self.mamba.backend == "torch" else None
        rows = None
        if kernel is not None:
            from .mamba3_cpu import depthwise
            rows = depthwise(kernel, self.depthwise, y)
        if rows is None:
            rows = self.depthwise(y.transpose(1, 2)).transpose(1, 2)
        rows = F.gelu(rows)
        if fast and type(self.pointwise) is nn.Conv1d:
            weight = self.pointwise.weight.squeeze(-1).t()
            return torch.matmul(rows, weight).add_(self.pointwise.bias)
        return self.pointwise(rows.transpose(1, 2)).transpose(1, 2)


class FrameCNNBranch(nn.Module):
    """Codon-scale residual branch whose taps stay in the same reading frame."""

    def __init__(self, d_model, dropout, kernel_size=7, dilation=3):
        super().__init__()
        if dilation < 1:
            raise ValueError("frame_dilation must be positive")
        self.norm = nn.LayerNorm(d_model)
        self.depthwise = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size,
            padding=dilation * (kernel_size // 2), dilation=dilation,
            groups=d_model,
        )
        self.pointwise = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.drop = nn.Dropout(dropout)
        nn.init.ones_(self.norm.weight)
        nn.init.zeros_(self.norm.bias)
        nn.init.trunc_normal_(self.depthwise.weight, std=0.02)
        nn.init.zeros_(self.depthwise.bias)
        nn.init.trunc_normal_(self.pointwise.weight, std=0.02)
        nn.init.zeros_(self.pointwise.bias)

    def forward(self, x):
        y = self.norm(x).transpose(1, 2)
        y = self.pointwise(F.gelu(self.depthwise(y))).transpose(1, 2)
        return x + self.drop(y)


class SpliceMamba(nn.Module):
    """Two-head model: splice(background/donor/acceptor) and codon(background/start/stop)."""

    def __init__(self, d_model=192, d_state=64, n_layers=8, dropout=0.1,
                 architecture="cnn_mamba", cnn_kernel_size=7,
                 frame_dilation=0, phase_auxiliary=False,
                 cds_auxiliary=False, joint_frame_auxiliary=False,
                 vocab_size=5, backend="torch", evidence_channels=0, evidence_dropout=0.0):
        super().__init__()
        if architecture not in {"mamba", "cnn_mamba"}:
            raise ValueError(f"unsupported architecture: {architecture}")
        if backend not in {"torch", "triton"}:
            raise ValueError(f"unsupported Mamba3 backend: {backend}")
        self.architecture = architecture
        self.backend = backend
        self.gradient_checkpointing = False
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.evidence_channels = evidence_channels
        self.evidence_dropout = evidence_dropout
        self.evidence_proj = (
            nn.Sequential(nn.Linear(evidence_channels, d_model), nn.GELU(),
                          nn.Linear(d_model, d_model))
            if evidence_channels else None
        )
        self.input_proj = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout)
        )
        self.embed_drop = nn.Dropout(dropout)
        if architecture == "mamba":
            self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
            self.layers = nn.ModuleList([
                BiMamba3Block(d_model, d_state, min(64, d_model), backend)
                for _ in range(n_layers)
            ])
            self.drops = nn.ModuleList([nn.Dropout(dropout) for _ in range(n_layers)])
        else:
            self.layers = nn.ModuleList([
                CNNBiMamba3Block(d_model, d_state, min(64, d_model), dropout,
                                 cnn_kernel_size, backend)
                for _ in range(n_layers)
            ])
        self.final_norm = nn.LayerNorm(d_model)
        self.frame_branch = (
            FrameCNNBranch(
                d_model, dropout, kernel_size=cnn_kernel_size,
                dilation=frame_dilation,
            )
            if frame_dilation else None
        )

        def head():
            return nn.Sequential(
                nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(d_model, 3),
            )

        self.splice_head = head()
        self.start_stop_head = head()
        self.phase_head = nn.Linear(d_model, 3) if phase_auxiliary else None
        self.cds_head = nn.Linear(d_model, 2) if cds_auxiliary else None
        self.joint_frame_head = (
            nn.Linear(d_model, 4) if joint_frame_auxiliary else None
        )

    def enable_compiled_scan(self):
        """Opt into torch.compile for CUDA/CPU inference; weights/forward stay shared."""
        if self.backend != 'torch' or next(self.parameters()).device.type not in ('cuda', 'cpu'):
            raise ValueError('compiled scan requires the PyTorch backend on CUDA or CPU')
        for layer in self.modules():
            if isinstance(layer, Mamba3Torch):
                layer.compile_scan = True

    def enable_bidirectional_fusion(self):
        """Enable the optional native scan fusion without changing weights/API."""
        if self.backend != 'triton':
            raise ValueError('bidirectional fusion requires the native Triton backend')
        for layer in self.modules():
            if isinstance(layer, BiMamba3Block):
                layer.fuse_directions = True

    def set_concurrent_directions(self, enabled=True):
        """Run each BiMamba block's two scan directions on separate CUDA streams."""
        for module in self.modules():
            if isinstance(module, BiMamba3Block):
                module.concurrent_directions = enabled
        return self

    def encode(self, sequence, evidence=None):
        """Return shared per-base features before task-specific branches."""
        x = self.embedding(sequence)
        if self.evidence_proj is not None:
            if evidence is None:
                evidence = sequence.new_zeros(*sequence.shape, self.evidence_channels)
            evidence = evidence.to(x.dtype) / 255.0
            if self.training and self.evidence_dropout > 0:
                evidence = drop_groups(evidence, self.evidence_dropout)
            x = x + self.evidence_proj(evidence)
        x = self.embed_drop(self.input_proj(x))
        if self.architecture == "mamba":
            for norm, layer, drop in zip(self.norms, self.layers, self.drops):
                x = x + drop(layer(norm(x)))
        else:
            for layer in self.layers:
                if self.gradient_checkpointing and self.training:
                    x = checkpoint(
                        layer, x, use_reentrant=True, preserve_rng_state=True
                    )
                else:
                    x = layer(x)
        return self.final_norm(x)

    def forward(
        self, sequence, return_phase=False, return_cds=False,
        return_joint_frame=False, evidence=None,
    ):
        x = self.encode(sequence, evidence)
        start_stop_features = self.frame_branch(x) if self.frame_branch is not None else x
        outputs = self.splice_head(x), self.start_stop_head(start_stop_features)
        if return_phase:
            if self.phase_head is None:
                raise RuntimeError("phase output requested without phase_auxiliary=True")
            outputs += (self.phase_head(start_stop_features),)
        if return_cds:
            if self.cds_head is None:
                raise RuntimeError("CDS output requested without cds_auxiliary=True")
            outputs += (self.cds_head(start_stop_features),)
        if return_joint_frame:
            if self.joint_frame_head is None:
                raise RuntimeError(
                    "joint frame output requested without "
                    "joint_frame_auxiliary=True"
                )
            outputs += (self.joint_frame_head(start_stop_features),)
        return outputs


def model_from_checkpoint(saved, device=None):
    config = saved.get("config", {})
    state = saved["model_state_dict"]
    model = SpliceMamba(
        evidence_channels=config.get("evidence_channels", 0),
        evidence_dropout=config.get("evidence_dropout", 0.0),
        d_model=config.get("d_model", 192), d_state=config.get("d_state", 64),
        n_layers=config.get("n_layers", 8), dropout=config.get("dropout", 0.1),
        architecture=config.get("architecture", "cnn_mamba"),
        cnn_kernel_size=config.get("cnn_kernel_size", 7),
        frame_dilation=config.get("frame_dilation", 0),
        phase_auxiliary=config.get("phase_aux_weight", 0.0) > 0,
        cds_auxiliary=(
            bool(config.get("cds_auxiliary", False))
            or config.get("cds_aux_weight", 0.0) > 0
            or any(name.startswith("cds_head.") for name in state)
        ),
        joint_frame_auxiliary=(
            bool(config.get("joint_frame_auxiliary", False))
            or config.get("joint_frame_aux_weight", 0.0) > 0
            or any(name.startswith("joint_frame_head.") for name in state)
        ),
    )
    model.load_state_dict(state)
    return model if device is None else model.to(device)
