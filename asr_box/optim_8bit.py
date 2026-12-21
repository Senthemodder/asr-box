"""Pure-PyTorch Blockwise 8-Bit AdamW Optimizer for RTX 5060 8GB (Blackwell sm_120, Windows WDDM).

Zero bitsandbytes, Triton, or custom C++/Rust DLL dependencies. Shrinks optimizer state on
227M trainable parameters (OmniASR-CTC-300M-v2) from 1.82 GB (fp32 AdamW) to ~0.46 GB
(3.93x compression) while bounding step() transient VRAM to ~12 MB via L2-resident chunking.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

_SIGNED_ZERO_IDX: int = 128
_UNSIGNED_ZERO_IDX: int = 0
_ABSMAX_MIN: float = 1e-37


def create_dynamic_map(signed: bool = True) -> torch.Tensor:
    """Build a strictly increasing 256-entry Dettmers dynamic-exponent quantization map."""
    max_exp = 7
    if not signed:
        vals: list[float] = [0.0, 10.0 ** (-max_exp)]
        for exp in range(max_exp - 1, -1, -1):
            lo = 10.0 ** (-(exp + 1))
            hi = 10.0 ** (-exp)
            n_steps = 1 << (max_exp - exp)
            for j in range(1, n_steps + 1):
                vals.append(hi if j == n_steps else lo + (hi - lo) * (j / n_steps))
        qmap = torch.tensor(vals, dtype=torch.float32)
    else:
        pos: list[float] = [10.0 ** (-(max_exp - 1))]
        for exp in range(max_exp - 2, -1, -1):
            lo = 10.0 ** (-(exp + 1))
            hi = 10.0 ** (-exp)
            n_steps = 1 << (max_exp - 1 - exp)
            for j in range(1, n_steps + 1):
                pos.append(hi if j == n_steps else lo + (hi - lo) * (j / n_steps))
        neg = [-v for v in reversed(pos)]
        vals = neg + [-(10.0 ** (-max_exp)), 0.0] + pos
        qmap = torch.tensor(vals, dtype=torch.float32)
    if qmap.numel() != 256:
        raise RuntimeError(f"Expected 256 quantization levels, got {qmap.numel()}")
    return qmap


def dequantize_blockwise_8bit(
    q: torch.Tensor,
    absmax: torch.Tensor,
    qmap: torch.Tensor,
    block_size: int = 256,
) -> torch.Tensor:
    """Dequantize 1D uint8 codes using per-block fp32 absmax scales into fp32."""
    n = q.numel()
    if n == 0:
        return torch.empty(0, dtype=torch.float32, device=q.device)
    nb = absmax.numel()
    out = qmap[q.to(torch.int32)]
    if n == nb * block_size:
        out.view(nb, block_size).mul_(absmax.unsqueeze(1))
    else:
        full_blocks = nb - 1
        if full_blocks > 0:
            full_n = full_blocks * block_size
            out[:full_n].view(full_blocks, block_size).mul_(absmax[:full_blocks].unsqueeze(1))
            out[full_n:].mul_(absmax[full_blocks])
        else:
            out.mul_(absmax[0])
    return out


def quantize_blockwise_8bit_(
    x: torch.Tensor,
    midpoints: torch.Tensor,
    q_out: torch.Tensor,
    absmax_out: torch.Tensor,
    block_size: int = 256,
    signed: bool = True,
) -> None:
    """Normalize 1D fp32 tensor x in-place by block absmax and nearest-neighbor quantize."""
    n = x.numel()
    if n == 0:
        return
    if not x.is_contiguous():
        x = x.contiguous()
    nb = absmax_out.numel()
    if n == nb * block_size:
        x_2d = x.view(nb, block_size)
        amax = x_2d.abs().amax(dim=1) if signed else x_2d.amax(dim=1)
        absmax_out.copy_(amax)
        x_2d.div_(amax.clamp(min=_ABSMAX_MIN).unsqueeze(1))
    else:
        full_blocks = nb - 1
        if full_blocks > 0:
            full_n = full_blocks * block_size
            x_full = x[:full_n].view(full_blocks, block_size)
            amax_full = x_full.abs().amax(dim=1) if signed else x_full.amax(dim=1)
            absmax_out[:full_blocks].copy_(amax_full)
            x_full.div_(amax_full.clamp(min=_ABSMAX_MIN).unsqueeze(1))
            x_tail = x[full_n:]
        else:
            x_tail = x
        amax_tail = x_tail.abs().amax() if signed else x_tail.amax()
        absmax_out[full_blocks].copy_(amax_tail)
        x_tail.div_(amax_tail.clamp(min=_ABSMAX_MIN))
    codes = torch.searchsorted(midpoints, x, out_int32=True)
    q_out.copy_(codes.to(torch.uint8))


def _stochastic_round_bf16(x_f32: torch.Tensor) -> torch.Tensor:
    """Unbiased IEEE-754 stochastic rounding from fp32 to bf16 with zero GPU-CPU sync."""
    x_c = x_f32 if x_f32.is_contiguous() else x_f32.contiguous()
    bits = x_c.view(torch.int32)
    rand_u16 = torch.randint(0, 65536, x_c.shape, device=x_c.device, dtype=torch.int32)
    is_finite = torch.bitwise_and(bits, 0x7F800000) != 0x7F800000
    rounded_bits = torch.where(is_finite, torch.bitwise_and(bits + rand_u16, -65536), bits)
    return rounded_bits.view(torch.float32).to(torch.bfloat16)


class PureTorchAdamW8bit(torch.optim.Optimizer):
    """Pure-PyTorch blockwise 8-bit AdamW optimizer with dynamic absmax quantization.

    Args:
        params: Iterable of parameters or param group dicts.
        lr: Learning rate (default: 1e-3).
        betas: Running average coefficients for first and second moments (default: (0.9, 0.999)).
        eps: Denominator stability term (default: 1e-8).
        weight_decay: Decoupled weight decay coefficient (default: 1e-2).
        amsgrad: Maintain elementwise max second moment (default: False).
        maximize: Maximize objective instead of minimizing (default: False).
        block_size: Elements per dynamic absmax quantization block (default: 256).
        min_8bit_size: Keep tensors smaller than this threshold in fp32 (default: 4096).
        chunk_blocks: Blocks processed per slab to bound transient VRAM & fit L2 (default: 2048).
        stochastic_rounding: Enable unbiased stochastic rounding when updating bf16 weights.
        sqrt_second_moment: Quantize sqrt(exp_avg_sq) for 14-decade dynamic range (default: True).
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter] | Iterable[dict[str, Any]],
        lr: float | torch.Tensor = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        amsgrad: bool = False,
        *,
        maximize: bool = False,
        block_size: int = 256,
        min_8bit_size: int = 4096,
        chunk_blocks: int = 2048,
        stochastic_rounding: bool = False,
        sqrt_second_moment: bool = True,
    ) -> None:
        lr_val = float(lr.item()) if isinstance(lr, torch.Tensor) else float(lr)
        if lr_val < 0.0:
            raise ValueError(f"Invalid learning rate: {lr_val}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta1 parameter: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta2 parameter: {betas[1]}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")
        if min_8bit_size < 0:
            raise ValueError(f"min_8bit_size must be non-negative, got {min_8bit_size}")
        if chunk_blocks <= 0:
            raise ValueError(f"chunk_blocks must be positive, got {chunk_blocks}")

        defaults: dict[str, Any] = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
            "amsgrad": amsgrad,
            "maximize": maximize,
            "block_size": block_size,
            "min_8bit_size": min_8bit_size,
            "chunk_blocks": chunk_blocks,
            "stochastic_rounding": stochastic_rounding,
            "sqrt_second_moment": sqrt_second_moment,
        }
        super().__init__(params, defaults)

        self._qmap_s_cpu = create_dynamic_map(signed=True)
        self._mid_s_cpu = 0.5 * (self._qmap_s_cpu[:-1] + self._qmap_s_cpu[1:])
        self._qmap_u_cpu = create_dynamic_map(signed=False)
        self._mid_u_cpu = 0.5 * (self._qmap_u_cpu[:-1] + self._qmap_u_cpu[1:])
        self._qmap_cache: dict[
            torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ] = {}

    def _get_qmaps(
        self, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cached = self._qmap_cache.get(device)
        if cached is None:
            cached = (
                self._qmap_s_cpu.to(device=device, non_blocking=True),
                self._mid_s_cpu.to(device=device, non_blocking=True),
                self._qmap_u_cpu.to(device=device, non_blocking=True),
                self._mid_u_cpu.to(device=device, non_blocking=True),
            )
            self._qmap_cache[device] = cached
        return cached

    def _init_param_state(self, p: torch.Tensor, group: dict[str, Any]) -> dict[str, Any]:
        n = p.numel()
        block_size = int(group["block_size"])
        use_8bit = n >= int(group["min_8bit_size"])
        state: dict[str, Any] = {"step": 0, "is_8bit": use_8bit}
        if use_8bit:
            nb = (n + block_size - 1) // block_size
            state["exp_avg_q"] = torch.full(
                (n,), _SIGNED_ZERO_IDX, dtype=torch.uint8, device=p.device
            )
            state["exp_avg_absmax"] = torch.zeros(nb, dtype=torch.float32, device=p.device)
            state["exp_avg_sq_q"] = torch.full(
                (n,), _UNSIGNED_ZERO_IDX, dtype=torch.uint8, device=p.device
            )
            state["exp_avg_sq_absmax"] = torch.zeros(nb, dtype=torch.float32, device=p.device)
            if group["amsgrad"]:
                state["max_exp_avg_sq_q"] = torch.full(
                    (n,), _UNSIGNED_ZERO_IDX, dtype=torch.uint8, device=p.device
                )
                state["max_exp_avg_sq_absmax"] = torch.zeros(
                    nb, dtype=torch.float32, device=p.device
                )
        else:
            state["exp_avg"] = torch.zeros_like(
                p, dtype=torch.float32, memory_format=torch.preserve_format
            )
            state["exp_avg_sq"] = torch.zeros_like(
                p, dtype=torch.float32, memory_format=torch.preserve_format
            )
            if group["amsgrad"]:
                state["max_exp_avg_sq"] = torch.zeros_like(
                    p, dtype=torch.float32, memory_format=torch.preserve_format
                )
        return state

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load optimizer state while preserving fp32 absmax scales and uint8 codes on bf16 models."""
        super().load_state_dict(state_dict)
        saved_state = state_dict.get("state", {})
        saved_groups = state_dict.get("param_groups", [])
        uint8_keys = {"exp_avg_q", "exp_avg_sq_q", "max_exp_avg_sq_q"}
        fp32_keys = {
            "exp_avg_absmax",
            "exp_avg_sq_absmax",
            "max_exp_avg_sq_absmax",
            "exp_avg",
            "exp_avg_sq",
            "max_exp_avg_sq",
        }
        for grp_saved, grp_live in zip(saved_groups, self.param_groups):
            for saved_id, p in zip(grp_saved["params"], grp_live["params"]):
                orig = saved_state.get(saved_id)
                if not orig:
                    continue
                restored: dict[str, Any] = {}
                for k, v in orig.items():
                    if k in uint8_keys and isinstance(v, torch.Tensor):
                        restored[k] = v.to(device=p.device, dtype=torch.uint8, copy=True)
                    elif k in fp32_keys and isinstance(v, torch.Tensor):
                        restored[k] = v.to(device=p.device, dtype=torch.float32, copy=True)
                    elif k == "step":
                        restored[k] = int(v.item()) if isinstance(v, torch.Tensor) else int(v)
                    elif k == "is_8bit":
                        restored[k] = bool(v)
                    elif isinstance(v, torch.Tensor):
                        restored[k] = v.to(device=p.device, copy=True)
                    else:
                        restored[k] = v
                self.state[p] = restored

    def memory_stats(self) -> dict[str, Any]:
        """Report exact allocated optimizer state bytes and compression ratio vs fp32 AdamW."""
        total_params = 0
        quantized_params = 0
        fp32_params = 0
        state_bytes = 0
        baseline_bytes = 0
        for group in self.param_groups:
            bytes_per_param = 12 if group["amsgrad"] else 8
            for p in group["params"]:
                st = self.state.get(p)
                if not st:
                    continue
                n = p.numel()
                total_params += n
                baseline_bytes += n * bytes_per_param
                if st.get("is_8bit", False):
                    quantized_params += n
                else:
                    fp32_params += n
                for v in st.values():
                    if isinstance(v, torch.Tensor):
                        state_bytes += v.numel() * v.element_size()
        return {
            "total_params": total_params,
            "quantized_params": quantized_params,
            "fp32_params": fp32_params,
            "state_bytes": state_bytes,
            "fp32_adamw_baseline_bytes": baseline_bytes,
            "savings_bytes": baseline_bytes - state_bytes,
            "compression_ratio": (baseline_bytes / state_bytes) if state_bytes > 0 else 0.0,
        }

    def _step_8bit_param(
        self,
        p: torch.Tensor,
        grad: torch.Tensor,
        state: dict[str, Any],
        lr: float,
        beta1: float,
        beta2: float,
        eps: float,
        weight_decay: float,
        amsgrad: bool,
        maximize: bool,
        block_size: int,
        chunk_blocks: int,
        stochastic_rounding: bool,
        sqrt_second_moment: bool,
    ) -> None:
        step = int(state["step"])
        bc1 = 1.0 - beta1 ** step
        bc2_sqrt = math.sqrt(1.0 - beta2 ** step)
        step_size = lr / bc1
        wd_scale = 1.0 - lr * weight_decay

        qmap_s, mid_s, qmap_u, mid_u = self._get_qmaps(p.device)
        q1 = state["exp_avg_q"]
        amax1 = state["exp_avg_absmax"]
        q2 = state["exp_avg_sq_q"]
        amax2 = state["exp_avg_sq_absmax"]
        q_max = state["max_exp_avg_sq_q"] if amsgrad else None
        amax_max = state["max_exp_avg_sq_absmax"] if amsgrad else None

        p_contig = p.is_contiguous()
        p_flat = p.view(-1) if p_contig else p.reshape(-1)
        g_flat = grad.view(-1) if grad.is_contiguous() else grad.reshape(-1)
        n = p_flat.numel()
        chunk_elems = chunk_blocks * block_size
        p_is_fp32 = p.dtype == torch.float32
        use_sr = stochastic_rounding and p.dtype == torch.bfloat16

        for start in range(0, n, chunk_elems):
            end = min(start + chunk_elems, n)
            b_start = start // block_size
            b_end = (end + block_size - 1) // block_size

            g_raw = g_flat[start:end]
            if g_raw.dtype == torch.float32:
                g = -g_raw if maximize else g_raw
            else:
                g = g_raw.float()
                if maximize:
                    g.neg_()

            q1_c = q1[start:end]
            amax1_c = amax1[b_start:b_end]
            m = dequantize_blockwise_8bit(q1_c, amax1_c, qmap_s, block_size)
            m.mul_(beta1).add_(g, alpha=1.0 - beta1)

            q2_c = q2[start:end]
            amax2_c = amax2[b_start:b_end]
            s2 = dequantize_blockwise_8bit(q2_c, amax2_c, qmap_u, block_size)
            if sqrt_second_moment:
                s2.mul_(s2).mul_(beta2).addcmul_(g, g, value=1.0 - beta2).sqrt_()
            else:
                s2.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

            if amsgrad:
                assert q_max is not None and amax_max is not None
                qm_c = q_max[start:end]
                am_c = amax_max[b_start:b_end]
                s2_max = dequantize_blockwise_8bit(qm_c, am_c, qmap_u, block_size)
                torch.maximum(s2_max, s2, out=s2_max)
                denom = (s2_max.div(bc2_sqrt) if sqrt_second_moment else s2_max.sqrt().div_(bc2_sqrt)).add_(eps)
                quantize_blockwise_8bit_(s2_max, mid_u, qm_c, am_c, block_size, signed=False)
                del s2_max
            else:
                denom = (s2.div(bc2_sqrt) if sqrt_second_moment else s2.sqrt().div_(bc2_sqrt)).add_(eps)

            p_c = p_flat[start:end]
            if p_is_fp32:
                if weight_decay != 0.0:
                    p_c.mul_(wd_scale)
                p_c.addcdiv_(m, denom, value=-step_size)
            else:
                p_f32 = p_c.float()
                if weight_decay != 0.0:
                    p_f32.mul_(wd_scale)
                p_f32.addcdiv_(m, denom, value=-step_size)
                p_c.copy_(_stochastic_round_bf16(p_f32) if use_sr else p_f32.to(p.dtype))
                del p_f32
            del denom

            quantize_blockwise_8bit_(m, mid_s, q1_c, amax1_c, block_size, signed=True)
            quantize_blockwise_8bit_(s2, mid_u, q2_c, amax2_c, block_size, signed=False)

        if not p_contig:
            p.copy_(p_flat.view_as(p))

    @staticmethod
    def _step_fp32_bucket(
        params: list[torch.Tensor],
        grads: list[torch.Tensor],
        exp_avgs: list[torch.Tensor],
        exp_avg_sqs: list[torch.Tensor],
        max_exp_avg_sqs: list[torch.Tensor],
        step_val: int,
        lr: float,
        beta1: float,
        beta2: float,
        eps: float,
        weight_decay: float,
        amsgrad: bool,
        maximize: bool,
        stochastic_rounding: bool,
    ) -> None:
        bc1 = 1.0 - beta1 ** step_val
        bc2_sqrt = math.sqrt(1.0 - beta2 ** step_val)
        step_size = lr / bc1
        wd_scale = 1.0 - lr * weight_decay

        if any(g.dtype != torch.float32 for g in grads):
            g_list = [g.float() for g in grads]
            if maximize:
                torch._foreach_neg_(g_list)
        else:
            g_list = list(torch._foreach_neg(grads)) if maximize else grads

        torch._foreach_mul_(exp_avgs, beta1)
        torch._foreach_add_(exp_avgs, g_list, alpha=1.0 - beta1)
        torch._foreach_mul_(exp_avg_sqs, beta2)
        torch._foreach_addcmul_(exp_avg_sqs, g_list, g_list, value=1.0 - beta2)

        if amsgrad:
            torch._foreach_maximum_(max_exp_avg_sqs, exp_avg_sqs)
            denoms = torch._foreach_sqrt(max_exp_avg_sqs)
        else:
            denoms = torch._foreach_sqrt(exp_avg_sqs)
        torch._foreach_div_(denoms, bc2_sqrt)
        torch._foreach_add_(denoms, eps)

        p_dtype = params[0].dtype
        if p_dtype == torch.float32:
            if weight_decay != 0.0:
                torch._foreach_mul_(params, wd_scale)
            torch._foreach_addcdiv_(params, exp_avgs, denoms, value=-step_size)
        else:
            p_f32 = [p.float() for p in params]
            if weight_decay != 0.0:
                torch._foreach_mul_(p_f32, wd_scale)
            torch._foreach_addcdiv_(p_f32, exp_avgs, denoms, value=-step_size)
            use_sr = stochastic_rounding and p_dtype == torch.bfloat16
            for p, pf in zip(params, p_f32):
                p.copy_(_stochastic_round_bf16(pf) if use_sr else pf.to(p_dtype))

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        """Perform a single optimization step."""
        loss: float | None = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr_raw = group["lr"]
            lr = float(lr_raw.item()) if isinstance(lr_raw, torch.Tensor) else float(lr_raw)
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            weight_decay = float(group["weight_decay"])
            amsgrad = bool(group["amsgrad"])
            maximize = bool(group["maximize"])
            block_size = int(group["block_size"])
            chunk_blocks = int(group["chunk_blocks"])
            stochastic_rounding = bool(group["stochastic_rounding"])
            sqrt_second_moment = bool(group["sqrt_second_moment"])

            fp32_buckets: dict[
                tuple[torch.device, torch.dtype, int],
                tuple[
                    list[torch.Tensor],
                    list[torch.Tensor],
                    list[torch.Tensor],
                    list[torch.Tensor],
                    list[torch.Tensor],
                ],
            ] = {}

            for p in group["params"]:
                grad = p.grad
                if grad is None or p.numel() == 0:
                    continue
                if grad.is_sparse:
                    raise RuntimeError("PureTorchAdamW8bit does not support sparse gradients")
                if p.is_complex():
                    raise RuntimeError("PureTorchAdamW8bit does not support complex parameters")

                state = self.state[p]
                if len(state) == 0:
                    state.update(self._init_param_state(p, group))
                state["step"] = int(state["step"]) + 1

                if state["is_8bit"]:
                    self._step_8bit_param(
                        p=p,
                        grad=grad,
                        state=state,
                        lr=lr,
                        beta1=beta1,
                        beta2=beta2,
                        eps=eps,
                        weight_decay=weight_decay,
                        amsgrad=amsgrad,
                        maximize=maximize,
                        block_size=block_size,
                        chunk_blocks=chunk_blocks,
                        stochastic_rounding=stochastic_rounding,
                        sqrt_second_moment=sqrt_second_moment,
                    )
                else:
                    key = (p.device, p.dtype, int(state["step"]))
                    if key not in fp32_buckets:
                        fp32_buckets[key] = ([], [], [], [], [])
                    b_p, b_g, b_m, b_v, b_vmax = fp32_buckets[key]
                    b_p.append(p)
                    b_g.append(grad)
                    b_m.append(state["exp_avg"])
                    b_v.append(state["exp_avg_sq"])
                    if amsgrad:
                        b_vmax.append(state["max_exp_avg_sq"])

            for (_, _, step_val), (b_p, b_g, b_m, b_v, b_vmax) in fp32_buckets.items():
                self._step_fp32_bucket(
                    params=b_p,
                    grads=b_g,
                    exp_avgs=b_m,
                    exp_avg_sqs=b_v,
                    max_exp_avg_sqs=b_vmax,
                    step_val=step_val,
                    lr=lr,
                    beta1=beta1,
                    beta2=beta2,
                    eps=eps,
                    weight_decay=weight_decay,
                    amsgrad=amsgrad,
                    maximize=maximize,
                    stochastic_rounding=stochastic_rounding,
                )
        return loss


def _build_parity_net(seed: int, device: torch.device) -> nn.Sequential:
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Linear(128, 256),
        nn.LayerNorm(256),
        nn.GELU(),
        nn.Linear(256, 256),
        nn.LayerNorm(256),
        nn.GELU(),
        nn.Linear(256, 68),
    ).to(device)


def _test_quantization_roundtrip(device: torch.device) -> None:
    qmap_s = create_dynamic_map(signed=True).to(device)
    mid_s = 0.5 * (qmap_s[:-1] + qmap_s[1:])
    qmap_u = create_dynamic_map(signed=False).to(device)
    mid_u = 0.5 * (qmap_u[:-1] + qmap_u[1:])

    assert qmap_s.numel() == 256 and (qmap_s[1:] > qmap_s[:-1]).all()
    assert float(qmap_s[0]) == -1.0 and float(qmap_s[_SIGNED_ZERO_IDX]) == 0.0 and float(qmap_s[-1]) == 1.0
    assert qmap_u.numel() == 256 and (qmap_u[1:] > qmap_u[:-1]).all()
    assert float(qmap_u[0]) == 0.0 and float(qmap_u[-1]) == 1.0

    gen = torch.Generator().manual_seed(123)
    for numel in (4096, 5000, 136):
        nb = (numel + 255) // 256
        x = torch.randn(numel, generator=gen).to(device)
        if numel >= 512:
            x[256:512].zero_()
        q = torch.empty(numel, dtype=torch.uint8, device=device)
        amax = torch.empty(nb, dtype=torch.float32, device=device)
        quantize_blockwise_8bit_(x.clone(), mid_s, q, amax, block_size=256, signed=True)
        x_hat = dequantize_blockwise_8bit(q, amax, qmap_s, block_size=256)
        rel_err = float((x - x_hat).norm() / x.norm())
        assert rel_err < 0.02, f"Signed quant rel_err too high ({numel}): {rel_err:.5f}"
        if numel >= 512:
            assert float(x_hat[256:512].abs().max()) == 0.0, "Zero block drifted"

        # Spiky positive second-moment sqrt values spanning 5+ orders of magnitude
        u = (10.0 ** (-5.0 * torch.rand(numel, generator=gen))).to(device)
        quantize_blockwise_8bit_(u.clone(), mid_u, q, amax, block_size=256, signed=False)
        u_hat = dequantize_blockwise_8bit(q, amax, qmap_u, block_size=256)
        rel_err_u = float((u - u_hat).norm() / u.norm())
        assert rel_err_u < 0.02, f"Unsigned quant rel_err too high ({numel}): {rel_err_u:.5f}"


def _test_convergence_parity(device: torch.device) -> tuple[float, float, float]:
    gen = torch.Generator().manual_seed(42)
    x = torch.randn(32, 128, generator=gen).to(device)
    y = torch.randint(0, 68, (32,), generator=gen).to(device)

    m_ref = _build_parity_net(7, device)
    m_8b = _build_parity_net(7, device)
    opt_ref = torch.optim.AdamW(m_ref.parameters(), lr=3e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2)
    opt_8b = PureTorchAdamW8bit(m_8b.parameters(), lr=3e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2)

    init_loss = float(F.cross_entropy(m_ref(x), y).item())
    loss_ref = init_loss
    loss_8b = init_loss
    for _ in range(40):
        opt_ref.zero_grad(set_to_none=True)
        l_ref = F.cross_entropy(m_ref(x), y)
        l_ref.backward()
        opt_ref.step()
        loss_ref = float(l_ref.item())

        opt_8b.zero_grad(set_to_none=True)
        l_8b = F.cross_entropy(m_8b(x), y)
        l_8b.backward()
        for p in m_8b.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()
        opt_8b.step()
        for p in m_8b.parameters():
            assert torch.isfinite(p).all()
        loss_8b = float(l_8b.item())

    w_ref = torch.cat([p.detach().reshape(-1) for p in m_ref.parameters()])
    w_8b = torch.cat([p.detach().reshape(-1) for p in m_8b.parameters()])
    cos_sim = float(F.cosine_similarity(w_ref.unsqueeze(0), w_8b.unsqueeze(0)).item())
    assert loss_8b < 0.5 * init_loss, f"8-bit AdamW failed to converge: {init_loss:.4f} -> {loss_8b:.4f}"
    assert abs(loss_8b - loss_ref) < 0.05, f"Loss parity mismatch: ref={loss_ref:.4f} vs 8b={loss_8b:.4f}"
    assert cos_sim > 0.999, f"Weight cosine parity too low: {cos_sim:.6f}"

    # Quick variant checks: amsgrad, maximize, and raw-v quantization
    for amsgrad, maximize, sqrt_v in ((True, False, True), (False, True, True), (False, False, False)):
        ma = _build_parity_net(11, device)
        mb = _build_parity_net(11, device)
        oa = torch.optim.AdamW(ma.parameters(), lr=2e-3, amsgrad=amsgrad, maximize=maximize)
        ob = PureTorchAdamW8bit(
            mb.parameters(), lr=2e-3, amsgrad=amsgrad, maximize=maximize, sqrt_second_moment=sqrt_v
        )
        for _ in range(8):
            oa.zero_grad(set_to_none=True)
            F.cross_entropy(ma(x), y).backward()
            oa.step()
            ob.zero_grad(set_to_none=True)
            F.cross_entropy(mb(x), y).backward()
            ob.step()
        wa = torch.cat([p.detach().reshape(-1) for p in ma.parameters()])
        wb = torch.cat([p.detach().reshape(-1) for p in mb.parameters()])
        v_cos = float(F.cosine_similarity(wa.unsqueeze(0), wb.unsqueeze(0)).item())
        assert torch.isfinite(wb).all() and v_cos > 0.998, f"Variant parity failed: {v_cos:.6f}"

    return loss_ref, loss_8b, cos_sim


def _test_bf16_and_checkpoint(device: torch.device) -> None:
    # 1. Verify stochastic rounding prevents pure-bf16 weight stagnation under small lr
    torch.manual_seed(99)
    w_rne = nn.Parameter(torch.ones(256, 256, dtype=torch.bfloat16, device=device))
    w_sr = nn.Parameter(torch.ones(256, 256, dtype=torch.bfloat16, device=device))
    opt_rne = PureTorchAdamW8bit([w_rne], lr=1e-4, weight_decay=0.0, stochastic_rounding=False)
    opt_sr = PureTorchAdamW8bit([w_sr], lr=1e-4, weight_decay=0.0, stochastic_rounding=True)
    ones_g = torch.ones_like(w_rne)
    for _ in range(20):
        w_rne.grad = ones_g.clone()
        opt_rne.step()
        w_sr.grad = ones_g.clone()
        opt_sr.step()
    assert float((w_rne.float() - 1.0).abs().max()) == 0.0, "Expected bf16 RNE stagnation at lr=1e-4"
    mean_sr = float(w_sr.float().mean().item())
    assert abs(mean_sr - 0.9980) < 5e-4, f"Stochastic rounding mean drift: {mean_sr:.6f} vs 0.9980"

    # 2. Verify bf16 checkpoint round-trip preserves fp32 absmax and bit-exact next step
    w1 = nn.Parameter(torch.randn(128, 128, device=device).to(torch.bfloat16))
    w2 = nn.Parameter(w1.detach().clone())
    o1 = PureTorchAdamW8bit([w1], lr=1e-2, weight_decay=1e-2)
    g_step1 = torch.randn(128, 128, device=device).to(torch.bfloat16)
    g_step2 = torch.randn(128, 128, device=device).to(torch.bfloat16)
    w1.grad = g_step1.clone()
    o1.step()

    sd_cpu = {
        "param_groups": o1.state_dict()["param_groups"],
        "state": {
            k: {sk: (sv.cpu() if isinstance(sv, torch.Tensor) else sv) for sk, sv in v.items()}
            for k, v in o1.state_dict()["state"].items()
        },
    }
    w2.data.copy_(w1.data)
    o2 = PureTorchAdamW8bit([w2], lr=1e-2, weight_decay=1e-2)
    o2.load_state_dict(sd_cpu)
    assert o2.state[w2]["exp_avg_absmax"].dtype == torch.float32
    assert o2.state[w2]["exp_avg_sq_absmax"].dtype == torch.float32
    assert o2.state[w2]["exp_avg_q"].dtype == torch.uint8

    w1.grad = g_step2.clone()
    w2.grad = g_step2.clone()
    o1.step()
    o2.step()
    assert torch.equal(w1.data, w2.data), "Checkpoint reload broke bit-exact bf16 continuation"


def _test_memory_and_speed(device: torch.device) -> None:
    # 12.59M-param Conformer-scale parameter bank (bf16 on CUDA, fp32 on CPU)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    shapes = [(2048, 1024)] * 4 + [(1024, 1024)] * 4 + [(1024,)] * 8
    params_8b = [nn.Parameter(torch.randn(s, device=device, dtype=dtype)) for s in shapes]
    grads = [torch.randn(s, device=device, dtype=dtype) * 0.01 for s in shapes]
    opt_8b = PureTorchAdamW8bit(params_8b, lr=1e-3, block_size=256, min_8bit_size=4096, chunk_blocks=2048)

    for p, g in zip(params_8b, grads):
        p.grad = g
    opt_8b.step()
    stats = opt_8b.memory_stats()
    assert stats["compression_ratio"] > 3.7, f"Expected >3.7x compression, got {stats['compression_ratio']:.2f}x"

    peak_transient_mb = 0.0
    if device.type == "cuda":
        torch.cuda.synchronize()
        base_alloc = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        opt_8b.step()
        torch.cuda.synchronize()
        peak_transient_mb = (torch.cuda.max_memory_allocated() - base_alloc) / (1024 ** 2)
        assert peak_transient_mb < 64.0, f"Transient VRAM spike too high: {peak_transient_mb:.1f} MiB"

    iters = 5 if device.type == "cuda" else 2
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        opt_8b.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_8b = (time.perf_counter() - t0) * 1000.0 / iters

    params_fp32 = [nn.Parameter(p.detach().clone()) for p in params_8b]
    opt_fp32 = torch.optim.AdamW(params_fp32, lr=1e-3)
    for p, g in zip(params_fp32, grads):
        p.grad = g
    opt_fp32.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    for _ in range(iters):
        opt_fp32.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_fp32 = (time.perf_counter() - t1) * 1000.0 / iters

    proj_fp32_gb = 227.0e6 * 8.0 / 1e9
    proj_8bit_gb = 227.0e6 * (2.0 + 8.0 / 256.0) / 1e9
    print(
        f"[{device.type.upper()}] State: {stats['state_bytes'] / 1e6:.2f} MB vs "
        f"{stats['fp32_adamw_baseline_bytes'] / 1e6:.2f} MB ({stats['compression_ratio']:.2f}x) | "
        f"227M projected: {proj_fp32_gb:.2f} GB -> {proj_8bit_gb:.2f} GB"
    )
    print(
        f"[{device.type.upper()}] Step time ({stats['total_params'] / 1e6:.2f}M params): "
        f"8-bit={ms_8b:.2f} ms vs AdamW={ms_fp32:.2f} ms"
        + (f" | step() peak transient={peak_transient_mb:.1f} MiB" if device.type == "cuda" else "")
    )
