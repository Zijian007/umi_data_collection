"""Batched GPU DIS dense optical flow, GPU Shi-Tomasi corner seeding, and GPU Hamming top-2.

Adapted from specialist da29719 (Copyright (c) 2026 Hybrid Robotics, MIT License;
see NOTICE.md and LICENSE.specialist). Torch and Triton are imported lazily inside
functions/classes so CPU-only environments never require GPU packages at import time.
"""

from __future__ import annotations

import math
import threading
from typing import Any

import numpy as np

EPS = 1e-3

_COMPILE_LOCK = threading.Lock()
_POPCOUNT_LUT_CACHE: dict[Any, Any] = {}
_SOBEL_KERNEL_CACHE: dict[Any, tuple[Any, Any]] = {}
_FSCHED_CACHE: dict[tuple[Any, int, int], dict[str, tuple[Any, tuple[tuple[int, int], ...]]]] = {}
_FSCHED_LOCK = threading.Lock()
_DEVICE_GRAPH_LOCKS: dict[Any, threading.Lock] = {}
_DEVICE_LOCK_GUARD = threading.Lock()


def _device_graph_lock(device: Any) -> threading.Lock:
    with _DEVICE_LOCK_GUARD:
        lock = _DEVICE_GRAPH_LOCKS.get(device)
        if lock is None:
            lock = threading.Lock()
            _DEVICE_GRAPH_LOCKS[device] = lock
        return lock


def _build_wavefront_schedule(
    hs: int, ws: int, nstripes: int = 8
) -> dict[str, tuple[np.ndarray, tuple[tuple[int, int], ...]]]:
    """Per pass, pack all anti-diagonal patch groups into one contiguous (5, P) int32 table."""
    stripe_sz = int(math.ceil(hs / float(nstripes)))
    iss = np.arange(hs)
    stripe = iss // stripe_sz
    local = iss - stripe * stripe_sz
    stripe_top = stripe * stripe_sz
    stripe_bot = np.minimum((stripe + 1) * stripe_sz, hs)

    is_grid = np.repeat(iss, ws)
    js_grid = np.tile(np.arange(ws), hs)
    local_grid = np.repeat(local, ws)
    s_top = np.repeat(stripe_top, ws)
    s_bot = np.repeat(stripe_bot, ws)
    p_count = hs * ws
    p_index = np.arange(p_count)

    def group(keys: np.ndarray) -> list[np.ndarray]:
        order = np.argsort(keys, kind='stable')
        ks = keys[order]
        bounds = np.where(np.diff(ks) != 0)[0] + 1
        return [order[s:e] for s, e in zip([0, *bounds.tolist()], [*bounds.tolist(), len(order)])]

    key_fwd = local_grid + js_grid
    left_ok = js_grid > 0
    up_ok = is_grid > s_top
    left_idx = np.where(left_ok, p_index - 1, 0)
    up_idx = np.where(up_ok, p_index - ws, 0)
    fwd_groups = group(key_fwd)

    rows_below = (s_bot - 1) - is_grid
    cols_right = (ws - 1) - js_grid
    key_bwd = rows_below + cols_right
    right_ok = js_grid < (ws - 1)
    down_ok = is_grid < (s_bot - 1)
    right_idx = np.where(right_ok, p_index + 1, 0)
    down_idx = np.where(down_ok, p_index + ws, 0)
    bwd_groups = group(key_bwd)

    def pack(groups: list[np.ndarray], n_a: np.ndarray, m_a: np.ndarray, n_b: np.ndarray, m_b: np.ndarray):
        cat_idx = np.concatenate(groups, axis=0).astype(np.int32, copy=False)
        packed = np.stack(
            [
                cat_idx,
                n_a[cat_idx].astype(np.int32, copy=False),
                m_a[cat_idx].astype(np.int32, copy=False),
                n_b[cat_idx].astype(np.int32, copy=False),
                m_b[cat_idx].astype(np.int32, copy=False),
            ],
            axis=0,
        )
        spans: list[tuple[int, int]] = []
        cursor = 0
        for grp in groups:
            length = int(len(grp))
            spans.append((cursor, length))
            cursor += length
        return np.ascontiguousarray(packed), tuple(spans)

    return {
        'fwd': pack(fwd_groups, left_idx, left_ok, up_idx, up_ok),
        'bwd': pack(bwd_groups, right_idx, right_ok, down_idx, down_ok),
    }


def _vr_setup_impl(
    Ix, Iy, Iz, Ixx, Ixy, Iyy, Ixz, Iyz, dWu, dWv, Wu2, Wv2,
    Wu_r, Wu_l, Wu_d, Wu_u, Wv_r, Wv_l, Wv_d, Wv_u,
    zeta2: float, eps2: float, gamma2: float, delta2: float, alpha2: float,
):
    import torch
    import torch.nn.functional as F

    dn = Ix * Ix + Iy * Iy + zeta2
    Ik1z = Iz + Ix * dWu + Iy * dWv
    wc = (delta2 / torch.sqrt(Ik1z * Ik1z / dn + eps2)) / dn
    a11 = wc * Ix * Ix + zeta2
    a12 = wc * Ix * Iy
    a22 = wc * Iy * Iy + zeta2
    b1 = -wc * Iz * Ix
    b2 = -wc * Iz * Iy
    dn1 = Ixx * Ixx + Ixy * Ixy + zeta2
    dn2 = Iyy * Iyy + Ixy * Ixy + zeta2
    Ik1zx = Ixz + Ixx * dWu + Ixy * dWv
    Ik1zy = Iyz + Ixy * dWu + Iyy * dWv
    wg = gamma2 / torch.sqrt(Ik1zx * Ik1zx / dn1 + Ik1zy * Ik1zy / dn2 + eps2)
    a11 = a11 + wg * (Ixx * Ixx / dn1 + Ixy * Ixy / dn2)
    a12 = a12 + wg * (Ixx * Ixy / dn1 + Ixy * Iyy / dn2)
    a22 = a22 + wg * (Ixy * Ixy / dn1 + Iyy * Iyy / dn2)
    b1 = b1 - wg * (Ixx * Ixz / dn1 + Ixy * Iyz / dn2)
    b2 = b2 - wg * (Ixy * Ixz / dn1 + Iyy * Iyz / dn2)
    cu = Wu2 + dWu
    cv = Wv2 + dWv
    ux = F.pad(cu[..., 1:], (0, 1)) - cu
    ux[..., -1] = 0
    uy = F.pad(cu[..., 1:, :], (0, 0, 0, 1)) - cu
    uy[..., -1, :] = 0
    vx = F.pad(cv[..., 1:], (0, 1)) - cv
    vx[..., -1] = 0
    vy = F.pad(cv[..., 1:, :], (0, 0, 0, 1)) - cv
    vy[..., -1, :] = 0
    weight = alpha2 / torch.sqrt(ux * ux + vx * vx + uy * uy + vy * vy + eps2)
    wR = weight.clone()
    wR[..., -1] = 0
    wB = weight.clone()
    wB[..., -1, :] = 0
    wL = F.pad(wR[..., :-1], (1, 0))
    wT = F.pad(wB[..., :-1, :], (0, 0, 1, 0))
    s = wR + wL + wB + wT
    A11 = a11 + s
    A22 = a22 + s
    Lu = wR * (Wu_r - Wu2) + wL * (Wu_l - Wu2) + wB * (Wu_d - Wu2) + wT * (Wu_u - Wu2)
    Lv = wR * (Wv_r - Wv2) + wL * (Wv_l - Wv2) + wB * (Wv_d - Wv2) + wT * (Wv_u - Wv2)
    B1 = b1 + Lu
    B2 = b2 + Lv
    return a12, A11, A22, B1, B2, wL, wR, wT, wB


def _vr_sor_impl(dWu, dWv, wL, wR, wT, wB, a12, A11, A22, B1, B2, color, omega: float):
    import torch
    import torch.nn.functional as F

    sU = (
        wL * F.pad(dWu[..., :-1], (1, 0))
        + wR * F.pad(dWu[..., 1:], (0, 1))
        + wT * F.pad(dWu[..., :-1, :], (0, 0, 1, 0))
        + wB * F.pad(dWu[..., 1:, :], (0, 0, 0, 1))
    )
    sV = (
        wL * F.pad(dWv[..., :-1], (1, 0))
        + wR * F.pad(dWv[..., 1:], (0, 1))
        + wT * F.pad(dWv[..., :-1, :], (0, 0, 1, 0))
        + wB * F.pad(dWv[..., 1:, :], (0, 0, 0, 1))
    )
    du_new = dWu + omega * ((sU + B1 - dWv * a12) / A11 - dWu)
    dWu = torch.where(color, du_new, dWu)
    dv_new = dWv + omega * ((sV + B2 - dWu * a12) / A22 - dWv)
    dWv = torch.where(color, dv_new, dWv)
    return dWu, dWv


_TRITON_DIAG_KERNEL: Any = None
_TRITON_SOR_KERNEL: Any = None


def _get_triton_sor_kernel():
    global _TRITON_SOR_KERNEL
    if _TRITON_SOR_KERNEL is not None:
        return _TRITON_SOR_KERNEL
    with _COMPILE_LOCK:
        if _TRITON_SOR_KERNEL is not None:
            return _TRITON_SOR_KERNEL
        try:
            import triton
            import triton.language as tl

            @triton.jit
            def _vr_sor_color_kernel(
                dWu_ptr, dWv_ptr,
                wL_ptr, wR_ptr, wT_ptr, wB_ptr,
                a12_ptr, A11_ptr, A22_ptr, B1_ptr, B2_ptr,
                hw, h, w, parity, omega,
                BLOCK: tl.constexpr,
            ):
                pid_pix = tl.program_id(0)
                pid_b = tl.program_id(1)
                offs = pid_pix * BLOCK + tl.arange(0, BLOCK)
                in_bounds = offs < hw
                r = offs // w
                c = offs - r * w
                active = in_bounds & (((r + c) & 1) == parity)

                base_b = pid_b.to(tl.int64) * hw
                idx = base_b + offs.to(tl.int64)

                c_l = tl.maximum(c - 1, 0)
                c_r = tl.minimum(c + 1, w - 1)
                r_u = tl.maximum(r - 1, 0)
                r_d = tl.minimum(r + 1, h - 1)

                idx_l = base_b + (r * w + c_l).to(tl.int64)
                idx_r = base_b + (r * w + c_r).to(tl.int64)
                idx_u = base_b + (r_u * w + c).to(tl.int64)
                idx_d = base_b + (r_d * w + c).to(tl.int64)

                wL = tl.load(wL_ptr + idx, mask=active, other=0.0)
                wR = tl.load(wR_ptr + idx, mask=active, other=0.0)
                wT = tl.load(wT_ptr + idx, mask=active, other=0.0)
                wB = tl.load(wB_ptr + idx, mask=active, other=0.0)

                du_c = tl.load(dWu_ptr + idx, mask=active, other=0.0)
                dv_c = tl.load(dWv_ptr + idx, mask=active, other=0.0)

                du_l = tl.load(dWu_ptr + idx_l, mask=active, other=0.0)
                du_r = tl.load(dWu_ptr + idx_r, mask=active, other=0.0)
                du_u = tl.load(dWu_ptr + idx_u, mask=active, other=0.0)
                du_d = tl.load(dWu_ptr + idx_d, mask=active, other=0.0)

                dv_l = tl.load(dWv_ptr + idx_l, mask=active, other=0.0)
                dv_r = tl.load(dWv_ptr + idx_r, mask=active, other=0.0)
                dv_u = tl.load(dWv_ptr + idx_u, mask=active, other=0.0)
                dv_d = tl.load(dWv_ptr + idx_d, mask=active, other=0.0)

                a12 = tl.load(a12_ptr + idx, mask=active, other=0.0)
                A11 = tl.load(A11_ptr + idx, mask=active, other=1.0)
                A22 = tl.load(A22_ptr + idx, mask=active, other=1.0)
                B1 = tl.load(B1_ptr + idx, mask=active, other=0.0)
                B2 = tl.load(B2_ptr + idx, mask=active, other=0.0)

                sU = wL * du_l + wR * du_r + wT * du_u + wB * du_d
                sV = wL * dv_l + wR * dv_r + wT * dv_u + wB * dv_d
                du_new = du_c + omega * ((sU + B1 - dv_c * a12) / A11 - du_c)
                dv_new = dv_c + omega * ((sV + B2 - du_new * a12) / A22 - dv_c)

                tl.store(dWu_ptr + idx, du_new, mask=active)
                tl.store(dWv_ptr + idx, dv_new, mask=active)

            _TRITON_SOR_KERNEL = _vr_sor_color_kernel
        except (ImportError, OSError, RuntimeError):
            _TRITON_SOR_KERNEL = False
        return _TRITON_SOR_KERNEL


def _get_triton_diag_kernel():
    global _TRITON_DIAG_KERNEL
    if _TRITON_DIAG_KERNEL is not None:
        return _TRITON_DIAG_KERNEL
    with _COMPILE_LOCK:
        if _TRITON_DIAG_KERNEL is not None:
            return _TRITON_DIAG_KERNEL
        try:
            import triton
            import triton.language as tl

            @triton.jit
            def _patch_sums(
                cx, cy, Itl, Jtl, I1_ptr, I1base, We, roff, coff,
                I0p, I0xp, I0yp, bsz, i_low, i_high, j_low, j_high,
            ):
                i_I1 = tl.minimum(tl.maximum(Itl + cy + bsz, i_low), i_high)
                j_I1 = tl.minimum(tl.maximum(Jtl + cx + bsz, j_low), j_high)
                bi = tl.floor(i_I1)
                bj = tl.floor(j_I1)
                di = i_I1 - bi
                dj = j_I1 - bj
                bi_i = bi.to(tl.int64)
                bj_i = bj.to(tl.int64)
                w00 = (1.0 - di) * (1.0 - dj)
                w01 = (1.0 - di) * dj
                w10 = di * (1.0 - dj)
                w11 = di * dj
                base = I1base + bi_i * We + bj_i
                off = roff * We + coff
                A = tl.load(I1_ptr + base + off)
                Bt = tl.load(I1_ptr + base + off + 1)
                C = tl.load(I1_ptr + base + off + We)
                D = tl.load(I1_ptr + base + off + We + 1)
                I1p = w00 * A + w01 * Bt + w10 * C + w11 * D
                diff = I1p - I0p
                sd = tl.sum(diff)
                sdsq = tl.sum(diff * diff)
                six = tl.sum(diff * I0xp)
                siy = tl.sum(diff * I0yp)
                return sd, sdsq, six, siy

            @triton.jit
            def _diag_kernel(
                Sx_ptr, Sy_ptr,
                idx_ptr, nA_ptr, mA_ptr, nB_ptr, mB_ptr,
                grp_off,
                Itl_ptr, Jtl_ptr,
                I0_ptr, I0x_ptr, I0y_ptr,
                I1_ptr,
                iH11_ptr, iH12_ptr, iH22_ptr, xgs_ptr, ygs_ptr,
                P, hw, HeWe, w, We,
                bsz, n, ps_f, i_low, i_high, j_low, j_high,
                num_inner: tl.constexpr, BLOCK: tl.constexpr,
            ):
                pk = grp_off + tl.program_id(0)
                pb = tl.program_id(1)
                p = tl.load(idx_ptr + pk)
                p64 = p.to(tl.int64)
                pb64 = pb.to(tl.int64)
                bp = pb64 * P + p64

                Itl = tl.load(Itl_ptr + p)
                Jtl = tl.load(Jtl_ptr + p)

                rows = tl.arange(0, BLOCK)
                cols = tl.arange(0, BLOCK)
                roff = rows[:, None].to(tl.int64)
                coff = cols[None, :].to(tl.int64)

                Itl_i = Itl.to(tl.int64)
                Jtl_i = Jtl.to(tl.int64)
                I0base = pb64 * hw + Itl_i * w + Jtl_i
                poff = roff * w + coff
                I0p = tl.load(I0_ptr + I0base + poff)
                I0xp = tl.load(I0x_ptr + I0base + poff)
                I0yp = tl.load(I0y_ptr + I0base + poff)

                iH11 = tl.load(iH11_ptr + bp)
                iH12 = tl.load(iH12_ptr + bp)
                iH22 = tl.load(iH22_ptr + bp)
                xg = tl.load(xgs_ptr + bp)
                yg = tl.load(ygs_ptr + bp)

                I1base = pb64 * HeWe

                bx = tl.load(Sx_ptr + bp)
                by = tl.load(Sy_ptr + bp)
                sd, sdsq, six, siy = _patch_sums(
                    bx, by, Itl, Jtl, I1_ptr, I1base, We, roff, coff,
                    I0p, I0xp, I0yp, bsz, i_low, i_high, j_low, j_high,
                )
                best = sdsq - sd * sd / n

                nA = tl.load(nA_ptr + pk)
                mA = tl.load(mA_ptr + pk)
                bpA = pb64 * P + nA.to(tl.int64)
                ax = tl.load(Sx_ptr + bpA)
                ay = tl.load(Sy_ptr + bpA)
                sd, sdsq, six, siy = _patch_sums(
                    ax, ay, Itl, Jtl, I1_ptr, I1base, We, roff, coff,
                    I0p, I0xp, I0yp, bsz, i_low, i_high, j_low, j_high,
                )
                assd = sdsq - sd * sd / n
                takeA = (mA != 0) & (assd < best)
                bx = tl.where(takeA, ax, bx)
                by = tl.where(takeA, ay, by)
                best = tl.where(takeA, assd, best)

                nB = tl.load(nB_ptr + pk)
                mB = tl.load(mB_ptr + pk)
                bpB = pb64 * P + nB.to(tl.int64)
                cx0 = tl.load(Sx_ptr + bpB)
                cy0 = tl.load(Sy_ptr + bpB)
                sd, sdsq, six, siy = _patch_sums(
                    cx0, cy0, Itl, Jtl, I1_ptr, I1base, We, roff, coff,
                    I0p, I0xp, I0yp, bsz, i_low, i_high, j_low, j_high,
                )
                cssd = sdsq - sd * sd / n
                takeB = (mB != 0) & (cssd < best)
                bx = tl.where(takeB, cx0, bx)
                by = tl.where(takeB, cy0, by)

                cx = bx
                cy = by
                prev = 1e10
                active = 1.0
                for _i in tl.static_range(num_inner):
                    sd, sdsq, six, siy = _patch_sums(
                        cx, cy, Itl, Jtl, I1_ptr, I1base, We, roff, coff,
                        I0p, I0xp, I0yp, bsz, i_low, i_high, j_low, j_high,
                    )
                    dUx = six - sd * xg / n
                    dUy = siy - sd * yg / n
                    SSD = sdsq - sd * sd / n
                    dx = iH11 * dUx + iH12 * dUy
                    dy = iH12 * dUx + iH22 * dUy
                    act = active > 0.5
                    cx = tl.where(act, cx - dx, cx)
                    cy = tl.where(act, cy - dy, cy)
                    broke = act & (SSD >= prev)
                    active = tl.where(broke, 0.0, active)
                    prev = tl.where(active > 0.5, SSD, prev)

                moved = tl.sqrt((cx - bx) * (cx - bx) + (cy - by) * (cy - by))
                acc = moved <= ps_f
                ox = tl.where(acc, cx, bx)
                oy = tl.where(acc, cy, by)
                tl.store(Sx_ptr + bp, ox)
                tl.store(Sy_ptr + bp, oy)

            _TRITON_DIAG_KERNEL = _diag_kernel
        except (ImportError, OSError, RuntimeError):
            _TRITON_DIAG_KERNEL = False
        return _TRITON_DIAG_KERNEL


class BatchedDisFlowEngine:
    """Batched GPU DIS optical flow engine (MEDIUM preset + variational refinement)."""

    def __init__(self, device: Any, *, vr_iter: int = 5):
        import torch

        self.finest_scale = 1
        self.ps = 8
        self.pstr = 3
        self.gd_iter = 25
        self.vr_iter = vr_iter
        self.alpha = 20.0
        self.delta = 5.0
        self.gamma = 10.0
        self.sor_iter = 5
        self.omega = 1.6
        self.zeta = 0.1
        self.veps = 1e-3
        self.bsz = 16
        self.num_iter = 2
        self.device = torch.device(device)
        self._graph_cache: dict[tuple[int, int, int], tuple[Any, Any, Any, Any]] = {}

        with torch.cuda.device(self.device):
            kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=self.device)
            self.sobelx = kx.view(1, 1, 3, 3)
            self.sobely = kx.t().contiguous().view(1, 1, 3, 3)
            self.ones_ps = torch.ones(1, 1, self.ps, self.ps, device=self.device)

    def _coarsest_scale(self, h: int, w: int) -> int:
        a = int(math.log(max(h, w) / (4.0 * self.ps)) / math.log(2.0) + 0.5)
        b = int(math.log(min(h, w) / self.ps) / math.log(2.0))
        return max(self.finest_scale, min(a, b))

    @staticmethod
    def _area_half(img):
        import torch
        import torch.nn.functional as F

        out = F.avg_pool2d(img, 2, 2)
        return torch.floor(out + 0.5).clamp_(0, 255)

    def _spatial_gradient(self, img):
        import torch
        import torch.nn.functional as F

        p = F.pad(img, (1, 1, 1, 1), mode='reflect')
        gx = F.conv2d(p, self.sobelx)
        gy = F.conv2d(p, self.sobely)
        return torch.round(gx), torch.round(gy)

    def _build_pyramid(self, i0, i1, cs: int):
        fs = self.finest_scale
        i0s, i1s = {}, {}
        cur0, cur1 = i0, i1
        for _ in range(fs):
            cur0 = self._area_half(cur0)
            cur1 = self._area_half(cur1)
        i0s[fs], i1s[fs] = cur0, cur1
        for idx in range(fs + 1, cs + 1):
            cur0 = self._area_half(cur0)
            cur1 = self._area_half(cur1)
            i0s[idx], i1s[idx] = cur0, cur1
        return i0s, i1s

    def _structure_tensor(self, i0x, i0y, hs: int, ws: int):
        import torch.nn.functional as F

        def boxsum(x):
            return F.conv2d(x, self.ones_ps, stride=self.pstr)[:, 0]

        sxx = boxsum(i0x * i0x)
        syy = boxsum(i0y * i0y)
        sxy = boxsum(i0x * i0y)
        sx = boxsum(i0x)
        sy = boxsum(i0y)
        return sxx[:, :hs, :ws], syy[:, :hs, :ws], sxy[:, :hs, :ws], sx[:, :hs, :ws], sy[:, :hs, :ws]

    def _fschedule(self, hs: int, ws: int):
        import torch

        key = (self.device, hs, ws)
        sch = _FSCHED_CACHE.get(key)
        if sch is not None:
            return sch
        with _FSCHED_LOCK:
            sch = _FSCHED_CACHE.get(key)
            if sch is not None:
                return sch
            raw = _build_wavefront_schedule(hs, ws, nstripes=8)
            out = {
                pas: (
                    torch.as_tensor(raw[pas][0], dtype=torch.int32, device=self.device).contiguous(),
                    raw[pas][1],
                )
                for pas in ('fwd', 'bwd')
            }
            _FSCHED_CACHE[key] = out
            return out

    def _inverse_search(self, i0, i1ext, i0x, i0y, ux, uy):
        import torch

        ps, pstr, bsz = self.ps, self.pstr, self.bsz
        dev = self.device
        batch_size = i0.shape[0]
        h, w = i0.shape[-2:]
        he, we = i1ext.shape[-2:]
        hs = 1 + (h - ps) // pstr
        ws = 1 + (w - ps) // pstr
        psz2 = ps // 2
        p_count = hs * ws
        n = float(ps * ps)

        iis = torch.arange(hs, device=dev) * pstr
        jjs = torch.arange(ws, device=dev) * pstr
        i_tl = iis.view(hs, 1).expand(hs, ws).reshape(p_count).float().contiguous()
        j_tl = jjs.view(1, ws).expand(hs, ws).reshape(p_count).float().contiguous()

        sxx, syy, sxy, sxg, syg = self._structure_tensor(i0x, i0y, hs, ws)
        sxx = sxx.reshape(batch_size, p_count)
        syy = syy.reshape(batch_size, p_count)
        sxy = sxy.reshape(batch_size, p_count)
        xgs = sxg.reshape(batch_size, p_count).contiguous()
        ygs = syg.reshape(batch_size, p_count).contiguous()
        det_h = sxx * syy - sxy * sxy
        det_h = torch.where(det_h.abs() < EPS, torch.full_like(det_h, EPS), det_h)
        invh11 = (syy / det_h).contiguous()
        invh12 = (-sxy / det_h).contiguous()
        invh22 = (sxx / det_h).contiguous()

        cen_i = (iis + psz2).view(hs, 1).expand(hs, ws).reshape(p_count)
        cen_j = (jjs + psz2).view(1, ws).expand(hs, ws).reshape(p_count)
        sx = ux[:, 0][:, cen_i, cen_j].clone().contiguous()
        sy = uy[:, 0][:, cen_i, cen_j].clone().contiguous()

        kernel = _get_triton_diag_kernel()
        if kernel:
            i0flat = i0.reshape(batch_size, h * w).contiguous()
            i0xflat = i0x.reshape(batch_size, h * w).contiguous()
            i0yflat = i0y.reshape(batch_size, h * w).contiguous()
            i1flat = i1ext.reshape(batch_size, he * we).contiguous()
            i_low = float(bsz - ps + 1)
            i_high = float(bsz + h - 1)
            j_low = float(bsz - ps + 1)
            j_high = float(bsz + w - 1)
            num_inner = int(math.floor(self.gd_iter / float(self.num_iter)))
            sched = self._fschedule(hs, ws)
            hw = h * w
            hewe = he * we
            bsz_f = float(bsz)
            ps_f = float(ps)

            for pas in ('fwd', 'bwd'):
                packed, spans = sched[pas]
                idx_t, na_t, ma_t, nb_t, mb_t = packed[0], packed[1], packed[2], packed[3], packed[4]
                for grp_off, k_len in spans:
                    kernel[(k_len, batch_size)](
                        sx, sy,
                        idx_t, na_t, ma_t, nb_t, mb_t,
                        grp_off,
                        i_tl, j_tl,
                        i0flat, i0xflat, i0yflat, i1flat,
                        invh11, invh12, invh22, xgs, ygs,
                        p_count, hw, hewe, w, we,
                        bsz_f, n, ps_f, i_low, i_high, j_low, j_high,
                        num_inner=num_inner, BLOCK=ps,
                        num_warps=2,
                    )
            return sx.view(batch_size, hs, ws), sy.view(batch_size, hs, ws)

        # Pure-PyTorch vectorized fallback if Triton JIT is unavailable
        roff = torch.arange(ps, device=dev).view(1, 1, ps, 1)
        coff = torch.arange(ps, device=dev).view(1, 1, 1, ps)
        i0_patches = i0[:, 0].unfold(1, ps, pstr).unfold(2, ps, pstr).reshape(batch_size, p_count, ps, ps)
        i0x_patches = i0x[:, 0].unfold(1, ps, pstr).unfold(2, ps, pstr).reshape(batch_size, p_count, ps, ps)
        i0y_patches = i0y[:, 0].unfold(1, ps, pstr).unfold(2, ps, pstr).reshape(batch_size, p_count, ps, ps)
        i1flat = i1ext[:, 0].reshape(batch_size, he * we)
        i_low = float(bsz - ps + 1)
        i_high = float(bsz + h - 1)
        j_low = float(bsz - ps + 1)
        j_high = float(bsz + w - 1)
        cx, cy = sx.clone(), sy.clone()
        for _ in range(12):
            ii = (i_tl.view(1, p_count) + cy + bsz).clamp(i_low, i_high)
            jj = (j_tl.view(1, p_count) + cx + bsz).clamp(j_low, j_high)
            bi = torch.floor(ii)
            bj = torch.floor(jj)
            di = (ii - bi).unsqueeze(-1).unsqueeze(-1)
            dj = (jj - bj).unsqueeze(-1).unsqueeze(-1)
            base = (bi.long().unsqueeze(-1).unsqueeze(-1) + roff) * we + (bj.long().unsqueeze(-1).unsqueeze(-1) + coff)
            flat_idx = base.reshape(batch_size, -1)
            a = torch.gather(i1flat, 1, flat_idx).view(batch_size, p_count, ps, ps)
            b = torch.gather(i1flat, 1, flat_idx + 1).view(batch_size, p_count, ps, ps)
            c = torch.gather(i1flat, 1, flat_idx + we).view(batch_size, p_count, ps, ps)
            d = torch.gather(i1flat, 1, flat_idx + we + 1).view(batch_size, p_count, ps, ps)
            i1p = (1 - di) * (1 - dj) * a + (1 - di) * dj * b + di * (1 - dj) * c + di * dj * d
            diff = i1p - i0_patches
            sd = diff.sum(dim=(-2, -1))
            six = (diff * i0x_patches).sum(dim=(-2, -1))
            siy = (diff * i0y_patches).sum(dim=(-2, -1))
            dux = six - sd * xgs / n
            duy = siy - sd * ygs / n
            cx = cx - (invh11 * dux + invh12 * duy)
            cy = cy - (invh12 * dux + invh22 * duy)
        moved = torch.hypot(cx - sx, cy - sy) <= float(ps)
        sx = torch.where(moved, cx, sx)
        sy = torch.where(moved, cy, sy)
        return sx.view(batch_size, hs, ws), sy.view(batch_size, hs, ws)

    def _densify(self, sx, sy, i0, i1):
        import torch

        ps, pstr = self.ps, self.pstr
        batch_size = i0.shape[0]
        h, w = i0.shape[-2:]
        hs, ws = sx.shape[-2:]
        dev = self.device
        i0f = i0[:, 0]
        i1f = i1[:, 0]
        i1flat = i1f.reshape(batch_size, h * w)
        ii = torch.arange(h, device=dev)
        jj = torch.arange(w, device=dev)
        end_is = torch.clamp(ii // pstr, max=hs - 1)
        start_is = torch.clamp(torch.clamp((ii - ps) // pstr + 1, min=0), max=end_is)
        end_js = torch.clamp(jj // pstr, max=ws - 1)
        start_js = torch.clamp(torch.clamp((jj - ps) // pstr + 1, min=0), max=end_js)
        i_coord = ii.view(h, 1).float()
        j_coord = jj.view(1, w).float()
        sum_ux = torch.zeros(batch_size, h, w, device=dev)
        sum_uy = torch.zeros(batch_size, h, w, device=dev)
        sum_c = torch.zeros(batch_size, h, w, device=dev)
        wm1 = float(w - 1) - EPS
        hm1 = float(h - 1) - EPS
        for di_s in range(3):
            is_row = end_is - di_s
            vi = is_row >= start_is
            is_c = is_row.clamp(0, hs - 1)
            for dj_s in range(3):
                js_col = end_js - dj_s
                vj = js_col >= start_js
                js_c = js_col.clamp(0, ws - 1)
                valid = vi.view(1, h, 1) & vj.view(1, 1, w)
                u = sx[:, is_c.view(h, 1).expand(h, w), js_c.view(1, w).expand(h, w)]
                v = sy[:, is_c.view(h, 1).expand(h, w), js_c.view(1, w).expand(h, w)]
                jm = torch.clamp(j_coord + u, 0.0, wm1)
                im = torch.clamp(i_coord + v, 0.0, hm1)
                jl = torch.floor(jm)
                il = torch.floor(im)
                dj_ = jm - jl
                di_ = im - il
                jl_l = jl.long()
                il_l = il.long()
                ju_l = jl_l + 1
                iu_l = il_l + 1
                ill = torch.gather(i1flat, 1, (il_l * w + jl_l).reshape(batch_size, -1)).view(batch_size, h, w)
                ilu = torch.gather(i1flat, 1, (il_l * w + ju_l).reshape(batch_size, -1)).view(batch_size, h, w)
                iul = torch.gather(i1flat, 1, (iu_l * w + jl_l).reshape(batch_size, -1)).view(batch_size, h, w)
                iuu = torch.gather(i1flat, 1, (iu_l * w + ju_l).reshape(batch_size, -1)).view(batch_size, h, w)
                sampled = (
                    dj_ * di_ * iuu
                    + (1 - dj_) * di_ * iul
                    + dj_ * (1 - di_) * ilu
                    + (1 - dj_) * (1 - di_) * ill
                )
                diff = sampled - i0f
                coef = torch.where(valid, 1.0 / torch.clamp(diff.abs(), min=1.0), torch.zeros_like(diff))
                sum_ux += coef * u
                sum_uy += coef * v
                sum_c += coef
        ux = sum_ux / sum_c.clamp_min(1e-12)
        uy = sum_uy / sum_c.clamp_min(1e-12)
        return ux.view(batch_size, 1, h, w), uy.view(batch_size, 1, h, w)

    @staticmethod
    def _sample_replicate(img, iy, ix):
        import torch

        batch_size, _, h, w = img.shape
        iflat = img[:, 0].reshape(batch_size, h * w)
        x0 = torch.floor(ix)
        y0 = torch.floor(iy)
        dx = ix - x0
        dy = iy - y0
        x0l = x0.long()
        y0l = y0.long()
        x0c = x0l.clamp(0, w - 1)
        x1c = (x0l + 1).clamp(0, w - 1)
        y0c = y0l.clamp(0, h - 1)
        y1c = (y0l + 1).clamp(0, h - 1)
        ia = torch.gather(iflat, 1, (y0c * w + x0c).reshape(batch_size, -1)).view(batch_size, h, w)
        ib = torch.gather(iflat, 1, (y0c * w + x1c).reshape(batch_size, -1)).view(batch_size, h, w)
        ic = torch.gather(iflat, 1, (y1c * w + x0c).reshape(batch_size, -1)).view(batch_size, h, w)
        id_ = torch.gather(iflat, 1, (y1c * w + x1c).reshape(batch_size, -1)).view(batch_size, h, w)
        return (1 - dy) * (1 - dx) * ia + (1 - dy) * dx * ib + dy * (1 - dx) * ic + dy * dx * id_

    @staticmethod
    def _sobel1_x(img):
        import torch.nn.functional as F

        p = F.pad(img, (1, 1, 0, 0), mode='replicate')
        return p[..., :, 2:] - p[..., :, :-2]

    @staticmethod
    def _sobel1_y(img):
        import torch.nn.functional as F

        p = F.pad(img, (0, 0, 1, 1), mode='replicate')
        return p[..., 2:, :] - p[..., :-2, :]

    def _variational(self, i0, i1, wu, wv):
        if self.vr_iter <= 0:
            return wu, wv
        import torch
        import torch.nn.functional as F

        dev = self.device
        batch_size = i0.shape[0]
        h, w = i0.shape[-2:]
        zeta2 = self.zeta ** 2
        eps2 = self.veps ** 2
        gamma2 = self.gamma / 2.0
        delta2 = self.delta / 2.0
        alpha2 = self.alpha / 2.0

        i0f = i0[:, 0]
        yy = torch.arange(h, device=dev).view(1, h, 1).float()
        xx = torch.arange(w, device=dev).view(1, 1, w).float()
        warped = self._sample_replicate(i1, yy + wv[:, 0], xx + wu[:, 0])
        avg4 = (0.5 * i0f + 0.5 * warped).view(batch_size, 1, h, w)
        iz4 = (warped - i0f).view(batch_size, 1, h, w)
        ix = self._sobel1_x(avg4)
        iy = self._sobel1_y(avg4)
        ixz = self._sobel1_x(iz4)
        iyz = self._sobel1_y(iz4)
        ixx = self._sobel1_x(ix)
        ixy = self._sobel1_y(ix)
        iyy = self._sobel1_y(iy)
        ix, iy, iz = ix[:, 0], iy[:, 0], iz4[:, 0]
        ixz, iyz = ixz[:, 0], iyz[:, 0]
        ixx, ixy, iyy = ixx[:, 0], ixy[:, 0], iyy[:, 0]

        wu2 = wu[:, 0]
        wv2 = wv[:, 0]
        dwu = torch.zeros(batch_size, h, w, device=dev)
        dwv = torch.zeros(batch_size, h, w, device=dev)

        sor_kernel = _get_triton_sor_kernel()
        hw = h * w
        grid_sor = ((hw + 255) // 256, batch_size)
        if not sor_kernel:
            ii = torch.arange(h, device=dev).view(h, 1)
            jj = torch.arange(w, device=dev).view(1, w)
            red = (ii + jj) % 2 == 0
            black = ~red

        wu_r = F.pad(wu2[..., 1:], (0, 1))
        wu_l = F.pad(wu2[..., :-1], (1, 0))
        wu_d = F.pad(wu2[..., 1:, :], (0, 0, 0, 1))
        wu_u = F.pad(wu2[..., :-1, :], (0, 0, 1, 0))
        wv_r = F.pad(wv2[..., 1:], (0, 1))
        wv_l = F.pad(wv2[..., :-1], (1, 0))
        wv_d = F.pad(wv2[..., 1:, :], (0, 0, 0, 1))
        wv_u = F.pad(wv2[..., :-1, :], (0, 0, 1, 0))

        for _ in range(self.vr_iter):
            a12, a11, a22, b1, b2, wl, wr, wt, wb = _vr_setup_impl(
                ix, iy, iz, ixx, ixy, iyy, ixz, iyz, dwu, dwv, wu2, wv2,
                wu_r, wu_l, wu_d, wu_u, wv_r, wv_l, wv_d, wv_u,
                zeta2, eps2, gamma2, delta2, alpha2,
            )
            if sor_kernel:
                a12_c = a12.contiguous()
                a11_c = a11.contiguous()
                a22_c = a22.contiguous()
                b1_c = b1.contiguous()
                b2_c = b2.contiguous()
                wl_c = wl.contiguous()
                wr_c = wr.contiguous()
                wt_c = wt.contiguous()
                wb_c = wb.contiguous()
                for _s in range(self.sor_iter):
                    for parity in (0, 1):
                        sor_kernel[grid_sor](
                            dwu, dwv,
                            wl_c, wr_c, wt_c, wb_c,
                            a12_c, a11_c, a22_c, b1_c, b2_c,
                            hw, h, w, parity, float(self.omega),
                            BLOCK=256,
                            num_warps=4,
                        )
            else:
                for _s in range(self.sor_iter):
                    for color in (red, black):
                        dwu, dwv = _vr_sor_impl(dwu, dwv, wl, wr, wt, wb, a12, a11, a22, b1, b2, color, self.omega)
        return (wu2 + dwu).view(batch_size, 1, h, w), (wv2 + dwv).view(batch_size, 1, h, w)

    def _calc_eager(self, i0, i1):
        import torch
        import torch.nn.functional as F

        batch_size = i0.shape[0]
        h, w = i0.shape[-2:]
        cs = self._coarsest_scale(h, w)
        fs = self.finest_scale
        i0s, i1s = self._build_pyramid(i0, i1, cs)

        ux = uy = None
        for level in range(cs, fs - 1, -1):
            i0i = i0s[level]
            i1i = i1s[level]
            hl, wl = i0i.shape[-2:]
            i1ext = F.pad(i1i, (self.bsz,) * 4, mode='replicate')
            i0x, i0y = self._spatial_gradient(i0i)
            if ux is None:
                ux = torch.zeros(batch_size, 1, hl, wl, device=self.device)
                uy = torch.zeros(batch_size, 1, hl, wl, device=self.device)
            sx, sy = self._inverse_search(i0i, i1ext, i0x, i0y, ux, uy)
            ux, uy = self._densify(sx, sy, i0i, i1i)
            ux, uy = self._variational(i0i, i1i, ux, uy)
            if level > fs:
                nh, nw = i0s[level - 1].shape[-2:]
                ux = F.interpolate(ux, size=(nh, nw), mode='bilinear', align_corners=False) * 2.0
                uy = F.interpolate(uy, size=(nh, nw), mode='bilinear', align_corners=False) * 2.0

        ux = F.interpolate(ux, size=(h, w), mode='bilinear', align_corners=False) * float(1 << fs)
        uy = F.interpolate(uy, size=(h, w), mode='bilinear', align_corners=False) * float(1 << fs)
        return torch.stack([ux[:, 0], uy[:, 0]], dim=-1)

    def calc(self, i0, i1):
        """Compute dense optical flow ``(B, H, W, 2)`` from ``i0`` to ``i1`` (``(B, 1, H, W)`` float32)."""
        import torch

        with torch.cuda.device(self.device), torch.no_grad():
            i0 = i0.to(device=self.device, dtype=torch.float32).contiguous()
            i1 = i1.to(device=self.device, dtype=torch.float32).contiguous()
            batch_size = int(i0.shape[0])
            h, w = int(i0.shape[-2]), int(i0.shape[-1])
            if batch_size < 4 or torch.cuda.is_current_stream_capturing():
                return self._calc_eager(i0, i1)

            key = (batch_size, h, w)
            entry = self._graph_cache.get(key)
            if entry is None:
                with _device_graph_lock(self.device):
                    entry = self._graph_cache.get(key)
                    if entry is None:
                        static_i0 = i0.clone()
                        static_i1 = i1.clone()
                        cap_stream = torch.cuda.Stream(device=self.device)
                        cap_stream.wait_stream(torch.cuda.current_stream(self.device))
                        with torch.cuda.stream(cap_stream):
                            _ = self._calc_eager(static_i0, static_i1)
                        torch.cuda.current_stream(self.device).wait_stream(cap_stream)
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(
                            graph, stream=cap_stream, capture_error_mode='thread_local'
                        ):
                            static_out = self._calc_eager(static_i0, static_i1)
                        torch.cuda.current_stream(self.device).wait_stream(cap_stream)
                        graph.replay()
                        entry = (graph, static_i0, static_i1, static_out)
                        self._graph_cache[key] = entry
                        return static_out.clone()

            graph, static_i0, static_i1, static_out = entry
            static_i0.copy_(i0)
            static_i1.copy_(i1)
            graph.replay()
            return static_out.clone()


def sample_flow_bilinear(flow_hw2, xy_n2):
    """Bilinearly sample ``flow_hw2`` ``(H, W, 2)`` at ``xy_n2`` ``(N, 2)`` pixel coordinates."""
    import torch

    h, w, _ = flow_hw2.shape
    x = xy_n2[:, 0].clamp(0.0, float(w - 1) - 1e-4)
    y = xy_n2[:, 1].clamp(0.0, float(h - 1) - 1e-4)
    x0 = torch.floor(x)
    y0 = torch.floor(y)
    dx = (x - x0).unsqueeze(1)
    dy = (y - y0).unsqueeze(1)
    x0l = x0.long().clamp(0, w - 1)
    x1l = (x0l + 1).clamp(0, w - 1)
    y0l = y0.long().clamp(0, h - 1)
    y1l = (y0l + 1).clamp(0, h - 1)
    f00 = flow_hw2[y0l, x0l]
    f10 = flow_hw2[y0l, x1l]
    f01 = flow_hw2[y1l, x0l]
    f11 = flow_hw2[y1l, x1l]
    return (1.0 - dy) * ((1.0 - dx) * f00 + dx * f10) + dy * ((1.0 - dx) * f01 + dx * f11)


def propagate_points_gpu(
    flow_fwd_hw2,
    flow_bwd_hw2,
    points_xy: np.ndarray,
    *,
    flow_scale: float,
    full_size: int,
    fb_threshold_px: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate ``(N, 2)`` full-resolution coordinates through scaled GPU forward/backward flows."""
    import torch

    if len(points_xy) == 0:
        return np.empty((0, 2), dtype=np.float32), np.zeros(0, dtype=bool)
    with torch.cuda.device(flow_fwd_hw2.device), torch.no_grad():
        dev = flow_fwd_hw2.device
        pts = torch.as_tensor(points_xy, dtype=torch.float32, device=dev)
        scaled_pts = (pts + 0.5) * float(flow_scale) - 0.5
        hs, ws, _ = flow_fwd_hw2.shape
        in_src = (
            (scaled_pts[:, 0] >= 0.0)
            & (scaled_pts[:, 0] <= float(ws - 1))
            & (scaled_pts[:, 1] >= 0.0)
            & (scaled_pts[:, 1] <= float(hs - 1))
        )
        disp_fwd = sample_flow_bilinear(flow_fwd_hw2, scaled_pts) / float(flow_scale)
        pred = pts + disp_fwd
        scaled_pred = (pred + 0.5) * float(flow_scale) - 0.5
        in_dst = (
            (pred[:, 0] >= 1.0)
            & (pred[:, 0] < float(full_size - 1))
            & (pred[:, 1] >= 1.0)
            & (pred[:, 1] < float(full_size - 1))
            & (scaled_pred[:, 0] >= 0.0)
            & (scaled_pred[:, 0] <= float(ws - 1))
            & (scaled_pred[:, 1] >= 0.0)
            & (scaled_pred[:, 1] <= float(hs - 1))
        )
        disp_bwd = sample_flow_bilinear(flow_bwd_hw2, scaled_pred) / float(flow_scale)
        roundtrip_err = torch.linalg.norm((pred + disp_bwd) - pts, dim=1)
        keep = in_src & in_dst & torch.isfinite(pred).all(dim=1) & (roundtrip_err <= float(fb_threshold_px))
        return pred.cpu().numpy(), keep.cpu().numpy()


def _sobel_kernels(device: Any) -> tuple[Any, Any]:
    cached = _SOBEL_KERNEL_CACHE.get(device)
    if cached is None:
        import torch

        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=device).view(1, 1, 3, 3)
        ky = kx.transpose(2, 3).contiguous()
        cached = (kx, ky)
        _SOBEL_KERNEL_CACHE[device] = cached
    return cached


def _greedy_radius_suppress_2d(
    xs_np: np.ndarray,
    ys_np: np.ndarray,
    height: int,
    width: int,
    *,
    max_corners: int,
    min_distance: int,
) -> np.ndarray:
    """Bit-exact O(N) 2D spatial-grid equivalent of greedy Euclidean min_distance suppression."""
    if len(xs_np) == 0 or max_corners <= 0:
        return np.empty((0, 2), dtype=np.float32)
    if min_distance <= 0:
        limit = min(len(xs_np), max_corners)
        return np.column_stack([xs_np[:limit], ys_np[:limit]]).astype(np.float32)

    cell = int(min_distance)
    min_d2 = float(min_distance * min_distance)
    gw = (int(width) // cell) + 3
    gh = (int(height) // cell) + 3
    # 1-cell border padding around [0, width) x [0, height) avoids per-neighbor bounds checks.
    grid: list[list[tuple[float, float]] | None] = [None] * (gh * gw)
    offsets = (-gw - 1, -gw, -gw + 1, -1, 0, 1, gw - 1, gw, gw + 1)
    kept_x: list[float] = []
    kept_y: list[float] = []

    for x_val, y_val in zip(xs_np.tolist(), ys_np.tolist()):
        cx = int(x_val) // cell + 1
        cy = int(y_val) // cell + 1
        base = cy * gw + cx
        too_close = False
        for off in offsets:
            bucket = grid[base + off]
            if bucket is not None:
                for kx_val, ky_val in bucket:
                    dx = x_val - kx_val
                    dy = y_val - ky_val
                    if dx * dx + dy * dy < min_d2:
                        too_close = True
                        break
                if too_close:
                    break
        if not too_close:
            slot = grid[base]
            if slot is None:
                grid[base] = [(x_val, y_val)]
            else:
                slot.append((x_val, y_val))
            kept_x.append(x_val)
            kept_y.append(y_val)
            if len(kept_x) >= max_corners:
                break

    if not kept_x:
        return np.empty((0, 2), dtype=np.float32)
    return np.column_stack([kept_x, kept_y]).astype(np.float32)


def detect_shi_tomasi_gpu(
    gray_hw_f32,
    mask_u8: np.ndarray | None = None,
    *,
    mask_gpu: Any = None,
    max_corners: int,
    quality_level: float = 0.01,
    min_distance: int = 10,
    block_size: int = 7,
) -> np.ndarray:
    """GPU Shi-Tomasi minimum-eigenvalue corner detector with exact radius suppression."""
    import torch
    import torch.nn.functional as F

    if max_corners <= 0:
        return np.empty((0, 2), dtype=np.float32)
    if mask_gpu is None and mask_u8 is None:
        raise ValueError('detect_shi_tomasi_gpu 需要提供 mask_u8 或 mask_gpu')
    with torch.cuda.device(gray_hw_f32.device), torch.no_grad():
        dev = gray_hw_f32.device
        h, w = gray_hw_f32.shape
        img = gray_hw_f32.view(1, 1, h, w)
        kx, ky = _sobel_kernels(dev)
        pad_img = F.pad(img, (1, 1, 1, 1), mode='replicate')
        gx = F.conv2d(pad_img, kx)
        gy = F.conv2d(pad_img, ky)
        half_b = block_size // 2
        sxx = F.avg_pool2d(gx * gx, block_size, stride=1, padding=half_b)
        syy = F.avg_pool2d(gy * gy, block_size, stride=1, padding=half_b)
        sxy = F.avg_pool2d(gx * gy, block_size, stride=1, padding=half_b)
        trace_half = 0.5 * (sxx + syy)
        rad = torch.sqrt(torch.clamp(0.25 * (sxx - syy) ** 2 + sxy * sxy, min=0.0))
        eig = (trace_half - rad)[0, 0]

        mask_t = mask_gpu if mask_gpu is not None else torch.as_tensor(mask_u8 > 0, device=dev)
        eig.masked_fill_(~mask_t, 0.0)
        max_val = float(eig.max().item())
        if not math.isfinite(max_val) or max_val <= 1e-6:
            return np.empty((0, 2), dtype=np.float32)

        thresh = max_val * float(quality_level)
        nms_r = max(1, int(min_distance) // 2)
        nms_k = 2 * nms_r + 1
        pooled = F.max_pool2d(eig.view(1, 1, h, w), kernel_size=nms_k, stride=1, padding=nms_r)[0, 0]
        peaks = (eig >= thresh) & (eig == pooled) & (eig > 0.0)
        ys, xs = torch.nonzero(peaks, as_tuple=True)
        if ys.numel() == 0:
            return np.empty((0, 2), dtype=np.float32)
        scores = eig[ys, xs]
        order = torch.argsort(scores, descending=True)
        if order.numel() > max_corners * 4:
            order = order[: max_corners * 4]
        xs_np = xs[order].cpu().numpy().astype(np.float32)
        ys_np = ys[order].cpu().numpy().astype(np.float32)

    return _greedy_radius_suppress_2d(
        xs_np,
        ys_np,
        h,
        w,
        max_corners=max_corners,
        min_distance=min_distance,
    )


def _popcount_lut(device: Any):
    lut = _POPCOUNT_LUT_CACHE.get(device)
    if lut is None:
        import torch

        vals = np.array([bin(i).count('1') for i in range(256)], dtype=np.int16)
        lut = torch.as_tensor(vals, dtype=torch.int16, device=device)
        _POPCOUNT_LUT_CACHE[device] = lut
    return lut


def hamming_knn2_gpu(query_u8: np.ndarray, target_u8: np.ndarray, device: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Hamming top-2 search on CUDA for ``(Q, 32)`` vs ``(T, 32)`` ORB descriptors.

    Uses packed 32-bit SWAR popcount when descriptor width is a multiple of 4 bytes (8x lower
    VRAM than 64-bit LUT indexing and zero JIT cold-start latency), falling back to the 8-bit
    LUT for arbitrary descriptor widths. Returns ``(best_dist, best_train_idx, second_dist)``.
    """
    import torch

    n_q = len(query_u8)
    n_t = len(target_u8)
    if n_q == 0 or n_t < 2:
        return (
            np.full(n_q, 1024, dtype=np.int32),
            np.zeros(n_q, dtype=np.int32),
            np.full(n_q, 1024, dtype=np.int32),
        )
    dev = torch.device(device)
    with torch.cuda.device(dev), torch.no_grad():
        if query_u8.ndim == 2 and target_u8.ndim == 2 and query_u8.shape[1] == target_u8.shape[1] and query_u8.shape[1] % 4 == 0:
            q_words = torch.as_tensor(np.ascontiguousarray(query_u8, dtype=np.uint8), device=dev).view(torch.int32)
            t_words = torch.as_tensor(np.ascontiguousarray(target_u8, dtype=np.uint8), device=dev).view(torch.int32)
            x = q_words[:, None, :] ^ t_words[None, :, :]
            x = x - ((x >> 1) & 0x55555555)
            x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
            x = (x + (x >> 4)) & 0x0F0F0F0F
            dists = x.view(torch.uint8).sum(dim=-1, dtype=torch.int32)
        else:
            lut = _popcount_lut(dev)
            q = torch.as_tensor(query_u8, dtype=torch.uint8, device=dev)
            t = torch.as_tensor(target_u8, dtype=torch.uint8, device=dev)
            xor = (q[:, None, :] ^ t[None, :, :]).long()
            dists = lut[xor].sum(dim=-1, dtype=torch.int32)
        top2_vals, top2_idx = torch.topk(dists, k=2, dim=1, largest=False, sorted=True)
        return (
            top2_vals[:, 0].cpu().numpy(),
            top2_idx[:, 0].cpu().numpy(),
            top2_vals[:, 1].cpu().numpy(),
        )
