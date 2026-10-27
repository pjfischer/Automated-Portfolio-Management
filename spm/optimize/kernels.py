"""Fused CUDA kernel: one thread per candidate subset runs the whole projected
gradient ascent on the Sharpe ratio. Weights live in registers, the covariance
in shared memory, so the only global traffic is the mask in and the weights
out. Compiled at runtime with NVRTC through CuPy (no host toolchain needed).
"""

from __future__ import annotations

import numpy as np

from spm.accel import GPU

MAXN = 32
MAXS = 16

_SRC = r"""
#define MAXN 32
#define MAXS 16

__device__ __forceinline__ float clampf(float x, float a, float b) {
    return fminf(fmaxf(x, a), b);
}

// project v onto {w : sum w = 1, lo*m <= w <= hi*m} by bisection on tau
__device__ void project(float* w, const float* v, const float* m, int N, float lo, float hi, int iters) {
    float tlo = -1e30f, thi = -1e30f;
    for (int i = 0; i < N; ++i) {
        if (m[i] > 0.5f) {
            tlo = fmaxf(tlo, v[i] - hi);
            thi = fmaxf(thi, v[i] - lo);
        }
    }
    tlo -= 1.0f; thi += 1.0f;
    for (int it = 0; it < iters; ++it) {
        float tau = 0.5f * (tlo + thi);
        float s = 0.f;
        for (int i = 0; i < N; ++i) {
            if (m[i] > 0.5f) s += clampf(v[i] - tau, lo, hi);
        }
        if (s > 1.0f) tlo = tau; else thi = tau;
    }
    float tau = 0.5f * (tlo + thi);
    for (int i = 0; i < N; ++i) {
        w[i] = (m[i] > 0.5f) ? clampf(v[i] - tau, lo, hi) : 0.f;
    }
}

extern "C" __global__
void pga_max_sharpe(const float* __restrict__ masks,
                    const float* __restrict__ mu_g,
                    const float* __restrict__ cov_g,
                    const float* __restrict__ wcur_g,
                    const int*   __restrict__ sec_g,
                    const float* __restrict__ caps_g,
                    float* __restrict__ W,
                    float* __restrict__ obj_out,
                    float* __restrict__ sr_out,
                    float* __restrict__ viol_out,
                    int B, int N, int S, int steps, float lr, float lo, float hi,
                    float turnover_pen, float sector_pen, int has_cur, int proj_iters)
{
    __shared__ float cov[MAXN * MAXN];
    __shared__ float mu[MAXN];
    __shared__ float wcur[MAXN];
    __shared__ int   sec[MAXN];
    __shared__ float caps[MAXS];
    for (int i = threadIdx.x; i < N * N; i += blockDim.x) cov[i] = cov_g[i];
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        mu[i] = mu_g[i];
        wcur[i] = has_cur ? wcur_g[i] : 0.f;
        sec[i] = sec_g[i];
    }
    for (int i = threadIdx.x; i < S; i += blockDim.x) caps[i] = caps_g[i];
    __syncthreads();

    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;

    float m[MAXN], w[MAXN], v[MAXN], g[MAXN], Sw[MAXN];
    float expo[MAXS];
    int k = 0;
    for (int i = 0; i < N; ++i) { m[i] = masks[(size_t)b * N + i]; if (m[i] > 0.5f) ++k; }
    for (int i = 0; i < N; ++i) v[i] = m[i] / (float)k;
    project(w, v, m, N, lo, hi, proj_iters);

    for (int it = 0; it < steps; ++it) {
        float var = 0.f, ex = 0.f;
        for (int i = 0; i < N; ++i) {
            float s = 0.f;
            if (m[i] > 0.5f) {
                for (int j = 0; j < N; ++j) s += cov[i * N + j] * w[j];
            }
            Sw[i] = s;
            var += w[i] * s;
            ex += w[i] * mu[i];
        }
        var = fmaxf(var, 1e-12f);
        float sd = sqrtf(var);
        for (int s = 0; s < S; ++s) expo[s] = 0.f;
        for (int i = 0; i < N; ++i) expo[sec[i]] += w[i];
        for (int s = 0; s < S; ++s) expo[s] = fmaxf(expo[s] - caps[s], 0.f);
        for (int i = 0; i < N; ++i) {
            float gi = (mu[i] * sd - ex * Sw[i] / sd) / var;
            if (has_cur && turnover_pen > 0.f) {
                float d = w[i] - wcur[i];
                gi -= turnover_pen * 0.5f * ((d > 0.f) ? 1.f : ((d < 0.f) ? -1.f : 0.f));
            }
            gi -= sector_pen * expo[sec[i]];
            g[i] = gi * m[i];
        }
        float step = lr / (1.0f + (float)it / 50.0f);
        for (int i = 0; i < N; ++i) v[i] = w[i] + step * g[i];
        project(w, v, m, N, lo, hi, proj_iters);
    }

    float var = 0.f, ex = 0.f;
    for (int i = 0; i < N; ++i) {
        float s = 0.f;
        if (m[i] > 0.5f) for (int j = 0; j < N; ++j) s += cov[i * N + j] * w[j];
        var += w[i] * s;
        ex += w[i] * mu[i];
    }
    float sd = sqrtf(fmaxf(var, 1e-12f));
    float sr = ex / sd;
    float o = sr;
    if (has_cur && turnover_pen > 0.f) {
        float to = 0.f;
        for (int i = 0; i < N; ++i) to += fabsf(w[i] - wcur[i]);
        o -= turnover_pen * 0.5f * to;
    }
    for (int s = 0; s < S; ++s) expo[s] = 0.f;
    for (int i = 0; i < N; ++i) expo[sec[i]] += w[i];
    float viol = 0.f;
    for (int s = 0; s < S; ++s) viol = fmaxf(viol, expo[s] - caps[s]);
    for (int i = 0; i < N; ++i) W[(size_t)b * N + i] = w[i];
    obj_out[b] = o; sr_out[b] = sr; viol_out[b] = viol;
}
"""

_kernel = None


def _get_kernel():
    global _kernel
    if _kernel is None:
        import cupy as cp

        _kernel = cp.RawKernel(_SRC, "pga_max_sharpe", options=("--use_fast_math",))
    return _kernel


def available() -> bool:
    return GPU


def pga_max_sharpe_cuda(
    masks: np.ndarray,
    mu_excess: np.ndarray,
    cov: np.ndarray,
    w_current: np.ndarray | None,
    sector_idx: np.ndarray,
    caps: np.ndarray,
    steps: int,
    lr: float,
    lo: float,
    hi: float,
    turnover_pen: float,
    sector_pen: float,
    proj_iters: int = 24,
):
    import cupy as cp

    B, N = masks.shape
    S = len(caps)
    if N > MAXN or S > MAXS:
        raise ValueError(f"kernel supports N<={MAXN}, S<={MAXS}")
    k = _get_kernel()
    d_masks = cp.asarray(np.ascontiguousarray(masks, dtype=np.float32))
    d_mu = cp.asarray(np.ascontiguousarray(mu_excess, dtype=np.float32))
    d_cov = cp.asarray(np.ascontiguousarray(cov, dtype=np.float32))
    has_cur = int(w_current is not None)
    d_wc = cp.asarray(np.ascontiguousarray(w_current if w_current is not None else np.zeros(N), dtype=np.float32))
    d_sec = cp.asarray(np.ascontiguousarray(sector_idx, dtype=np.int32))
    d_caps = cp.asarray(np.ascontiguousarray(caps, dtype=np.float32))
    d_W = cp.empty((B, N), dtype=cp.float32)
    d_obj = cp.empty(B, dtype=cp.float32)
    d_sr = cp.empty(B, dtype=cp.float32)
    d_viol = cp.empty(B, dtype=cp.float32)
    threads = 128
    blocks = (B + threads - 1) // threads
    k(
        (blocks,),
        (threads,),
        (
            d_masks, d_mu, d_cov, d_wc, d_sec, d_caps, d_W, d_obj, d_sr, d_viol,
            np.int32(B), np.int32(N), np.int32(S), np.int32(steps), np.float32(lr),
            np.float32(lo), np.float32(hi), np.float32(turnover_pen), np.float32(sector_pen),
            np.int32(has_cur), np.int32(proj_iters),
        ),
    )
    cp.cuda.Stream.null.synchronize()
    return (
        cp.asnumpy(d_W).astype(np.float64),
        cp.asnumpy(d_obj).astype(np.float64),
        cp.asnumpy(d_sr).astype(np.float64),
        cp.asnumpy(d_viol).astype(np.float64),
    )
