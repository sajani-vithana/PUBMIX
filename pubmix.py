"""
Inputs:
    Ppub  : public distribution (1-D array, sums to 1)
    gamma : TV ball radius constant
    eps   : privacy parameter
    delta : privacy parameter
    m     : number of required synthetic samples
    n     : number of private samples

Outputs (from compute_pubmix):
    t_star : optimal threshold
    noise  : noise distribution (same shape as Ppub, original order)
    beta   : mixing weight  (P_syn = (1-beta)*P_priv + beta*noise)
"""

import numpy as np
import math


# ============================================================
#  1. beta_hybrid
# ============================================================

def beta_hybrid(N_min, m, n, eps, delta, L=3, tol=1e-10, max_iter=100):
    """
    Smallest beta in [0,1) such that hybrid_upper_lhs(beta) <= delta.
    """
    if m <= 0 or int(m) != m:
        raise ValueError("m must be a positive integer")
    if n <= 0:
        raise ValueError("n must be positive")
    if eps < 0:
        raise ValueError("eps must be nonnegative")
    if not (0 < delta < 1):
        raise ValueError("delta must be in (0,1)")
    if N_min < 0:
        raise ValueError("N_min must be nonnegative")
    if L < 0 or int(L) != L:
        raise ValueError("L must be a nonnegative integer")

    m = int(m)
    L = int(L)
    lgamma_m1 = math.lgamma(m + 1)

    def params(beta):
        q = beta * N_min
        a = q + (1.0 - beta) / n
        c = 1.0 - a - q
        return a, q, c

    def boundary_lhs_q_zero(beta):
        a = (1.0 - beta) / n
        return 1.0 - (1.0 - a) ** m

    def pmf_D_single_d(d, a, q, c):
        if d < 0 or d > m:
            return 0.0
        if q <= 0:
            if a == 0:
                return 1.0 if d == 0 else 0.0
            if a == 1:
                return 1.0 if d == m else 0.0
            logp = (
                lgamma_m1
                - math.lgamma(d + 1)
                - math.lgamma(m - d + 1)
                + d * math.log(a)
                + (m - d) * math.log(1.0 - a)
            )
            return math.exp(logp)

        maxj = (m - d) // 2
        loga = math.log(a)
        logq = math.log(q)
        logc = math.log(c)

        logs = []
        for j in range(maxj + 1):
            lam = j + d
            mu = j
            z = m - lam - mu
            logt = (
                lgamma_m1
                - math.lgamma(lam + 1)
                - math.lgamma(mu + 1)
                - math.lgamma(z + 1)
                + lam * loga
                + mu * logq
                + z * logc
            )
            logs.append(logt)

        mx = max(logs)
        return math.exp(mx) * sum(math.exp(t - mx) for t in logs)

    def chernoff_tail_thresh(a, q, c, r):
        if r <= 0:
            return 1.0
        if r > m:
            return 0.0
        if q <= 0:
            if r <= 1:
                return 1.0 - (1.0 - a) ** m
            s = r / m
            if s >= 1:
                return a ** m
            if s <= a:
                return 1.0
            kl = s * math.log(s / a) + (1.0 - s) * math.log((1.0 - s) / (1.0 - a))
            return math.exp(-m * kl)

        s = r / m
        if s >= 1:
            return a ** m

        disc = (s * c) ** 2 + 4.0 * a * q * (1.0 - s * s)
        y = (s * c + math.sqrt(disc)) / (2.0 * a * (1.0 - s))
        t = math.log(y)
        M = a * y + c + q / y
        return math.exp(-t * r) * (M ** m)

    def hybrid_upper_lhs(beta):
        if not (0.0 <= beta < 1.0):
            raise ValueError("beta must be in [0,1)")
        a, q, c = params(beta)
        if c <= 0:
            return 0.0
        if q <= 0:
            return boundary_lhs_q_zero(beta)

        eta = math.log(a / q)
        k = math.floor(eps / eta) + 1
        total = 0.0
        upto = min(m, k + L)

        for d in range(k, upto + 1):
            w = 1.0 - math.exp(eps - eta * d)
            if w > 0:
                total += w * pmf_D_single_d(d, a, q, c)

        if upto < m:
            total += chernoff_tail_thresh(a, q, c, upto + 1)

        return min(total, 1.0)

    lo = 1e-12
    hi = 1.0 - 1e-12

    f_lo = hybrid_upper_lhs(lo)
    f_hi = hybrid_upper_lhs(hi)

    if f_lo <= delta:
        return lo
    if f_hi > delta:
        return None

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        f_mid = hybrid_upper_lhs(mid)
        if f_mid <= delta:
            hi = mid
        else:
            lo = mid
        if hi - lo < tol:
            break

    return hi


# ============================================================
#  2. make_phi1  (Phi_1(t) = gamma + sum_i (t - Ppub_i)_+)
# ============================================================

def make_phi1(Ppub, gamma):
    Ppub = np.asarray(Ppub, dtype=float).ravel()
    Psorted = np.sort(Ppub)
    prefix = np.concatenate([[0.0], np.cumsum(Psorted)])

    def phi1(t):
        k = int(np.searchsorted(Psorted, t, side="right"))
        return gamma + (k * t - prefix[k])
    return phi1


# ============================================================
#  3. mifr_greedy
# ============================================================

def mifr_greedy(A, t, method="both"):
    A = np.asarray(A, dtype=float).ravel()
    d = A.size

    if not np.isfinite(t) or t < 0 or t > 1.0 / d + 1e-15:
        return None

    L = (A <= t)
    deficit = float(np.sum(t - A[L]))

    B0 = A.copy()
    B0[L] = t

    if deficit <= 1e-15:
        B0 = np.maximum(B0, t)
        B0 /= B0.sum()
        return B0

    donors = np.where(A > t)[0]
    if donors.size == 0:
        return None

    def build(order):
        B = B0.copy()
        rem = deficit
        for i in order:
            avail = B[i] - t
            take = min(avail, rem)
            if take > 0:
                B[i] -= take
                rem -= take
            if rem <= 1e-15:
                break
        if rem > 1e-10:
            return None, np.inf
        donor_mass = float(A[B < A - 1e-15].sum())
        B = np.maximum(B, t)
        B /= B.sum()
        return B, donor_mass

    if method == "asc":
        order = donors[np.argsort(A[donors])]
        B, _ = build(order)
        return B

    if method == "cap":
        cap = A[donors] - t
        order = donors[np.argsort(-cap)]
        B, _ = build(order)
        return B

    if method == "both":
        order1 = donors[np.argsort(A[donors])]
        B1, dm1 = build(order1)

        order2 = donors[np.argsort(-(A[donors] - t))]
        B2, dm2 = build(order2)

        candidates = []
        if B1 is not None:
            candidates.append((dm1, B1))
        if B2 is not None:
            candidates.append((dm2, B2))
        if not candidates:
            return None
        return min(candidates, key=lambda x: x[0])[1]

    raise ValueError("method must be 'asc', 'cap', or 'both'.")


# ============================================================
#  4. make_objective  (g(t) = beta_min(t) * Phi_1(t))
# ============================================================

def make_objective(Ppub, gamma, eps, m, n, delta, d, beta_grid=250, mifr_method="both"):
    phi1 = make_phi1(Ppub, gamma)

    def g(t):
        if t <= 0 or t > 1.0 / d:
            return np.inf
        B = mifr_greedy(Ppub, t, method=mifr_method)
        if B is None:
            return np.inf
        beta = beta_hybrid(t, m=m, n=n, eps=eps, delta=delta)
        val = beta * phi1(t)
        return val if np.isfinite(val) else np.inf

    return g


# ============================================================
#  5. golden_section_minimize
# ============================================================

def golden_section_minimize(f, a, b, tol=1e-6, max_iter=200):
    gr = (np.sqrt(5) - 1) / 2
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    fc, fd = f(c), f(d)

    for _ in range(max_iter):
        if abs(b - a) <= tol * (1 + abs(a) + abs(b)):
            break
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = f(d)

    x = 0.5 * (a + b)
    return x, f(x)


# ============================================================
#  6. minimize_over_T1
# ============================================================

def minimize_over_T1(Ppub, gamma, eps, m, n, delta, d,
                     t_min=1e-12, t_max=None,
                     grid_pts=160, refine_window=6,
                     beta_grid=250, mifr_method="both", tol=1e-6):
    if t_max is None:
        t_max = 1.0 / d

    obj = make_objective(Ppub, gamma, eps, m, n, delta, d,
                         beta_grid=beta_grid, mifr_method=mifr_method)

    ts = np.geomspace(max(t_min, 1e-16), t_max, grid_pts)
    vals = np.array([obj(t) for t in ts], dtype=float)

    if not np.isfinite(vals).any():
        raise RuntimeError("No feasible t found in T1 on the grid.")

    j = int(np.nanargmin(vals))

    j0 = max(0, j - refine_window)
    j1 = min(len(ts) - 1, j + refine_window)
    a, b = float(ts[j0]), float(ts[j1])

    t_star, f_star = golden_section_minimize(obj, a, b, tol=tol)
    return t_star, f_star, ts, vals


# ============================================================
#  7. _water_fill_sorted
# ============================================================

def _water_fill_sorted(A_sorted, r, tol=1e-12):
    A_sorted = np.asarray(A_sorted, dtype=float)
    d = len(A_sorted)
    if d == 0:
        return A_sorted.copy()

    k = np.searchsorted(A_sorted, r, side='right')
    if k == 0:
        k = 1
    if k >= d:
        k = d - 1

    chosen_tau = None

    for ell in range(0, d - k):
        num = r * (k + ell) - np.sum(A_sorted[: (k + ell)])
        den = d - k - ell
        tau = num / den

        j1 = k + ell
        j2 = k + ell + 1
        idx1 = j1 - 1
        idx2 = j2 - 1

        left = A_sorted[idx1] - r
        if j2 <= d:
            right = A_sorted[idx2] - r
        else:
            right = left + 1.0

        if tau + tol >= left and (j2 > d or tau < right - tol):
            chosen_tau = tau
            break

    if chosen_tau is None:
        ell = d - k - 1
        num = r * (k + ell) - np.sum(A_sorted[: (k + ell)])
        den = d - k - ell
        chosen_tau = num / den

    tau = chosen_tau
    B_sorted = np.maximum(r, A_sorted - tau)

    sB = B_sorted.sum()
    if sB <= 0:
        return np.full_like(B_sorted, 1.0 / d)
    return B_sorted / sB


# ============================================================
#  8. Phi2
# ============================================================

def Phi2(ppub, gamma, t):
    ppub = np.asarray(ppub, dtype=float).ravel()
    d = ppub.size
    if d == 0:
        return np.nan

    p_sorted = np.sort(ppub)
    prefix = np.concatenate([[0.0], np.cumsum(p_sorted)])

    noise_sorted = np.asarray(_water_fill_sorted(p_sorted, t), dtype=float).ravel()
    if noise_sorted.shape != p_sorted.shape:
        raise ValueError("water_fill returned wrong shape.")

    k = int(np.searchsorted(p_sorted, t, side="right"))

    h_star = int(np.searchsorted(prefix[1:], gamma, side="left")) + 1
    h_star = min(h_star, d)

    out = t * k

    def sum_p_1_to(q):
        return float(prefix[q])

    def sum_noise_a_to_b(a, b):
        if a > b:
            return 0.0
        a = max(1, a)
        b = min(d, b)
        if a > b:
            return 0.0
        return float(np.sum(noise_sorted[a - 1:b]))

    if h_star == k + 1 and (k + 1) <= d:
        term = gamma - sum_p_1_to(k + 1) + noise_sorted[k]
        out += max(0.0, term)
        return out

    if (k + 1) < h_star < d:
        term1 = gamma - sum_p_1_to(h_star) + sum_noise_a_to_b(k + 1, h_star)
        term2 = sum_noise_a_to_b(k + 1, h_star - 1)
        out += max(term1, term2)
        return out

    if h_star == d:
        out += sum_noise_a_to_b(k + 1, d - 1)
        return out

    return np.nan


# ============================================================
#  9. compute_t_sup
# ============================================================

def compute_t_sup(ppub, gamma, d=None):
    ppub = np.asarray(ppub, dtype=float).ravel()
    if d is None:
        d = ppub.size
    cap = 1.0 / d

    p = np.sort(ppub)
    c = np.cumsum(p)

    idx = int(np.searchsorted(c, gamma, side="right"))
    if idx >= len(p):
        return cap

    return min(cap, float(p[idx]))


# ============================================================
# 10. argmin_betaPhi2
# ============================================================

def argmin_betaPhi2(ppub, gamma, eps, m, n, delta,
                    grid_pts=300,
                    beta_grid=400,
                    t_min=1e-7,
                    log_grid=True,
                    refine=True,
                    refine_window=6):
    ppub = np.asarray(ppub, dtype=float).ravel()
    t_sup = compute_t_sup(ppub, gamma, d=len(ppub))
    t_hi = np.nextafter(t_sup, 0.0)
    if t_hi <= 0:
        raise ValueError("t_sup is non-positive; cannot search (0, t_sup).")

    def obj(t):
        phi2 = Phi2(ppub, gamma, t)
        if phi2 is None or not np.isfinite(phi2):
            return np.inf
        beta = beta_hybrid(t, m=m, n=n, eps=eps, delta=delta)
        if beta is None or not np.isfinite(beta):
            return np.inf
        return beta * phi2

    def make_grid(a, b, pts):
        a = max(a, t_min)
        b = min(b, t_hi)
        if b <= a:
            return np.array([a])
        if log_grid:
            return np.geomspace(max(a, 1e-300), b, pts)
        return np.linspace(a, b, pts)

    ts = make_grid(t_min, t_hi, grid_pts)
    vals = np.array([obj(t) for t in ts], dtype=float)

    if not np.isfinite(vals).any():
        raise RuntimeError("Objective undefined on the grid.")

    j = int(np.nanargmin(vals))
    t_star = float(ts[j])
    f_star = float(vals[j])

    if refine and len(ts) > 2:
        j0 = max(0, j - refine_window)
        j1 = min(len(ts) - 1, j + refine_window)
        a, b = float(ts[j0]), float(ts[j1])

        ts2 = make_grid(a, b, max(120, grid_pts // 2))
        vals2 = np.array([obj(t) for t in ts2], dtype=float)

        if np.isfinite(vals2).any():
            j2 = int(np.nanargmin(vals2))
            t_star = float(ts2[j2])
            f_star = float(vals2[j2])

    return t_star, f_star, t_sup


# ============================================================
# 11. tv
# ============================================================

def tv(p, q):
    """Total variation distance: 0.5 * ||p-q||_1."""
    p = np.asarray(p, float).ravel()
    q = np.asarray(q, float).ravel()
    return 0.5 * float(np.sum(np.abs(p - q)))


# ============================================================
# 12. sample_empirical
# ============================================================

def sample_empirical(p, m, rng):
    """Sample m draws from categorical p, return empirical PMF."""
    d = len(p)
    smpls = rng.choice(d, size=int(m), replace=True, p=p)
    counts = np.bincount(smpls, minlength=d).astype(float)
    return counts / float(m), smpls


# ============================================================
# 13. compute_noise_and_tstar
# ============================================================

def compute_noise_and_tstar(ppub, gamma, eps, m, n, delta,
                            t1_min=1e-12,
                            t1_grid_pts=250,
                            t1_refine_window=5,
                            t1_beta_grid=250,
                            t1_mifr_method="both",
                            t1_tol=1e-6,
                            t2_grid_pts=1000,
                            t2_beta_grid=400,
                            t2_log_grid=True,
                            t2_refine=True):
    ppub = np.asarray(ppub, float).ravel()
    d = len(ppub)

    idx = np.argsort(ppub)
    p_sorted = ppub[idx]
    inv = np.empty_like(idx)
    inv[idx] = np.arange(d)

    # ---- Case 1: T1 ----
    t1_star = None
    g_star = np.inf
    try:
        t1_star, g_star, ts1, vals1 = minimize_over_T1(
            Ppub=ppub, gamma=gamma,
            eps=eps, m=m, n=n, delta=delta, d=d,
            t_min=t1_min, t_max=1.0 / d,
            grid_pts=t1_grid_pts, refine_window=t1_refine_window,
            beta_grid=t1_beta_grid, mifr_method=t1_mifr_method, tol=t1_tol
        )
    except Exception:
        pass

    # ---- Case 2: T2 ----
    t2_star = None
    f_star = np.inf
    t_sup = None
    try:
        t2_star, f_star, t_sup = argmin_betaPhi2(
            ppub=ppub, gamma=gamma, eps=eps, m=m, n=n, delta=delta,
            grid_pts=t2_grid_pts, beta_grid=t2_beta_grid,
            log_grid=t2_log_grid, refine=t2_refine
        )
    except Exception:
        pass

    # ---- Choose best ----
    if f_star <= g_star:
        chosen = "T2"
        t_star = float(t2_star)
        obj_star = float(f_star)
        noise_sorted = _water_fill_sorted(p_sorted, t_star)
    else:
        chosen = "T1"
        t_star = float(t1_star)
        obj_star = float(g_star)
        noise_sorted = mifr_greedy(p_sorted, t_star, method=t1_mifr_method)
        if noise_sorted is None:
            raise RuntimeError("mifr_greedy returned None at chosen t_star.")

    # reorder noise back to original order
    noise_sorted = np.asarray(noise_sorted, float).ravel()
    noise_orig = np.empty_like(noise_sorted)
    noise_orig[idx] = noise_sorted

    noise_orig = np.maximum(noise_orig, 0.0)
    noise_orig /= noise_orig.sum()

    return {
        "chosen": chosen,
        "t_star": t_star,
        "obj_star": obj_star,
        "t1_star": t1_star, "g_star": g_star,
        "t2_star": t2_star, "f_star": f_star, "t_sup": t_sup,
        "noise_sorted": noise_sorted,
        "noise_orig": noise_orig,
        "idx_sort": idx,
    }


# ============================================================
#  Main entry point
# ============================================================

def compute_pubmix(Ppub, gamma, eps, delta, m, n):
    """
    Compute the PubMix noise distribution and mixing weight.

    Parameters
    ----------
    Ppub  : array-like, public distribution
    gamma : float, TV ball radius
    eps   : float, privacy parameter
    delta : float, privacy parameter
    m     : int, number of synthetic samples needed
    n     : int, number of private samples

    Returns
    -------
    t_star : float, optimal threshold
    noise  : ndarray, noise distribution (same shape/order as Ppub)
    beta   : float, mixing weight
    """
    Ppub = np.asarray(Ppub, float).ravel()
    d = len(Ppub)

    res = compute_noise_and_tstar(
        ppub=Ppub, gamma=gamma, eps=eps, m=m, n=n, delta=delta
    )

    t_star = res["t_star"]
    noise = res["noise_orig"]

    beta = beta_hybrid(t_star, m=m, n=n, eps=eps, delta=delta)

    return t_star, noise, beta
