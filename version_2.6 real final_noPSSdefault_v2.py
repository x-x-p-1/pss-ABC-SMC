import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import time
from scipy.stats import gaussian_kde
import concurrent.futures
from functools import partial
import warnings 
from typing import Dict, List, Mapping, Optional

# ===================== 模块顶层函数（可pickle） =====================
def _sim_stats_for_ref(
    th_internal,
    scale_factor,
    T,
    moment_names,
    param_bounds_orig=None,   # 新增：原始尺度边界，可选
    rng_seed=None             # 新增：可选固定种子，便于复现
):
    """
    顶层可 pickle 的模拟→统计函数：
    - 接收“内部尺度”参数，先 /scale_factor 还原到原始尺度；
    - simulate_alw 仅接受原始尺度（dt=1，不带 scale_factor）；
    - 返回按 moment_names 顺序排列的统计量列表；异常则返回 NaN 列表。
    """
    try:
        theta_orig = np.asarray(th_internal, dtype=float) / float(scale_factor)

        # 原始尺度边界（默认与文档一致；可由调用方传入覆盖）
        if param_bounds_orig is None:
            low = np.array([0.0, 0.0, 0.0], dtype=float)
            high = np.array([0.1, 0.2, 0.15], dtype=float)
        else:
            pbo = np.asarray(param_bounds_orig, dtype=float)
            low, high = pbo[:, 0], pbo[:, 1]

        theta_orig = np.clip(theta_orig, low, high)

        # 可选：固定随机流（并行时复现更好）
        rng = np.random.default_rng(int(rng_seed)) if rng_seed is not None else None

        sim = simulate_alw(theta_orig, T=int(T), rng=rng)
        stats = enhanced_summaries(sim)
        return [stats.get(name, np.nan) for name in moment_names]
    except Exception:
        return [np.nan] * len(moment_names)
# ===================== 1. 模型与统计量函数 =====================
def simulate_alw(
    theta: np.ndarray,
    T: int = 20000,
    Nc: int = 100,
    rng: Optional[np.random.Generator] = None,
    clip_params: bool = True,
) -> np.ndarray:
    """
    ALW 模型（离散时间、dt=1；仅接受“原始尺度”参数）。
    
    参数
    ----
    theta : [a, b, sigma_f]，原始尺度（例如 a∈[0,0.1], b∈[0,0.2], σ_f∈[0,0.15]）
    T     : 模拟步数（=观测长度）
    Nc    : 代理人数（固定粒度，默认 100）
    rng   : 可选的随机数发生器（np.random.Generator）；None 时使用全局 np.random
    clip_params : 是否把参数裁剪到安全上界（默认 True）
    """
    theta = np.asarray(theta, dtype=float)
    if theta.size != 3:
        raise ValueError(f"theta must have 3 elements [a,b,sigma_f], got shape {theta.shape}")

    a, b, sigma_f = theta
    if clip_params:
        a = float(np.clip(a, 0.0, 0.1))
        b = float(np.clip(b, 0.0, 0.2))
        sigma_f = float(np.clip(sigma_f, 0.0, 0.15))
    if T <= 0 or Nc <= 0:
        raise ValueError("T and Nc must be positive")

    # 随机源：兼容旧代码（未显式传 rng 时沿用 np.random 的全局种子）
    if rng is None:
        rand_binom = np.random.binomial
        rand_norm = np.random.normal
    else:
        rand_binom = rng.binomial
        rand_norm = rng.normal

    # 初始情绪与持仓分布
    n_plus = Nc // 2
    n_minus = Nc - n_plus
    sentiment_prev = (2 * n_plus - Nc) / Nc

    # 预分配返回数组（更高效）
    rets = np.empty(T, dtype=float)

    # 主循环（dt=1）
    for t in range(T):
        # 转移概率（每步口径），确保在 [0,1]
        p_plus = a + b * (n_plus / Nc)   # 悲观→乐观
        p_minus = a + b * (n_minus / Nc)   # 乐观→悲观
        p_plus = float(np.clip(p_plus, 0.0, 1.0))
        p_minus = float(np.clip(p_minus, 0.0, 1.0))

        # 代理转移
        to_plus = int(rand_binom(n_minus, p_plus))   # 悲→乐
        to_minus = int(rand_binom(n_plus, p_minus))  # 乐→悲

        # 更新群体并计算情绪
        n_plus = int(np.clip(n_plus + to_plus - to_minus, 0, Nc))
        n_minus = Nc - n_plus
        sentiment_curr = (2 * n_plus - Nc) / Nc

        # 收益 = 噪声 + 情绪变化
        rets[t] = float(rand_norm(0.0, sigma_f)) + (sentiment_curr - sentiment_prev)
        sentiment_prev = sentiment_curr

    return rets

def enhanced_summaries(
    data,
    *,
    acf_lags=(1, 5, 10, 25, 50, 100),
    hill_q=0.95,
    include_std=False,
    absacf_lags=(),
    winsor=None,              # 例如 winsor=0.002 表示对用于相关计算的序列做 0.1%/99.9% 裁剪
    trimmed_mean_alpha=0.0    # 例如 0.02 表示两端各裁 2%，默认为 0（与旧版一致）
):
    """
    增强版统计量（兼容旧输出；默认仅返回 Mean、ACF{lags}、HillTail）。
    - 不再把 ±inf 映射为 1e6，而是仅在“有限值”上计算统计量。
    - ACF 计算更加健壮：短序列/零方差返回 0；相关矩阵异常返回 0。
    - HillTail 使用 exceedances 的对数超额均值，样本不足返回 0。
    - 可选：Std、AbsACF、winsor 裁剪、trimmed mean（默认关闭，保持兼容）。
    """
    x = np.asarray(data, dtype=float)
    # 仅保留有限值；若为空则直接返回全零统计
    x = x[np.isfinite(x)]
    if x.size == 0:
        out = {"Mean": 0.0}
        out.update({f"ACF{lag}": 0.0 for lag in acf_lags})
        out["HillTail"] = 0.0
        if include_std:
            out["Std"] = 0.0
        for lag in absacf_lags:
            out[f"AbsACF{lag}"] = 0.0
        return out

    # 可选：用于均值的截尾（仅作用于 Mean；ACF/Hill 不受影响）
    if trimmed_mean_alpha and 0.0 < trimmed_mean_alpha < 0.5:
        ql = np.quantile(x, trimmed_mean_alpha)
        qh = np.quantile(x, 1.0 - trimmed_mean_alpha)
        mean_val = float(np.mean(x[(x >= ql) & (x <= qh)]))
    else:
        mean_val = float(np.mean(x))

    # 可选：Std
    if include_std:
        std_val = float(np.std(x))

    # 可选：为相关计算做 winsor 裁剪（防极端点拉爆相关系数）
    def _winsorize(arr, alpha):
        if not alpha or alpha <= 0.0:
            return arr
        a = float(alpha) / 2.0
        lo = np.quantile(arr, a)
        hi = np.quantile(arr, 1.0 - a)
        return np.clip(arr, lo, hi)

    def safe_acf(arr, lag=1):
        # 仅在有限值上计算
        z = arr[np.isfinite(arr)]
        if z.size < lag + 1:
            return 0.0
        # 可选 winsor
        z_use = _winsorize(z, winsor)
        # 零方差保护
        if np.var(z_use) < 1e-12:
            return 0.0
        try:
            c = np.corrcoef(z_use[:-lag], z_use[lag:])
            if c.shape == (2, 2) and np.isfinite(c[0, 1]):
                return float(c[0, 1])
            return 0.0
        except Exception:
            return 0.0

    def safe_absacf(arr, lag=1):
        z = np.abs(arr[np.isfinite(arr)])
        if z.size < lag + 1:
            return 0.0
        z_use = _winsorize(z, winsor)
        if np.var(z_use) < 1e-12:
            return 0.0
        try:
            c = np.corrcoef(z_use[:-lag], z_use[lag:])
            if c.shape == (2, 2) and np.isfinite(c[0, 1]):
                return float(c[0, 1])
            return 0.0
        except Exception:
            return 0.0

    def safe_hill(arr, q=0.95):
        z = np.abs(arr[np.isfinite(arr)])
        if z.size == 0:
            return 0.0
        try:
            thr = float(np.quantile(z, q))
        except Exception:
            return 0.0
        # 超额集合
        exc = z[z > thr]
        # 样本下限：至少 10 个或 5%（与旧版口径一致）
        min_samples = max(10, int(0.05 * z.size))
        if exc.size < min_samples:
            return 0.0
        # 防 log(0)：仅在分母上使用极小数保护
        denom = max(thr, np.finfo(np.float64).tiny)
        val = float(np.mean(np.log(exc / denom)))
        # 保底：极端情况下的非有限检查
        return val if np.isfinite(val) else 0.0

    # 组装输出（保持与旧版键一致）
    out = {"Mean": mean_val}
    out.update({f"ACF{lag}": safe_acf(x, lag=int(lag)) for lag in acf_lags})
    out["HillTail"] = safe_hill(x, q=hill_q)

    # 可选扩展键（默认不返回，避免破坏既有 moment_names）
    if include_std:
        out["Std"] = std_val
    for lag in absacf_lags:
        out[f"AbsACF{int(lag)}"] = safe_absacf(x, lag=int(lag))

    return out

# ===================== 2. 核心类定义 =====================
class SensitivityAnalyzer:
    def __init__(self, true_params, delta=None, param_bounds=None):
        self.true_params = np.array(true_params, dtype=float)
        self.delta = delta  # 改为None，使用自动步长
        self.param_bounds = np.asarray(param_bounds) if param_bounds is not None else None
        self.sensitivity_weights = {}

    def compute_at(self, theta_star, stats_func, moment_names, scaling_factors=None, delta=None):
        """
        RAW PSS（本轮口径）：
        - 在"内部参数尺度"上做有限差分（优先中心差分，触边单边）；
        - 【固定步长】优先使用入参 delta；若未提供，则用**固定绝对步长 0.01**：
            - 若存在 self.scale_factor（原→内的尺度因子），取 h_i = 0.01 * self.scale_factor；
            - 否则直接在内部尺度取 h_i = 0.01；
        - 对统计量先按 scaling_factors 做同源标准化，再取每个统计量对参数的 L2 梯度范数 g_j；
        - 返回 RAW 的 g_j（不做 min–max / floor / softmax / top-k / 全局归一）；
        - 若基线/梯度退化，抛异常，让上层 _update_pss_weights 保留上一轮权重。
        """
        grad_tol     = float(getattr(self, "pss_grad_tol", 1e-12))
        max_norm_cap = float(getattr(self, "pss_max_norm_cap", 1e6))
        min_delta    = float(getattr(self, "pss_min_delta", 1e-8))

        theta_star = np.asarray(theta_star, dtype=float)
        p = int(len(theta_star))
        names = list(moment_names)

        # === 参数边界（仅用于触边判断/裁剪） ===
        if (
            getattr(self, "param_bounds", None) is None
            or len(self.param_bounds) != p
            or self.param_bounds.shape[1] != 2
        ):
            raise ValueError("param_bounds 缺失或维度不匹配。")
        low  = self.param_bounds[:, 0].astype(float)
        high = self.param_bounds[:, 1].astype(float)

        # === 固定步长策略（尊重外部 delta；否则固定 0.01） ===
        if delta is None:
            deltas = np.full(p, 0.01, dtype=float)  # 固定 0.01（内部空间）
        else:
            deltas = np.asarray(delta, dtype=float)
            if deltas.ndim == 0:
                deltas = np.full(p, float(deltas))
            if len(deltas) != p:
                raise ValueError(f"delta 维度不匹配（期望 {p}，得到 {len(deltas)}）")

        deltas = np.maximum(deltas.astype(float), min_delta)

        # === 基线统计量（含键完整性检查） ===
        try:
            s_base = stats_func(theta_star)
            # 增强的键检查：提供更详细的错误信息
            missing_keys = [n for n in names if n not in s_base]
            if missing_keys:
                raise KeyError(f"stats_func 缺少统计量: {missing_keys}")
        except Exception as e:
            raise RuntimeError(f"Baseline stats failed at theta_star={theta_star}: {e}")

        # === 与距离同源的标准化 ===
        def stdz(d):
            if scaling_factors is None:
                return {n: float(d[n]) for n in names}
            out = {}
            for n in names:
                c = float(scaling_factors.get(n, 1.0))
                # 增强：检查尺度因子有效性
                if not np.isfinite(c) or c <= 0:
                    c = 1.0
                    warnings.warn(f"Scaling factor for {n} is invalid, using 1.0", RuntimeWarning)
                c = max(c, 1e-8)
                out[n] = float(d[n]) / c
            return out

        s_base_stdz = stdz(s_base)

        # === 差分评估（中心优先，触边改单边） ===
        def safe_stats(theta_vec):
            try:
                s = stats_func(theta_vec)
                # 检查所有必需的统计量是否存在且为有限值
                for n in names:
                    if n not in s:
                        return None
                    if not np.isfinite(s[n]):
                        return None
                return s
            except Exception:
                return None

        grads = {n: np.zeros(p, dtype=float) for n in names}
        any_grad_set = False
        valid_directions = 0  # 新增：统计有效方向数

        for i in range(p):
            dd = float(deltas[i])
            can_minus = (theta_star[i] - dd) >= low[i]
            can_plus  = (theta_star[i] + dd) <= high[i]

            direction_valid = False
            
            if can_minus and can_plus:
                # 中心差分 - 取消clip
                e = np.zeros(p); e[i] = dd
                th_plus  = theta_star + e  # 取消 np.clip
                th_minus = theta_star - e  # 取消 np.clip
                s_plus   = safe_stats(th_plus)
                s_minus  = safe_stats(th_minus)
                if (s_plus is not None) and (s_minus is not None):
                    s_plus_stdz  = stdz(s_plus)
                    s_minus_stdz = stdz(s_minus)
                    denom = 2.0 * dd

                    if getattr(self, "verbose", False):
                        print(f"[PSS-DEBUG] dir={i}, dd={dd:.4e}, theta*={theta_star[i]:.4e}")
                        for n in names:
                            d = s_plus_stdz[n] - s_minus_stdz[n]
                            print(f"    {n}: Δ={d:.4e}")

                    for n in names:
                        diff = s_plus_stdz[n] - s_minus_stdz[n]
                        if np.isfinite(diff) and abs(diff) > grad_tol:
                            grads[n][i] = diff / denom
                            any_grad_set = True
                    direction_valid = True
            elif can_plus:
                # 前向差分 - 取消clip
                e = np.zeros(p); e[i] = dd
                th_plus = theta_star + e  # 取消 np.clip
                s_plus  = safe_stats(th_plus)
                if s_plus is not None:
                    s_plus_stdz = stdz(s_plus)
                    for n in names:
                        diff = s_plus_stdz[n] - s_base_stdz[n]
                        if np.isfinite(diff) and abs(diff) > grad_tol:
                            grads[n][i] = diff / dd
                            any_grad_set = True
                    direction_valid = True

            elif can_minus:
                # 后向差分 - 取消clip
                e = np.zeros(p); e[i] = dd
                th_minus = theta_star - e  # 取消 np.clip
                s_minus  = safe_stats(th_minus)
                if s_minus is not None:
                    s_minus_stdz = stdz(s_minus)
                    for n in names:
                        diff = s_base_stdz[n] - s_minus_stdz[n]
                        if np.isfinite(diff) and abs(diff) > grad_tol:
                            grads[n][i] = diff / dd
                            any_grad_set = True
                    direction_valid = True
            
            if direction_valid:
                valid_directions += 1
        # === 梯度范数 → RAW PSS（直接返回 g_j，不做任何映射/归一） ===
        if not any_grad_set:
            if getattr(self, "verbose", False):
                print(f"[PSS-DEBUG] No valid gradients at theta_star={theta_star}")
                for n in names:
                    v = float(np.linalg.norm(grads[n], ord=2))
                    print(f"    ||grad {n}||_2 = {v:.4e}")
            raise RuntimeError(f"PSS gradients degenerate: no valid gradient components. Valid directions: {valid_directions}/{p}")


        g_raw = {}
        max_val = 0.0
        zero_grads = []  # 新增：记录梯度为0的统计量
        
        for n in names:
            v = float(np.linalg.norm(grads[n], ord=2))
            v = v if np.isfinite(v) else 0.0
            v = min(v, max_norm_cap)
            g_raw[n] = v
            if v > max_val:
                max_val = v
            if v <= grad_tol:
                zero_grads.append(n)

        if max_val < grad_tol:
            raise RuntimeError(f"PSS gradients too small / near-zero. All gradients below {grad_tol}")
        
        # 新增：输出一些诊断信息
        if zero_grads and getattr(self, "verbose", False):
            print(f"[PSS] Warning: {len(zero_grads)} statistics have zero gradient: {zero_grads}")

        self.sensitivity_weights = g_raw.copy()
        return g_raw

    def compute_from_particles(self, particles, stats_func, moment_names, scaling_factors=None, delta=None):
        """
        从上一阶段粒子估计中心点 θ* 并计算 RAW PSS（不平滑）。
        - 期望 particles 处于"内部尺度"（与你的 param_bounds/true_params 一致）；
        - 默认用 'median' 作为中心；可通过 self.pss_center 调整为 'mean'；
        - 自动过滤含非有限值的粒子；若过滤后为空，回退到 self.true_params。
        """

        # 回退：没有粒子
        if particles is None or len(particles) == 0:
            warnings.warn("No particles provided, falling back to true_params for PSS computation", RuntimeWarning)
            theta_star = np.array(self.true_params, dtype=float)
            return self.compute_at(theta_star, stats_func, moment_names, scaling_factors, delta)

        P = np.asarray(particles, dtype=float)
        if P.ndim == 1:
            P = P.reshape(1, -1)
        if P.ndim != 2 or P.shape[1] != len(self.true_params):
            raise ValueError(f"particles 维度不匹配：得到 {P.shape}，期望列数 {len(self.true_params)}")

        # 仅保留数值有效的粒子
        mask = np.all(np.isfinite(P), axis=1)
        P_valid = P[mask]
        n_valid = len(P_valid)
        n_total = len(P)

        if n_valid == 0:
            warnings.warn(f"All {n_total} particles contain non-finite values, falling back to true_params", RuntimeWarning)
            theta_star = np.array(self.true_params, dtype=float)
            return self.compute_at(theta_star, stats_func, moment_names, scaling_factors, delta)

        # 输出有效性统计（可选）
        if n_valid < n_total and getattr(self, "verbose", False):
            print(f"[PSS] Using {n_valid}/{n_total} valid particles for center estimation")

        # 取中心点（逐维 median / mean）
        mode = getattr(self, "pss_center", "median")
        if mode == "median":
            theta_star = np.median(P_valid, axis=0)
        elif mode == "mean":
            theta_star = np.mean(P_valid, axis=0)
        else:
            warnings.warn(f"Unknown pss_center mode '{mode}', falling back to 'median'", RuntimeWarning)
            mode = "median"
            theta_star = np.median(P_valid, axis=0)

        # 检查中心点有效性
        if not np.all(np.isfinite(theta_star)):
            warnings.warn("Computed center point contains non-finite values, falling back to true_params", RuntimeWarning)
            theta_star = np.array(self.true_params, dtype=float)

        # 夹在边界内（避免数值出界）
        if getattr(self, "param_bounds", None) is not None:
            low = self.param_bounds[:, 0].astype(float)
            high = self.param_bounds[:, 1].astype(float)
            theta_star_clipped = np.clip(theta_star, low, high)

            if getattr(self, "verbose", False):
                print("[DEBUG] Particle center computation:")
                print(f"  - Mode: {mode}")
                print(f"  - Valid particles: {n_valid}/{n_total}")
                print(f"  - Raw center (internal, before clip): {theta_star}")
                print(f"  - Param bounds (internal): low={low}, high={high}")

            if not np.allclose(theta_star, theta_star_clipped):
                if getattr(self, "verbose", False):
                    print(f"[PSS] Center point clipped from {theta_star} to {theta_star_clipped}")
                    for i in range(len(theta_star)):
                        if theta_star[i] != theta_star_clipped[i]:
                            print(f"  - Parameter {i}: {theta_star[i]} -> {theta_star_clipped[i]} "
                                  f"(bound: {low[i]} to {high[i]})")
            theta_star = theta_star_clipped

        else:
            if getattr(self, "verbose", False):
                print("[DEBUG] Particle center computation (no bounds):")
                print(f"  - Mode: {mode}")
                print(f"  - Valid particles: {n_valid}/{n_total}")
                print(f"  - Center (internal): {theta_star}")

        return self.compute_at(theta_star, stats_func, moment_names, scaling_factors, delta)

def build_scaling_from_ref_ranges(
    ref_ranges: Dict[str, Dict[str, float]],
    moment_names: List[str],
    s_obs: List[float],
    *,
    obs_weight: float = 0.2,
    default_floor: float = 1e-8,
    floors: Optional[Mapping[str, float]] = None
) -> Dict[str, float]:
    """
    用参考区间构建与距离同源的尺度因子 c_j。
    规则（候选取 max）：{ q95-q05, std(若有), obs_weight*|s_obs|, floor(name), default_floor }
    - 对缺键/坏分位/NaN 做回退；
    - 为相关&尾部统计给更合理的 floor；
    - 对相关系数（ACF/AbsACF）可施加保守上界（避免被极端样本放大尺度）。
    """
    if len(moment_names) != len(s_obs):
        raise ValueError(f"moment_names长度({len(moment_names)})与s_obs长度({len(s_obs)})不一致")

    s_obs = np.asarray(s_obs, dtype=float)

    def _floor_for(name: str) -> float:
        if floors and name in floors:
            return float(floors[name])
        if name.startswith("ACF") or name.startswith("AbsACF"):
            return 2e-2   # 相关类：给到 0.02 的下限，避免尺度退化
        if "Hill" in name:
            return 1e-3   # 尾部类：常接近 0，给轻微下限
        return default_floor

    # 可选：相关类的保守上界，防止 c_j 被异常样本放大（不需要可注释掉）
    def _cap_for(name: str) -> float:
        if name.startswith("ACF") or name.startswith("AbsACF"):
            return 1.0     # 相关系数本就落在 [-1,1]，所以 c_j 不该超过 1 的量级
        return np.inf

    scaling: Dict[str, float] = {}

    for i, name in enumerate(moment_names):
        try:
            obs_val = float(s_obs[i])
            obs_term = 0.0 if not np.isfinite(obs_val) else obs_weight * abs(obs_val)

            rr = ref_ranges.get(name)
            range_term = np.nan
            std_term   = np.nan
            if rr is None:
                warnings.warn(f"参考范围中缺少统计量 '{name}'，使用回退规则", UserWarning)
            else:
                # q区间
                q05 = rr.get("q05", np.nan)
                q95 = rr.get("q95", np.nan)
                try:
                    q05 = float(q05); q95 = float(q95)
                except Exception:
                    q05 = np.nan; q95 = np.nan
                if np.isfinite(q05) and np.isfinite(q95) and (q95 > q05):
                    range_term = q95 - q05
                else:
                    warnings.warn(
                        f"统计量 '{name}' 的分位数无效 (q05={q05}, q95={q95})，使用回退规则",
                        UserWarning
                    )
                # std（若有）
                if "std" in rr:
                    try:
                        std_val = float(rr["std"])
                        if np.isfinite(std_val) and std_val > 0:
                            std_term = std_val
                    except Exception:
                        pass

            candidates = [c for c in (range_term, std_term, obs_term, _floor_for(name), default_floor)
                        if np.isfinite(c) and c > 0]
            c = max(candidates) if candidates else 1.0

            # 相关类尺度上界（可选）
            cap = _cap_for(name)
            if np.isfinite(cap):
                c = min(c, cap)

            if not np.isfinite(c) or c <= 0:
                warnings.warn(f"统计量 '{name}' 的尺度计算为非正/非有限({c})，改用默认1.0", UserWarning)
                c = 1.0

            scaling[name] = float(c)

        except Exception as e:
            warnings.warn(f"统计量 '{name}' 的尺度计算失败: {e}，使用默认1.0", UserWarning)
            scaling[name] = 1.0

    return scaling
def _sim_stats_for_ref_seeded(
    th_internal,
    seed,
    *,
    scale_factor,
    T,
    moment_names,
    param_bounds_orig=None  # 新增：原始尺度边界，可选
):
    """
    顶层可 pickle 的模拟→统计函数（带 seed）：
    - 接收"内部尺度"参数 th_internal 和独立 seed；
    - 还原到原始尺度后，用固定 RNG 模拟，返回按 moment_names 顺序的统计量列表；
    - 任何异常返回全 NaN（便于上游过滤）。
    """
    try:
        import numpy as np  # 保守起见，在函数内引入
        
        # 验证输入参数
        if scale_factor <= 0:
            raise ValueError(f"scale_factor must be positive, got {scale_factor}")
        
        if T <= 0:
            raise ValueError(f"T must be positive, got {T}")
            
        if not moment_names:
            raise ValueError("moment_names cannot be empty")
        
        # 1) 还原到原始尺度
        theta_orig = np.asarray(th_internal, dtype=float) / float(scale_factor)

        # 2) 原始尺度边界（默认与文档一致；也可从外部传入覆盖）
        if param_bounds_orig is None:
            low = np.array([0.0, 0.0, 0.0], dtype=float)
            high = np.array([0.1, 0.2, 0.15], dtype=float)
        else:
            pbo = np.asarray(param_bounds_orig, dtype=float)
            if pbo.ndim != 2 or pbo.shape[1] != 2:
                raise ValueError(f"param_bounds_orig must have shape (n_params, 2), got {pbo.shape}")
            low, high = pbo[:, 0], pbo[:, 1]
        
        # 检查边界有效性
        if not np.all(np.isfinite(low)) or not np.all(np.isfinite(high)):
            raise ValueError("Parameter bounds must be finite")
            
        if np.any(low >= high):
            raise ValueError("Lower bounds must be less than upper bounds")
        
        theta_orig = np.clip(theta_orig, low, high)

        # 3) 模拟 & 统计
        # 确保种子是有效的整数
        try:
            seed_int = int(seed)
        except (ValueError, TypeError):
            seed_int = 42  # 回退到默认种子
            # 在并行环境中避免打印，但可以记录到日志（这里简化处理）
        
        rng = np.random.default_rng(seed_int)
        
        # 检查参数是否在有效范围内
        if np.any(theta_orig < low) or np.any(theta_orig > high):
            raise ValueError(f"Parameters {theta_orig} outside bounds [{low}, {high}]")
        
        sim = simulate_alw(theta_orig, T=int(T), rng=rng)
        
        # 检查模拟结果的有效性
        if sim is None or len(sim) == 0 or not np.all(np.isfinite(sim)):
            raise ValueError("Simulation produced invalid or empty data")
        
        stats = enhanced_summaries(sim)
        
        # 确保返回的统计量顺序和数量正确
        result = []
        for name in moment_names:
            value = stats.get(name, np.nan)
            # 检查统计量值是否有限
            if not np.isfinite(value):
                value = np.nan
            result.append(value)
            
        return result
        
    except Exception as e:
        # 在调试模式下可以记录异常信息，但在生产环境中保持静默
        if getattr(_sim_stats_for_ref_seeded, 'debug', False):
            print(f"_sim_stats_for_ref_seeded failed: {e}")
        return [np.nan] * len(moment_names)

class EnhancedABCSMC:
    # —— 在 EnhancedABCSMC._run_stage(stage) 的最开始调用 —— 
    def _update_pss_weights(self, stage: int):
        """
        计算本阶段的 PSS（Z-space，不平滑），并派生组权重 rho_g。
        console 模式下仅打印权重结果，不生成任何文件。
        """
        # --- PSS ablation switch: use_pss=False -> uniform weights (w_j=1) ---
        if not bool(getattr(self, "use_pss", False)):
            moment_names = list(getattr(self, "moment_names", []))
            self.sensitivity_weights = {n: 1.0 for n in moment_names}
            try:
                self.rho_g = self._calculate_group_weights_rho(self.sensitivity_weights)
            except Exception:
                self.rho_g = None
            print(f"[PSS] Stage {stage}: disabled (use_pss=False) -> uniform weights")
            return

        self.verbose = True
        if hasattr(self, 'analyzer') and self.analyzer is not None:
            self.analyzer.verbose = True

        print(f"[DEBUG] ===== Starting PSS for Stage {stage} =====")
        
        # 新增：显示当前阶段的 epsilon 调度信息
        if hasattr(self, 'eps_schedule') and stage < len(self.eps_schedule):
            current_scale = self.eps_schedule[stage]
            print(f"[PSS] Stage {stage} epsilon scaling factor: {current_scale}")
        elif hasattr(self, 'eps_schedule'):
            current_scale = self.eps_schedule[-1]
            print(f"[PSS] Stage {stage} epsilon scaling factor: {current_scale} (using last value)")
        
        if self.analyzer is None:
            print("[PSS] Analyzer is None -> skip this stage")
            return

        # -------- 共用量 -------- #
        Tlen = int(len(self.y_obs))
        base_seed = int(getattr(self, "pss_seed_base", 12345)) + int(stage)
        scale = float(getattr(self, "scale_factor", 1.0))
        if getattr(self, "param_bounds", None) is None:
            raise ValueError("[PSS] param_bounds is required.")

        # 仅用于触边/打印，可留可删；不影响 delta 的固定口径
        low_orig  = np.asarray(self.param_bounds[:, 0], dtype=float) / scale
        high_orig = np.asarray(self.param_bounds[:, 1], dtype=float) / scale

        # 固定绝对步长 0.01（原始尺度）→ 映射到"内部尺度"
        delta_vec = np.full(int(self.n_params), 0.01 * scale, dtype=float)  # 原始 0.01 × scale_factor → 内部步长

        # 观测统计量映射（按名）
        if isinstance(self.s_obs, dict):
            s_obs_by_name = {n: float(self.s_obs[n]) for n in self.moment_names}
        else:
            s_obs_vec = np.asarray(self.s_obs, dtype=float)
            s_obs_by_name = {n: float(s_obs_vec[i]) for i, n in enumerate(self.moment_names)}

        # -------- 小样本估计当轮 c_j（与距离同口径） -------- #
        def _pilot_cj():
            M_default = int(getattr(self, "v21_batch_M", 1000))
            P = int(min(M_default, 200))
            raw_rows = []
            thetas = np.empty((P, int(self.n_params)), dtype=float)

            prev = self.stage_particles[-1] if (self.stage_particles and len(self.stage_particles[-1]) > 0) else None
            for i in range(P):
                th = self._propose_theta(prev, stage) if prev is not None else \
                    np.random.uniform(self.param_bounds[:, 0], self.param_bounds[:, 1])
                thetas[i] = th

                seed_i = base_seed + 1000 + i
                try:
                    rng = np.random.default_rng(seed_i)
                    sim = simulate_alw(self._scale_down(th), T=Tlen, rng=rng)
                except Exception as e:
                    if getattr(self, "verbose", False):
                        print(f"[_pilot_cj] Simulation failed for seed {seed_i}: {e}")
                    # 创建空的统计量字典作为回退
                    s_sim = {name: np.nan for name in self.moment_names}
                else:
                    s_sim = enhanced_summaries(sim)
                
                row = []
                for name in self.moment_names:
                    s_val = float(s_sim.get(name, np.nan))
                    row.append(abs(s_val - s_obs_by_name[name]))
                raw_rows.append(row)

            raw = np.asarray(raw_rows, dtype=float)
            n_stats = raw.shape[1]
            c_vec = np.empty(n_stats, dtype=float)

            for j in range(n_stats):
                col = raw[:, j]
                col = col[np.isfinite(col)]
                if col.size == 0:
                    c = 1.0
                else:
                    ql = float(np.nanquantile(col, 0.05, method="linear"))
                    qh = float(np.nanquantile(col, 0.95, method="linear"))
                    trimmed = col[(col >= ql) & (col <= qh)]
                    if trimmed.size >= 2:
                        c = float(np.std(trimmed, ddof=1))
                    else:
                        c = 0.0
                    if (not np.isfinite(c)) or (c <= 1e-12):
                        med = float(np.nanmedian(col)) if col.size else 0.0
                        mad = float(np.nanmedian(np.abs(col - med))) if col.size else 0.0
                        c = max(1.4826 * mad, 1e-12)
                c_vec[j] = c

            return {name: float(c_vec[k]) for k, name in enumerate(self.moment_names)}

        try:
            scaling_factors = _pilot_cj()
        except Exception as e:
            print(f"[PSS] stage {stage}: pilot c_j failed: {e} -> keep previous weights/rho_g")
            return

        # -------- CRN：同一 stage 内 θ* 与 ±δ 共享随机流 -------- #
        def create_stats_func(scale_factor, Tlen, seed):
            def stats_func(th):
                th_original = np.asarray(th, dtype=float) / float(scale_factor)
                if getattr(self, "verbose", False):
                    print(f"[DEBUG] stats_func: th={th}, th_original={th_original}")
                try:
                    rng = np.random.default_rng(seed)
                    sim_data = simulate_alw(th_original, T=Tlen, rng=rng)
                except Exception as e:
                    if getattr(self, "verbose", False):
                        print(f"[stats_func] Simulation failed: {e}")
                    # 返回空的统计量字典
                    return {name: np.nan for name in self.moment_names}
                return enhanced_summaries(sim_data)
            return stats_func

        stats_func = create_stats_func(scale, Tlen, base_seed)

        # -------- 计算 PSS（Z-space）并派生 ρ_g -------- #
        prev_omega = getattr(self, "sensitivity_weights", None)
        prev_rho   = getattr(self, "rho_g", None)

        try:
            if stage == 0:
                # 阶段0：预设探索点（原始尺度），不使用真实参数
                theta0_orig = np.asarray(
                    getattr(self, "stage0_center_original", [0.0005, 0.005, 0.05]),
                    dtype=float
                )
                theta0_internal = theta0_orig * scale
                print(f"[PSS] Stage 0: Using preset exploration point {theta0_orig} (original scale)")
                
                omega = self.analyzer.compute_at(
                    theta_star=theta0_internal,
                    stats_func=stats_func,
                    moment_names=self.moment_names,
                    scaling_factors=scaling_factors,
                    delta=delta_vec
                )
                
            else:
                # 阶段≥1：上一阶段通过粒子的稳健中心
                last_particles = self.stage_particles[-1] if (self.stage_particles and len(self.stage_particles[-1]) > 0) else None
                if last_particles is None or len(last_particles) == 0:
                    print(f"[PSS] stage {stage}: no particles from previous stage -> keep previous weights")
                    return
                if getattr(self, "verbose", False):
                    print(f"[DEBUG] ===== Stage {stage} Particle Analysis =====")
                    print(f"[DEBUG] Number of particles from stage {stage-1}: {len(last_particles)}")

                    particles_array = np.asarray(last_particles, dtype=float)
                    print(f"[DEBUG] Particle ranges (internal scale):")
                    for i in range(particles_array.shape[1]):
                        min_val = np.min(particles_array[:, i])
                        max_val = np.max(particles_array[:, i])
                        median_val = np.median(particles_array[:, i])
                        print(f"  Param {i}: min={min_val:.6f}, max={max_val:.6f}, median={median_val:.6f}")

                    print(f"[DEBUG] scaling_factors: {scaling_factors}")    
                omega = self.analyzer.compute_from_particles(
                    particles=last_particles,
                    stats_func=stats_func,
                    moment_names=self.moment_names,
                    scaling_factors=scaling_factors,
                    delta=delta_vec
                )

            if (not omega) or any((not np.isfinite(v)) for v in omega.values()):
                raise ValueError("invalid Z PSS (non-finite)")
            total_raw = float(sum(max(0.0, float(v)) for v in omega.values()))
            if total_raw <= 0.0:
                raise ValueError("Z PSS degenerate: sum <= 0")

            self.sensitivity_weights = {k: float(v) for k, v in omega.items()}

            # -------- 派生 ρ_g -------- #
            if getattr(self, "group_map", None):
                sums_raw = {g: sum(max(0.0, omega.get(m, 0.0)) for m in stats)
                            for g, stats in self.group_map.items()}
                tot_raw = float(sum(sums_raw.values()))
                if tot_raw > 0.0:
                    self.rho_g = {g: (sums_raw[g] / tot_raw) for g in sums_raw}
                else:
                    if prev_rho is not None:
                        self.rho_g = prev_rho
                        print(f"[PSS] stage {stage}: Z PSS totals ~0 -> fallback to previous rho_g")
                    else:
                        G = max(1, len(self.group_map))
                        self.rho_g = {g: 1.0 / G for g in self.group_map}
                        print(f"[PSS] stage {stage}: Z PSS totals ~0 -> fallback to uniform rho_g")

            # -------- 控制台输出 -------- #
            print(f"\n=== [PSS] Stage {stage} Summary ===")
            print(f"PSS configuration: seed={base_seed}, h_i={0.01*scale:.6f} (internal)")

            # 新增：显示 epsilon 基准信息（如果已初始化）
            if hasattr(self, '_eps_base_initialized') and self._eps_base_initialized:
                print(f"Epsilon baseline: initialized (stage 0 batch 0)")
                if stage >= 1 and hasattr(self, 'eps0_base') and self.eps0_base:
                    # 显示当前阶段相对于基准的缩放
                    current_scale = self.eps_schedule[stage] if stage < len(self.eps_schedule) else self.eps_schedule[-1]
                    print(f"Epsilon scaling: {current_scale:.2f} (relative to stage 0 baseline)")

            # 打印完整PSS权重（输出信息层级优化）
            print("Complete PSS weights:")
            for name in self.moment_names:
                weight = self.sensitivity_weights.get(name, 0.0)
                print(f"  {name}: {weight:.6f}")

            # 仍然显示前几名便于快速查看
            topN = 8
            sorted_omega = sorted(self.sensitivity_weights.items(), key=lambda x: -x[1])
            top_str = ", ".join(f"{k}:{v:.6f}" for k, v in sorted_omega[:topN])
            print(f"Top-{topN} moment sensitivities: {top_str}")

            # 打印组权重（判空保护）
            if getattr(self, "rho_g", None):
                print("Group ρ_g:", ", ".join(f"{g}:{v:.6f}" for g, v in self.rho_g.items()))
            
            print("====================================\n")

            # -------- 落盘（仅非 console 模式） -------- #
            if getattr(self, "output_mode", "console") != "console":
                try:
                    self.audit.write_pss_stage_files(stage, self.sensitivity_weights, self.rho_g)
                except Exception as e:
                    print(f"[PSS] write stage files failed: {e}")

        except Exception as e:
            # 增强异常处理（异常处理优先级）
            print(f"[PSS] stage {stage} failed: {e}")
            
            # 渐进式回退机制
            if prev_omega is not None and prev_rho is not None:
                self.sensitivity_weights = prev_omega.copy()
                self.rho_g = prev_rho.copy()
                print(f"[PSS] Fallback to previous stage weights (stage {stage-1})")
            else:
                # 最终回退：均匀权重
                uniform_weight = 1.0 / len(self.moment_names)
                self.sensitivity_weights = {name: uniform_weight for name in self.moment_names}
                
                if getattr(self, "group_map", None):
                    G = len(self.group_map)
                    self.rho_g = {g: 1.0 / G for g in self.group_map}
                
                print(f"[PSS] Final fallback to uniform weights (all moments: {uniform_weight:.6f})")
            return
    def __init__(self, y_obs=None, epsilons=None, n_particles=500, standardization='quantile',
                scale_factor=1.0, true_params=None, param_bounds=None,
                results_dir: str = "results/v0.2",
                output_mode: str = "console",
                master_seed: int = 6):  # 新增：主种子参数
        """
        EnhancedABCSMC 初始化——对齐 group-wise ε + 两段筛选 工作流

        Args:
            master_seed: 主随机种子，用于派生所有其他随机种子
        """

        # —— 随机种子统一管理 —— 
        self.master_seed = int(master_seed)
        # 派生各个组件的种子
        self.obs_seed = self.master_seed          # 观测数据生成种子
        self.abc_seed = self.master_seed + 1      # ABC算法内部随机种子
        self.pss_seed_base = self.master_seed + 1000  # PSS计算种子基准
        
        # 设置全局numpy随机种子（影响所有使用np.random的函数）
        np.random.seed(self.abc_seed)

        # —— 统计量与分组（全程恒定，无"激活/未激活"）——
        self.moment_names = ['Mean', 'ACF1', 'ACF5', 'ACF10', 'ACF25', 'ACF50', 'ACF100', 'HillTail']
        self.group_map = {
            'CORE': ['Mean', 'ACF1'],
            'AUX' : ['ACF10', 'ACF25','ACF5'],
            'TAIL': ['HillTail', 'ACF100', 'ACF50'],
        }
        self.group_names = list(self.group_map.keys())

        # ——（V2.1-lite 默认参数）——
        self.v21_tau0 = 0.80
        self.v21_batch_M = 1000              # 每批粒子数
        self.v21_max_batches = 100           # 最大批次数限制，防止无限循环

        # —— 输出模式 ——（console: 仅打印，不写文件）
        self.output_mode = str(output_mode).lower().strip()
        self.standardization = standardization

        # —— 基础数据与参数校验 / s_obs 等在此完成 —— 
        self._validate_and_init_data(y_obs, epsilons, n_particles, scale_factor, true_params, param_bounds)

        # —— 阶段0 PSS基准点配置 —— 
        # 预设探索点（原始尺度），用于阶段0 PSS计算，可配置覆盖
        self.stage0_center_original = np.asarray(
            getattr(self, "stage0_center_original", [0.0005, 0.005, 0.05]), 
            dtype=float
        )

        # —— epsilon调度机制（新增）——
        # 默认调度表：[1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
        self.eps_schedule = getattr(self, "eps_schedule", [1.0, 0.9, 0.8, 0.7, 0.6, 0.5])
        self.eps0_base = {}                   # 阶段0计算的基准A0阈值
        self._eps_base_initialized = False    # 标记基准是否已初始化

        # —— group-wise ε（分位数口径：只保留 τ 配置）——
        base_tau = float(self.v21_tau0)
        if isinstance(epsilons, dict):
            self.group_tau = {g: float(epsilons.get(g, base_tau)) for g in self.group_names}
        else:
            self.group_tau = {g: base_tau for g in self.group_names}

        # —— PSS 权重 & 组权重（每阶段 RAW 更新） —— 
        self.sensitivity_weights = {}  # per-moment
        self.rho_g = {}                # per-group（Σ_{j∈G_g} w_j）

        # —— 队列与记录 —— 
        self.near_miss_queues = {}
        self.rejection_records = {
            "theta": [], "group_dists": [], "group_eps": [], "failed_groups": [],
            "active_groups": [], "violations": [], "ratios": [], "s_sim": [], "stage": []
        }

        # —— 分阶段统计（键名对齐）——
        self.stage_stats = {
            "total_attempts": [],
            "overall_accept": [],
            "accepted_by_group": [],
            "rejections_by_group": [],
            "near_miss_enqueued_by_group": [],
            "group_eps": [],
            "attempts_by_group": [],
        }

        # —— [2.4.3] 新增：运行元数据和接受结构追踪 —— 
        self.run_meta = {
            "algo_name": "EnhancedABCSMC",
            "algo_version": "2.4.4",
            "theta_case": "unknown",           # 将在运行时根据参数设置
            "rep_id": 1,                       # 重复实验ID
            "seed_data": self.obs_seed,        # 观测数据种子
            "seed_abc": self.abc_seed,         # ABC内部随机种子
            "seed_pss": self.pss_seed_base,    # PSS计算种子
            "n_particles_target": int(n_particles),  # 目标粒子数
            "n_stages": 0,                     # 将在运行时设置
            "M_per_batch": self.v21_batch_M,   # 每批粒子数
            "total_batches": 0,                # 总批次数
            "total_M": 0,                      # 总模拟次数
            "global_accept_rate": 0.0,         # 全局接受率（最终保留样本 / 总模拟）
            "wall_clock_seconds": 0.0,         # 运行时间
            "total_accepted": 0,               # 总接受粒子数（按 stage_particles 统计）
            "total_A2_only": 0,                # 仅通过A2接受的粒子数
            "share_A2_only": 0.0,              # A2-only粒子占比
            "theta_true_original": None,       # 原始尺度真值参数
            # === 新增：Chen & Lux 风格的后验点估计 ===
            "post_mean_original": None,        # 最终阶段后验均值 (原始尺度)
            "post_mean_error": None,           # 后验均值误差 (有真值时才计算)
            "post_mean_sq_error": None,        # 后验均值平方误差 (有真值时才计算)
            "estimation_stage": None,          # 用于估计的阶段索引
        }
        
        # 阶段级接受结构摘要
        self.stage_accept_summary = []  # 每个元素是字典，包含阶段接受结构
        
        # 粒子级标签（与 stage_particles 一一对应）
        self.stage_accept_level = []    # 元素为 ["L0", "L1", "L2"] 的列表
        self.stage_rescue_group = []    # 元素为 ["CORE", "AUX", "TAIL", None] 的列表
        self.stage_batch_id = []        # 元素为批次ID的列表（可选）

        # 运行时间追踪
        self.start_time = None

        # —— 运行缓存 —— 
        self.stage_particles = []
        self.ref_ranges = {}
        self.analyzer = None
        self.max_rejection_records = 1000

        # —— 结果目录 & 审计器（仅控制台）——
        self.results_dir = results_dir
        self.audit = None

        # —— 结果目录创建（非 console 模式）——
        if self.output_mode != "console":
            try:
                import os
                os.makedirs(self.results_dir, exist_ok=True)
                print(f"[INIT] Created results directory: {self.results_dir}")
            except Exception as e:
                print(f"[INIT] Warning: Could not create results directory {self.results_dir}: {e}")

        # 分组顺序（与 group_map 完全一致，便于 .index 与"首次越界组"判定）
        self.active_groups = list(self.group_names)
        
        # 打印种子配置信息
        print(f"[INIT] Random seeds configured - Master: {self.master_seed}, "
            f"Obs: {self.obs_seed}, ABC: {self.abc_seed}, PSS: {self.pss_seed_base}")

    def _validate_and_init_data(self, y_obs, epsilons, n_particles, scale_factor, 
                                true_params, param_bounds):
        """数据验证与基础初始化（按组 ε、全组长期激活、near-miss/拒绝记录、PSS 每阶段计算）"""
        self.n_particles  = int(n_particles)
        self.scale_factor = float(scale_factor)

        # === 1) 参数边界 / 真实参数（内部尺度）===
        if param_bounds is None:
            param_bounds = np.array([[0, 0.1], [0, 0.2], [0, 0.15]], dtype=float)
        pb = np.asarray(param_bounds, dtype=float)
        # 声明传入边界的尺度：'original'（默认）或 'internal'
        bounds_scale = getattr(self, "param_bounds_scale", "original")
        if bounds_scale == "original":
            self.param_bounds = pb * self.scale_factor
        else:  # 'internal'
            self.param_bounds = pb
        self.n_params = self.param_bounds.shape[0]

        # 验证参数边界有效性
        if np.any(self.param_bounds[:, 0] >= self.param_bounds[:, 1]):
            raise ValueError("参数边界无效：下界 >= 上界")

        if true_params is None:
            if bounds_scale == "original":
                tp_orig = np.mean(pb, axis=1)              # 原始尺度
                self.true_params = np.asarray(tp_orig, dtype=float) * self.scale_factor
            else:
                tp_int = np.mean(pb, axis=1)               # 内部尺度
                self.true_params = np.asarray(tp_int, dtype=float)
        else:
            tp = np.asarray(true_params, dtype=float)
            self.true_params = tp * self.scale_factor if bounds_scale == "original" else tp

        # 验证真实参数在边界内
        if not np.all((self.true_params >= self.param_bounds[:, 0]) & 
                    (self.true_params <= self.param_bounds[:, 1])):
            warnings.warn("真实参数不在参数边界内，将在运行时裁剪", RuntimeWarning)

        # === 2) 观测数据：默认用 ALW（同源）或使用外部提供的 y_obs ===
        T_emp_cfg = int(getattr(self, "T_emp", getattr(self, "T", 2000)))
        T_emp = max(120, T_emp_cfg)

        if y_obs is not None:
            self.y_obs = np.asarray(y_obs, dtype=float).ravel()  # 确保是一维向量
            # 记录元数据（外部数据）
            self.obs_meta = {"source": "external", "theta_true_original": "unknown"}
        else:
            # 可选覆盖：obs_theta_orig（原始尺度真值）；否则用内部真参缩放回原始尺度
            theta_true_orig = getattr(self, "obs_theta_orig", None)
            if theta_true_orig is None:
                theta_true_orig = self._scale_down(self.true_params)  # 内→原
            
            # 验证 theta_true_orig 的有效性
            theta_true_orig = np.asarray(theta_true_orig, dtype=float)
            if theta_true_orig.size != 3:
                raise ValueError(f"观测参数 theta_true_orig 必须是3个元素，得到 {theta_true_orig.size}")
            
            obs_seed = int(getattr(self, "obs_seed", 42))
            try:
                rng = np.random.default_rng(obs_seed)
                self.y_obs = simulate_alw(theta_true_orig, T=T_emp, rng=rng)
            except TypeError:
                np.random.seed(obs_seed)
                self.y_obs = simulate_alw(theta_true_orig, T=T_emp)
            except Exception as e:
                raise RuntimeError(f"观测数据生成失败: {e}")
            
            # 记录元数据（内部生成）
            self.obs_meta = {
                "source": "ALW", 
                "seed": obs_seed,
                "theta_true_orig": theta_true_orig.tolist(),
                "T": T_emp
            }

        # 健全性检查
        if self.y_obs.size < 120:
            raise ValueError(f"内部生成/传入的 y_obs 长度过短({self.y_obs.size})，应>=120")
        if not np.all(np.isfinite(self.y_obs)):
            raise ValueError("y_obs 存在非有限数值")

        # === 3) 观测统计量（按 moment_names 顺序）===
        # 兜底：与 README 默认列表一致（若外部尚未设置）
        if not hasattr(self, "moment_names") or not self.moment_names:
            self.moment_names = ['Mean','ACF1','ACF5','ACF10','ACF25','ACF50','ACF100','HillTail']
        
        try:
            stats_dict = enhanced_summaries(self.y_obs)
            self.s_obs = [stats_dict.get(name, np.nan) for name in self.moment_names]
            
            # 检查统计量有效性
            nan_stats = [name for i, name in enumerate(self.moment_names) 
                        if not np.isfinite(self.s_obs[i])]
            if nan_stats:
                warnings.warn(f"观测统计量包含非有限值: {nan_stats}", RuntimeWarning)
        except Exception as e:
            raise RuntimeError(f"观测统计量计算失败: {e}")

        # === 4) 组配置：所有组长期激活 ===
        if not hasattr(self, "group_map") or not isinstance(self.group_map, dict) or len(self.group_map) == 0:
            raise ValueError("group_map 未设置或为空")
        
        # 验证组配置完整性
        all_grouped_stats = set()
        for stats in self.group_map.values():
            all_grouped_stats.update(stats)
        
        missing_stats = set(self.moment_names) - all_grouped_stats
        if missing_stats:
            warnings.warn(f"以下统计量未分组: {missing_stats}", RuntimeWarning)
        
        self.active_groups = list(self.group_map.keys())

        # === 5) 组阈值配置（非 schedule；每阶段由分位数重算）===
        if epsilons is None:
            self.group_eps_init = {g: float('inf') for g in self.group_map}
        else:
            if not isinstance(epsilons, dict):
                raise ValueError("epsilons 必须是 dict（键为组名，值为标量）或 None")
            
            # 验证 epsilons 键的有效性
            invalid_groups = set(epsilons.keys()) - set(self.group_map.keys())
            if invalid_groups:
                warnings.warn(f"epsilons 包含未知组名: {invalid_groups}", RuntimeWarning)
            
            self.group_eps_init = {
                g: float(epsilons[g]) if g in epsilons else float('inf')
                for g in self.group_map
            }

        # 当前阶段运行用的 ε_g（每阶段开始后会用当批组距分布的分位数覆盖）
        self.current_group_eps = dict(self.group_eps_init)

        # 接受目标（分位数阈值），例如前 80% 通过：ε_g = Quantile(D_g, τ)
        self.tau_target = float(getattr(self, "v21_tau0", 0.80))
        
        # 验证 tau_target 有效性
        if not (0.0 < self.tau_target <= 1.0):
            raise ValueError(f"tau_target 必须在 (0, 1] 范围内，得到 {self.tau_target}")

    def _v21_group_distances(self, distance_row, pss_weights=None):
        """
        PSS 加权组距（符合 README v0.2 规范）：
        D_g^PSS(θ) = (Σ_{j∈G_g} w_j · d_j) / (Σ_{j∈G_g} w_j)
        
        注意：组权重 ρ_g 在阶段初始化时已计算并固定，不应在此函数中重复计算
        
        Parameters:
        - distance_row: list/ndarray，与 self.moment_names 对齐的逐统计量距离 d_j
        - pss_weights: dict/array，PSS 权重 w_j（阶段固定）
        
        Returns:
        - group_dists: 各组距离 {group_name: D_g}
        """
        # d_j 对齐到统计量名
        name_to_dist = dict(zip(self.moment_names, map(float, distance_row)))
        
        # 处理 PSS 权重（符合 README 异常回退）
        if pss_weights is None:
            pss_weights = getattr(self, "sensitivity_weights", None)  # 从阶段固定的 PSS 读取
        
        # 如果权重不可用，使用均匀权重（1.0）
        if pss_weights is None:
            pss_weights = {m: 1.0 for m in self.moment_names}
            if getattr(self, "verbose", False):
                print("[_v21_group_distances] WARNING: Using uniform weights as PSS weights not available")
        elif isinstance(pss_weights, (list, np.ndarray)):
            # 如果是数组，需校验长度再转换为字典；否则回退均匀
            if len(pss_weights) == len(self.moment_names):
                pss_weights = dict(zip(self.moment_names, pss_weights))
            else:
                if getattr(self, "verbose", False):
                    print("[_v21_group_distances] WARNING: weight length mismatch -> using uniform weights")
                pss_weights = {m: 1.0 for m in self.moment_names}
        elif not isinstance(pss_weights, dict):
            # 如果既不是数组也不是字典，回退到均匀权重
            pss_weights = {m: 1.0 for m in self.moment_names}
            if getattr(self, "verbose", False):
                print("[_v21_group_distances] WARNING: Invalid PSS weights type -> using uniform weights")
        
        # 规范化权重：转 float、非负、有限；其余按 0 处理
        w_by_name = {}
        for m in self.moment_names:
            w = float(pss_weights.get(m, 0.0))
            if (not np.isfinite(w)) or (w < 0.0):
                w = 0.0
            w_by_name[m] = w

        group_dists = {}
        
        for group_name, stat_names in self.group_map.items():
            # 计算组内加权距离
            numerator, denominator = 0.0, 0.0
            
            for stat_name in stat_names:
                d_j = float(name_to_dist.get(stat_name, np.inf))
                w_j = w_by_name.get(stat_name, 0.0)
                
                if np.isfinite(d_j) and w_j > 0.0:
                    numerator += w_j * d_j
                    denominator += w_j
            
            # 组距计算（符合 README 5.1）
            if denominator > 0.0:
                group_dists[group_name] = numerator / denominator
            else:
                # 回退：组内均匀权重（符合 README 5.0）
                uniform_numerator = 0.0
                valid_count = 0
                
                for stat_name in stat_names:
                    d_j = float(name_to_dist.get(stat_name, np.inf))
                    if np.isfinite(d_j):
                        uniform_numerator += d_j
                        valid_count += 1
                
                if valid_count > 0:
                    group_dists[group_name] = uniform_numerator / valid_count
                else:
                    group_dists[group_name] = float('inf')
        
        return group_dists
    def _calculate_group_weights_rho(self, pss_weights):
        """
        计算组权重 ρ_g（符合 README 5.0）：
        ρ_g = (Σ_{j∈G_g} w_j) / (Σ_j w_j)
        
        异常回退：分母为 0 或计算失败时，保留上一轮 ρ_g；
        无历史值则不放宽（τ_relax(g) = τ_0）
        """
        if pss_weights is None:
            return None
            
        if isinstance(pss_weights, (list, np.ndarray)):
            pss_weights = dict(zip(self.moment_names, pss_weights))
        
        # 计算总权重
        total_weight = sum(max(0.0, pss_weights.get(m, 0.0)) for m in self.moment_names)
        
        group_weights_rho = {}
        
        if total_weight > 0:
            for group_name, stat_names in self.group_map.items():
                group_weight = sum(max(0.0, pss_weights.get(stat_name, 0.0)) for stat_name in stat_names)
                group_weights_rho[group_name] = group_weight / total_weight
        else:
            # 异常回退：使用上一轮权重或均匀权重
            if hasattr(self, 'group_weights_rho') and self.group_weights_rho is not None:
                group_weights_rho = self.group_weights_rho
                print("[_calculate_group_weights_rho] Using previous round ρ_g as fallback")
            else:
                # 无历史值，不放宽（均匀权重）
                uniform_weight = 1.0 / len(self.group_map)
                group_weights_rho = {g: uniform_weight for g in self.group_map.keys()}
                print("[_calculate_group_weights_rho] Using uniform ρ_g as fallback")
        
        return group_weights_rho
    def _v21_quantile(self, values, q, fallback=None):
        """
    安全分位：
      - 过滤 NaN/Inf
      - 空样本时返回 fallback（默认 NaN，让上层决定策略）
      - q ∈ [0, 1] 裁剪
        """
        arr = np.asarray(values, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return fallback if fallback is not None else np.nan

        q_clipped = float(np.clip(q, 0.0, 1.0))
    # 若你的 NumPy >= 1.22，可用 method='linear'
        return float(np.nanquantile(arr, q_clipped, method='linear'))

    # === 新增：添加尺度转换方法 ===
    def _scale_down(self, params):
        """将内部放大参数转换为模拟使用的原始尺度"""
        return np.array(params) / self.scale_factor

    def _scale_up(self, params):
        """将原始尺度参数转换为内部使用的大尺度"""
        return np.array(params) * self.scale_factor

    def attach_analyzer(self, analyzer):
         """挂载PSS分析器"""
         self.analyzer = analyzer
    

    def _compute_reference_ranges(self, n_sim=1000):
        T = int(len(self.y_obs))
        low = self.param_bounds[:, 0]
        high = self.param_bounds[:, 1]
        moment_names = list(self.moment_names)

        sim_func = partial(_sim_stats_for_ref_seeded,
                        scale_factor=self.scale_factor,
                        T=T,
                        moment_names=moment_names)

        acc = {name: {"sum":0.0,"sq_sum":0.0,"count":0,
                    "q05_estimates":[], "q95_estimates":[]}
            for name in moment_names}

        chunk_size = 500
        base_ss = np.random.SeedSequence(20251023)

        try:
            with concurrent.futures.ProcessPoolExecutor() as ex:
                for start in range(0, n_sim, chunk_size):
                    end = min(start + chunk_size, n_sim)
                    m = end - start
                    thetas = np.random.uniform(low=low, high=high, size=(m, self.n_params))
                    seeds_ss = base_ss.spawn(m)
                    seeds = [int(ss.generate_state(1)[0]) for ss in seeds_ss]

                    stats_list = list(ex.map(sim_func, thetas, seeds, chunksize=64))
                    stats_arr = np.asarray(stats_list, float)  # (m, n_stats)

                    for j, name in enumerate(moment_names):
                        vals = stats_arr[:, j]
                        vals = vals[np.isfinite(vals)]
                        if vals.size == 0: 
                            continue
                        acc[name]["sum"]     += float(np.sum(vals))
                        acc[name]["sq_sum"]  += float(np.sum(vals*vals))
                        acc[name]["count"]   += int(vals.size)
                        acc[name]["q05_estimates"].append(
                            float(np.nanquantile(vals, 0.05, method="linear")))
                        acc[name]["q95_estimates"].append(
                            float(np.nanquantile(vals, 0.95, method="linear")))
        except Exception as e:
            warnings.warn(f"并行参考区间失败，改串行: {e}")
            for start in range(0, n_sim, chunk_size):
                end = min(start + chunk_size, n_sim)
                m = end - start
                thetas = np.random.uniform(low=low, high=high, size=(m, self.n_params))
                seeds_ss = base_ss.spawn(m)
                seeds = [int(ss.generate_state(1)[0]) for ss in seeds_ss]
                stats_list = [sim_func(th, seeds[i]) for i, th in enumerate(thetas)]
                stats_arr = np.asarray(stats_list, float)
                for j, name in enumerate(moment_names):
                    vals = stats_arr[:, j]
                    vals = vals[np.isfinite(vals)]
                    if vals.size == 0: 
                        continue
                    acc[name]["sum"]     += float(np.sum(vals))
                    acc[name]["sq_sum"]  += float(np.sum(vals*vals))
                    acc[name]["count"]   += int(vals.size)
                    acc[name]["q05_estimates"].append(
                        float(np.nanquantile(vals, 0.05, method="linear")))
                    acc[name]["q95_estimates"].append(
                        float(np.nanquantile(vals, 0.95, method="linear")))

        result = {}
        for name, d in acc.items():
            n = d["count"]
            if n == 0:
                result[name] = {"mean": np.nan, "std": np.nan, "q05": np.nan, "q95": np.nan}
                continue
            mean = d["sum"] / n
            var  = max((d["sq_sum"] / n) - mean**2, 0.0)
            std  = float(np.sqrt(var))
            q05  = float(np.median(d["q05_estimates"])) if d["q05_estimates"] else np.nan
            q95  = float(np.median(d["q95_estimates"])) if d["q95_estimates"] else np.nan
            if n < 100:
                warnings.warn(f"[ref_ranges] {name}: 样本仅 n={n}，分位可能不稳。", RuntimeWarning)
            result[name] = {"mean": float(mean), "std": std, "q05": q05, "q95": q95}

        return result

    def _update_reference_ranges(self, stage_particles, min_samples: int = 30):
        """
        使用上一阶段接受的粒子更新参考区间（q05/q95/mean/std）。
        - 输入的 stage_particles 处于"内部放大尺度"，在 worker 中会自动 /scale_factor 还原为原始尺度；
        - simulate_alw 仅接受原始尺度（dt=1），与当前口径一致；
        - 对每个统计量仅在有限值上汇总；样本不足则回退到已有 self.ref_ranges（或提供默认）。
        """
        # 空输入直接返回现有参考区间（不更新）
        if stage_particles is None or len(stage_particles) == 0:
            return dict(self.ref_ranges) if hasattr(self, 'ref_ranges') and self.ref_ranges else {}

        T = int(len(self.y_obs))
        moment_names = list(self.moment_names)
        # 兜底：scale_factor 缺失时按 1.0 处理
        sf = float(getattr(self, "scale_factor", 1.0))

        # 顶层可pickle的模拟→统计函数（内部统一做尺度还原）
        sim_func = partial(
            _sim_stats_for_ref,
            scale_factor=sf,
            T=T,
            moment_names=moment_names,
        )

        # 并行计算每个粒子的统计量
        stats_list = []
        try:
            with concurrent.futures.ProcessPoolExecutor() as executor:
                # 转 list 避免某些平台/后端对 ndarray 迭代的 pickling 小坑
                stats_list = list(executor.map(sim_func, list(stage_particles), chunksize=64))
        except Exception as e:
            print(f"[update_ref_ranges] Parallel execution failed: {e}, falling back to serial")
            # 串行回退
            stats_list = [sim_func(particle) for particle in stage_particles]

        stats_arr = np.asarray(stats_list, dtype=float)  # (n_particles, n_stats)

        new_ranges = {}
        for j, name in enumerate(moment_names):
            vals = stats_arr[:, j]
            vals = vals[np.isfinite(vals)]  # 只保留有限值

            if vals.size < min_samples:
                # 样本不足：维持原有结构与尺度
                existing_range = {}
                if hasattr(self, 'ref_ranges') and self.ref_ranges and name in self.ref_ranges:
                    existing_range = self.ref_ranges[name]
                else:
                    # 默认参考区间
                    existing_range = {"mean": 0.0, "std": 1.0, "q05": 0.0, "q95": 1.0}
                
                new_ranges[name] = existing_range
                if getattr(self, "verbose", False):
                    print(f"[update_ref_ranges] Insufficient samples for {name}: {vals.size}/{min_samples}, using existing range")
                continue

            try:
                mean = float(np.mean(vals))
                std = float(np.std(vals))
                # 与前文保持一致的分位实现（method="linear"）
                q05 = float(np.quantile(vals, 0.05, method="linear"))
                q95 = float(np.quantile(vals, 0.95, method="linear"))
                
                # 检查计算结果的合理性
                if not (np.isfinite(mean) and np.isfinite(std) and np.isfinite(q05) and np.isfinite(q95)):
                    raise ValueError("Computed range contains non-finite values")
                # 保护：极端情况下 std 不能为 0（下游若用到会更安全）
                if std <= 1e-12:
                    std = 1e-12
                    
                new_ranges[name] = {"mean": mean, "std": std, "q05": q05, "q95": q95}
                
            except Exception as e:
                if getattr(self, "verbose", False):
                    print(f"[update_ref_ranges] Error computing range for {name}: {e}")
                # 回退到现有参考区间
                if hasattr(self, 'ref_ranges') and self.ref_ranges and name in self.ref_ranges:
                    new_ranges[name] = self.ref_ranges[name]
                else:
                    new_ranges[name] = {"mean": 0.0, "std": 1.0, "q05": 0.0, "q95": 1.0}

        return new_ranges
    def _propose_theta(self, accepted, stage):
        """智能参数提议：KDE避让(可选) + 协方差随机游走 + 兜底均匀采样"""
        lower = self.param_bounds[:, 0]
        upper = self.param_bounds[:, 1]
        d = self.n_params

    # ---------- 1) KDE 避让高拒绝区域（只在数据足够时启用） ----------
    # 防止 self.rejection_records 不存在或字段缺失
        rej_list = getattr(self, "rejection_records", {}).get("theta", [])
        try:
            rejected = np.asarray(rej_list[-1000:], dtype=float)  # 只取最近1000个
            if rejected.ndim == 1:
                rejected = rejected.reshape(-1, d)
        # 过滤非有限
            if rejected.size > 0:
                rejected = rejected[np.all(np.isfinite(rejected), axis=1)]
        except Exception:
            rejected = np.empty((0, d), dtype=float)

    # 经验上至少需要 d+5 个样本，越多越稳
        if rejected.shape[0] >= max(d + 5, 200):
            try:
                kde = gaussian_kde(rejected.T)  # 形状 (d, n_samples)
                log_densities = kde.logpdf(rejected.T)  # (n_samples,)
                threshold = np.quantile(log_densities, 0.25)  # 25%分位阈值

                for _ in range(64):  # 小范围尝试，避免过多开销
                    candidate = np.random.uniform(lower, upper)
                # 注意：gaussian_kde 输入需要 (d, n_points)
                    log_prob = float(kde.logpdf(np.atleast_1d(candidate)))
                    if log_prob < threshold:
                        return np.clip(candidate, lower, upper)
            except Exception as e:
            # 静默或按需打印
                if getattr(self, "verbose", False):
                    print(f"KDE避让失败: {e}")

    # ---------- 2) 协方差随机游走 ----------
        A = np.asarray(accepted, dtype=float)
        if A.ndim == 1:
            A = A.reshape(-1, d)
        if A.size > 0:
        # 过滤非有限
            A = A[np.all(np.isfinite(A), axis=1)]

    # 需要的最小样本：≥ d+2 更稳（比简单的 >10 更合理）
        if A.shape[0] >= max(d + 2, 10):
            try:
                cov = np.cov(A, rowvar=False)
            # 正则化：数值稳定
                cov = cov + 1e-6 * np.eye(d)
                try:
                    L = np.linalg.cholesky(cov)
                except np.linalg.LinAlgError:
                    eigvals, eigvecs = np.linalg.eigh(cov)
                    L = eigvecs @ np.diag(np.sqrt(np.maximum(eigvals, 1e-12)))

            # 选择中心点（随机挑一个已接受粒子）
                center = A[np.random.randint(A.shape[0])]

            # 步长：随阶段衰减，但给出较小下限，避免过早停滞
                step_size = max(0.05, 0.25 * (0.85 ** stage))
                new_theta = center + step_size * (L @ np.random.randn(d))

                return np.clip(new_theta, lower, upper)
            except Exception as e:
                if getattr(self, "verbose", False):
                    print(f"协方差提议失败: {e}")

    # ---------- 3) 兜底：均匀采样 ----------
        return np.clip(np.random.uniform(lower, upper), lower, upper)
    def run(self, n_stages=None, M=None, update_ref_ranges=True):
        """
        顶层调度（console 版本）：
        - console 模式下仅打印阶段摘要，不生成任何文件。
        - 每轮固定调用 _update_pss_weights(stage)，再执行 _run_stage。
        - 阶段数默认与 eps_schedule 对齐

        修改：支持动态批次，确保每个阶段收集至少 n_target 个粒子
        修改：Stage 0 严格保持串行；Stage ≥ 1 可选并行化 batch_provider 内的 sim+stats
        返回：最后一轮的粒子（内部尺度）
        """
        import time
        import warnings
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing
        from functools import partial

        # === [2.4.3] 记录运行开始时间 ===
        self.start_time = time.time()

        # === 阶段数对齐逻辑：优先使用 eps_schedule 长度 ===
        if n_stages is None:
            n_stages = len(self.eps_schedule)
            print(f"[RUN] 使用 eps_schedule 长度作为阶段数: {n_stages}")
        else:
            n_stages = int(n_stages)
            if n_stages > len(self.eps_schedule):
                warnings.warn(
                    f"n_stages({n_stages}) > eps_schedule长度({len(self.eps_schedule)})，"
                    f"后续阶段将使用最后一个epsilon缩放因子 {self.eps_schedule[-1]}",
                    RuntimeWarning,
                )
            elif n_stages < len(self.eps_schedule):
                print(
                    f"[RUN] 注意: n_stages({n_stages}) < eps_schedule长度({len(self.eps_schedule)})，"
                    f"将只运行前{n_stages}个阶段"
                )

        # === 基础批量与批次数 ===
        if M is None:
            M = int(getattr(self, "v21_batch_M", 1000))

        # === 准备基础量 ===
        d = int(self.n_params)
        T = int(len(self.y_obs))
        moment_names = list(self.moment_names)

        # 观测统计量按名访问
        if isinstance(self.s_obs, dict):
            s_obs_by_name = {n: float(self.s_obs[n]) for n in moment_names}
        else:
            s_obs_vec = np.asarray(self.s_obs, dtype=float)
            s_obs_by_name = {n: float(s_obs_vec[i]) for i, n in enumerate(moment_names)}

        # === [2.4.3] 清空阶段记录（包括新增的标签列表）===
        self.stage_particles = []
        self.stage_accept_level = []
        self.stage_rescue_group = []
        self.stage_batch_id = []
        self.stage_accept_summary = []

        # === [2.4.3] 初始化运行计数器 ===
        total_batches = 0
        total_M_simulated = 0
        total_accepted_all_stages = 0
        total_A2_only_all_stages = 0

        # === [新增] 并行执行器管理（注意：Stage 0 不会使用）===
        executor = None
        parallel_workers = int(getattr(self, "v21_parallel_workers", 1))
        use_parallel_simulation = bool(getattr(self, "use_parallel_simulation", True))

        if n_stages > 1 and parallel_workers > 1 and use_parallel_simulation:
            try:
                parallel_workers = min(parallel_workers, multiprocessing.cpu_count())
                if parallel_workers > 1:
                    executor = ProcessPoolExecutor(max_workers=parallel_workers)
                    print(f"[RUN] 创建进程池: {parallel_workers}个工作进程")
            except Exception as e:
                print(f"[RUN] 创建进程池失败，回退到串行: {e}")
                executor = None
                parallel_workers = 1

        # 打印 epsilon 调度信息
        eps_schedule_info = ", ".join(
            f"{s:.2f}" for s in self.eps_schedule[: min(8, len(self.eps_schedule))]
        )
        if len(self.eps_schedule) > 8:
            eps_schedule_info += f"... (共{len(self.eps_schedule)}个阶段)"

        print(
            f"\n=== [RUN START] total stages={n_stages}, eps_schedule=[{eps_schedule_info}], "
            f"particles per batch={M}, output_mode={self.output_mode} ===\n"
        )

        try:
            for stage in range(int(n_stages)):
                # === 每个阶段开始时重置批次计数器（仅用于并行分支的seed编码）===
                self._batch_counter = 0

                print(f"\n--- Stage {stage} start ---")

                # 显示当前阶段的目标粒子数
                n_target = self.run_meta.get("n_particles_target", 2000)
                print(f"[RUN] Stage {stage} target: collect at least {n_target} particles (dynamic batches)")

                # 显示当前阶段的 epsilon 缩放因子
                if stage < len(self.eps_schedule):
                    current_scale = self.eps_schedule[stage]
                    print(f"[RUN] Stage {stage} epsilon 缩放因子: {current_scale}")
                else:
                    current_scale = self.eps_schedule[-1]
                    print(f"[RUN] Stage {stage} epsilon 缩放因子: {current_scale} (使用最后一个值)")

                # 显示最大批次数限制
                max_batches = getattr(self, "v21_max_batches", 100)
                print(f"[RUN] Stage {stage} 最大批次数限制: {max_batches}")

                # === 1) 阶段初始化：计算当轮 PSS ===
                use_pss = bool(getattr(self, "use_pss", False))
                if use_pss:
                    try:
                        self._update_pss_weights(stage)
                    except Exception as e:
                        print(f"[run] stage {stage} PSS update error (kept previous): {e}")
                else:
                    # no-PSS: 统一权重 w_j = 1，并按组内统计量数量归一化得到 rho_g（A 方案）
                    self.sensitivity_weights = {n: 1.0 for n in moment_names}
                    try:
                        self.rho_g = self._calculate_group_weights_rho(self.sensitivity_weights)
                    except Exception as e:
                        print(f"[run] stage {stage} rho_g init failed under no-PSS: {e}")
                    print(f"[run][stage {stage}] PSS disabled -> uniform weights (w_j=1; rho_g by group size)")

                # === 2) 验证 PSS 权重 ===
                pss_weights_stage = getattr(self, "sensitivity_weights", None)
                if not (isinstance(pss_weights_stage, dict) and len(pss_weights_stage) == len(moment_names)):
                    print(f"[run][stage {stage}] WARNING: sensitivity_weights missing -> uniform this stage")
                    pss_weights_stage = {n: 1.0 for n in moment_names}
                    # keep class state consistent under fallback
                    self.sensitivity_weights = pss_weights_stage
                    try:
                        self.rho_g = self._calculate_group_weights_rho(pss_weights_stage)
                    except Exception:
                        self.rho_g = None
                    print(f"[run][stage {stage}] PSS fallback -> uniform weights (w_j=1; rho_g by group size)")
                    # 同步回写，保持日志/元数据与实际使用一致；rho_g 按 A 方案（组内统计量数量归一化）
                    self.sensitivity_weights = pss_weights_stage
                    try:
                        self.rho_g = self._calculate_group_weights_rho(pss_weights_stage)
                    except Exception:
                        pass

                # === 3) 批生成器：仅并行化 sim+stats；其余逻辑保持不变 ===
                def batch_provider():
                    thetas = np.empty((M, d), dtype=float)
                    per_theta_sstats = []
                    raw_dist_rows = []

                    prev = (
                        self.stage_particles[-1]
                        if (self.stage_particles and len(self.stage_particles[-1]) > 0)
                        else None
                    )

                    # 只在 stage >= 1 且 executor 可用时并行；Stage 0 永远串行
                    use_parallel = (stage >= 1 and executor is not None and use_parallel_simulation)

                    if not use_parallel:
                        # === 串行路径：严格保持“提议-模拟-统计-距离”的顺序，确保和旧版一致 ===
                        for i in range(M):
                            th = (
                                self._propose_theta(prev, stage)
                                if prev is not None
                                else np.random.uniform(
                                    self.param_bounds[:, 0], self.param_bounds[:, 1]
                                )
                            )
                            thetas[i] = th

                            try:
                                sim = simulate_alw(self._scale_down(th), T=T)
                                s_sim = enhanced_summaries(sim)
                            except Exception as e:
                                if getattr(self, "verbose", False):
                                    print(f"[batch_provider] Simulation failed for theta {th}: {e}")
                                s_sim = {name: np.nan for name in moment_names}

                            per_theta_sstats.append(s_sim)

                            dist_raw = []
                            for name in moment_names:
                                s_val = float(s_sim.get(name, np.nan))
                                s_obs_val = s_obs_by_name[name]
                                dist_raw.append(abs(s_val - s_obs_val))
                            raw_dist_rows.append(dist_raw)

                    else:
                        # === 并行路径：保持batch为最小单元；仅把粒子级 sim+stats 并行 ===
                        for i in range(M):
                            th = (
                                self._propose_theta(prev, stage)
                                if prev is not None
                                else np.random.uniform(
                                    self.param_bounds[:, 0], self.param_bounds[:, 1]
                                )
                            )
                            thetas[i] = th

                        # 领取本次 batch_call_id（先占号再执行，避免异常导致重复）
                        batch_call_id = int(getattr(self, "_batch_counter", 0))
                        self._batch_counter = batch_call_id + 1

                        if getattr(self, "verbose", False):
                            print(f"[Stage {stage} Batch {batch_call_id}] 并行 sim+stats: M={M}, workers={parallel_workers}")

                        scale_factor = float(self.scale_factor)
                        param_bounds_orig = None
                        if hasattr(self, "param_bounds") and self.param_bounds is not None:
                            param_bounds_orig = self.param_bounds / scale_factor

                        # === 可复现的seed编码：stage + batch + i ===
                        base_seed = int(getattr(self, "abc_seed", 0))
                        STAGE_STRIDE = 1_000_000_000  # 1e9
                        BATCH_STRIDE = 1_000_000      # 1e6 (>> M)
                        seeds = [
                            base_seed + stage * STAGE_STRIDE + batch_call_id * BATCH_STRIDE + i
                            for i in range(M)
                        ]

                        sim_func = partial(
                            _sim_stats_for_ref_seeded,
                            scale_factor=scale_factor,
                            T=T,
                            moment_names=moment_names,
                            param_bounds_orig=param_bounds_orig,
                        )

                        chunksize = max(1, M // (parallel_workers * 4))

                        try:
                            stats_results = list(
                                executor.map(sim_func, thetas, seeds, chunksize=chunksize)
                            )
                            for stats_vals in stats_results:
                                s_sim = dict(zip(moment_names, stats_vals))
                                per_theta_sstats.append(s_sim)

                        except Exception as e:
                            # 并行失败：回退到串行（本batch内），保证程序可继续跑完
                            print(f"[Stage {stage} Batch {batch_call_id}] 并行失败 -> 串行回退: {e}")
                            per_theta_sstats = []
                            for i in range(M):
                                th = thetas[i]
                                try:
                                    sim = simulate_alw(self._scale_down(th), T=T)
                                    s_sim = enhanced_summaries(sim)
                                except Exception as e2:
                                    if getattr(self, "verbose", False):
                                        print(f"[batch_provider] Simulation failed for theta {th}: {e2}")
                                    s_sim = {name: np.nan for name in moment_names}
                                per_theta_sstats.append(s_sim)

                        # 计算原始距离矩阵（与原逻辑一致）
                        for i in range(len(per_theta_sstats)):
                            s_sim = per_theta_sstats[i]
                            dist_raw = []
                            for name in moment_names:
                                s_val = float(s_sim.get(name, np.nan))
                                s_obs_val = s_obs_by_name[name]
                                dist_raw.append(abs(s_val - s_obs_val))
                            raw_dist_rows.append(dist_raw)

                    # === 后续计算：c_vec + 组距离（保持不变）===
                    raw = np.asarray(raw_dist_rows, dtype=float)
                    n_stats = raw.shape[1]

                    c_vec = np.empty(n_stats, dtype=float)
                    for j in range(n_stats):
                        col = raw[:, j]
                        col = col[np.isfinite(col)]
                        if col.size == 0:
                            c = 1.0
                        else:
                            ql = float(np.nanquantile(col, 0.05, method="linear"))
                            qh = float(np.nanquantile(col, 0.95, method="linear"))
                            trimmed = col[(col >= ql) & (col <= qh)]
                            if trimmed.size >= 2:
                                c = float(np.std(trimmed, ddof=1))
                            else:
                                c = 0.0
                            if (not np.isfinite(c)) or (c <= 1e-12):
                                med = float(np.nanmedian(col)) if col.size else 0.0
                                mad = float(np.nanmedian(np.abs(col - med))) if col.size else 0.0
                                c = max(1.4826 * mad, 1e-12)
                        c_vec[j] = c

                    per_theta_group_dists = []
                    for i in range(raw.shape[0]):
                        z_row = [
                            (raw[i, j] / c_vec[j]) if (np.isfinite(raw[i, j]) and c_vec[j] > 0) else np.inf
                            for j in range(n_stats)
                        ]
                        group_dists = self._v21_group_distances(z_row, pss_weights_stage)
                        per_theta_group_dists.append(group_dists)

                    return thetas, per_theta_sstats, per_theta_group_dists

                # === 4) 执行阶段批次 ===
                try:
                    result = self._run_stage(stage, batch_provider=batch_provider)
                    accepted, accept_level, rescue_group, batch_id, actual_batches = result

                    accepted = np.asarray(accepted, dtype=float)
                    self.stage_particles.append(accepted)
                    self.stage_accept_level.append(accept_level)
                    self.stage_rescue_group.append(rescue_group)
                    self.stage_batch_id.append(batch_id)

                except Exception as e:
                    print(f"[run] stage {stage} execution failed: {e}")
                    self.stage_particles.append(np.empty((0, d)))
                    self.stage_accept_level.append([])
                    self.stage_rescue_group.append([])
                    self.stage_batch_id.append([])
                    actual_batches = 0
                    raise

                # === 5) 严格检查粒子数：必须达到最低要求 ===
                current_particles = self.stage_particles[stage]
                if len(current_particles) < n_target:
                    raise RuntimeError(
                        f"Stage {stage}: 未能收集到 {n_target} 个粒子。只接受了 {len(current_particles)} 个粒子。\n"
                        f"这可能表明接受标准太严格或参数超出范围。"
                    )
                else:
                    print(f"[RUN] Stage {stage}: 收集到 {len(current_particles)} 个粒子 (目标至少: {n_target})")

                # ===== 计算当前阶段粒子的均值 + RMSE =====
                if len(current_particles) > 0:
                    current_particles_original = self._scale_down(current_particles)
                    stage_posterior_mean = np.mean(current_particles_original, axis=0)

                    has_true_params = False
                    true_params_original = None
                    if (
                        hasattr(self, "obs_meta")
                        and self.obs_meta.get("source") == "ALW"
                        and "theta_true_orig" in self.obs_meta
                    ):
                        true_params_original = np.array(self.obs_meta["theta_true_orig"], dtype=float)
                        has_true_params = True

                    if has_true_params and true_params_original is not None:
                        errors = current_particles_original - true_params_original
                        per_param_rmse = np.sqrt(np.mean(errors ** 2, axis=0))
                        overall_rmse = float(np.sqrt(np.mean(errors ** 2)))

                        print(f"[阶段{stage}准确度] 后验均值: {stage_posterior_mean.tolist()}")
                        print(f"[阶段{stage}准确度] 真实参数: {true_params_original.tolist()}")
                        print(f"[阶段{stage}准确度] per-param RMSE: {per_param_rmse.tolist()}")
                        print(f"[阶段{stage}准确度] overall RMSE: {overall_rmse:.6e}")
                    else:
                        print(f"[阶段{stage}准确度] 后验均值: {stage_posterior_mean.tolist()} (无真值比较)")

                # === 6) 计算阶段接受结构摘要 ===
                stage_summary = self._calculate_stage_accept_summary(stage)
                self.stage_accept_summary.append(stage_summary)

                # 更新全局计数器
                total_batches += actual_batches
                total_M_simulated += self.stage_stats["total_attempts"][stage]
                total_accepted_all_stages += len(self.stage_particles[stage])
                total_A2_only_all_stages += stage_summary.get("n_L1", 0) + stage_summary.get("n_L2", 0)

                # === 7) 更新参考区间 ===
                if update_ref_ranges and accepted.size:
                    try:
                        self.ref_ranges = self._update_reference_ranges(accepted)
                    except Exception as e:
                        print(f"[run] stage {stage} update ref ranges failed: {e}")

                # === 8) 打印阶段摘要 ===
                try:
                    if (
                        stage < len(self.stage_stats["total_attempts"])
                        and stage < len(self.stage_stats["overall_accept"])
                    ):
                        tot = self.stage_stats["total_attempts"][stage]
                        acc = self.stage_stats["overall_accept"][stage]
                        rate = (acc / tot) if tot else 0.0

                        accept_structure = ""
                        if stage < len(self.stage_accept_summary):
                            summary = self.stage_accept_summary[stage]
                            n_L0 = summary.get("n_L0", 0)
                            n_L1 = summary.get("n_L1", 0)
                            n_L2 = summary.get("n_L2", 0)
                            accept_structure = f" | L0:{n_L0} L1:{n_L1} L2:{n_L2}"

                        eps_info = ""
                        if hasattr(self, "eps_schedule") and stage < len(self.eps_schedule):
                            eps_info = f" | eps_scale={self.eps_schedule[stage]:.2f}"

                        print(
                            f"[run] Stage {stage} Summary: 接受 {acc}/{tot} ({rate:.1%})"
                            f"{accept_structure}{eps_info} | 批次数: {actual_batches} | 保存粒子数: {len(self.stage_particles[stage])}"
                        )
                    else:
                        print(
                            f"[run] Stage {stage} Summary: 保存粒子数: {len(self.stage_particles[stage])} (无尝试统计)"
                        )
                except Exception as e:
                    print(
                        f"[run] Stage {stage} Summary error: {e} | 保存粒子数: {len(self.stage_particles[stage])}"
                    )

                print(f"--- Stage {stage} end ---\n")

        finally:
            if executor is not None:
                executor.shutdown()
                print("[RUN] 已关闭进程池")

        # === 9) 生成运行元数据和效率摘要 ===
        end_time = time.time()
        wall_clock_seconds = end_time - self.start_time
        global_accept_rate = total_accepted_all_stages / total_M_simulated if total_M_simulated > 0 else 0.0

        # === 计算后验均值（Chen & Lux 风格）===
        post_mean_original = None
        post_mean_error = None
        post_mean_sq_error = None
        estimation_stage = None

        if self.stage_particles and len(self.stage_particles[-1]) > 0:
            final_particles = self.stage_particles[-1]
            post_mean_original = np.mean(final_particles, axis=0).tolist()
            estimation_stage = n_stages - 1

            theta_true_original = None
            if hasattr(self, "obs_meta"):
                if "theta_true_orig" in self.obs_meta and self.obs_meta["theta_true_orig"] != "unknown":
                    theta_true_original = np.array(self.obs_meta["theta_true_orig"], dtype=float)
                elif "theta_true_original" in self.obs_meta and self.obs_meta["theta_true_original"] != "unknown":
                    theta_true_original = np.array(self.obs_meta["theta_true_original"], dtype=float)

            if theta_true_original is not None and len(theta_true_original) == 3:
                post_mean_arr = np.array(post_mean_original, dtype=float)
                error = post_mean_arr - theta_true_original
                sq_error = (np.array(error) ** 2).tolist()

                post_mean_error = error.tolist()
                post_mean_sq_error = sq_error

                if getattr(self, "verbose", False):
                    print(f"[POSTERIOR ESTIMATE] 后验均值: {post_mean_original}")
                    print(f"[POSTERIOR ESTIMATE] 真实值: {theta_true_original.tolist()}")
                    print(f"[POSTERIOR ESTIMATE] 误差: {error}")
                    print(f"[POSTERIOR ESTIMATE] 平方误差: {sq_error}")
            else:
                if getattr(self, "verbose", False):
                    print("[POSTERIOR ESTIMATE] 无真值参考，仅计算后验均值")

        self.run_meta.update(
            {
                "n_stages": n_stages,
                "total_batches": total_batches,
                "total_M": total_M_simulated,
                "global_accept_rate": global_accept_rate,
                "wall_clock_seconds": wall_clock_seconds,
                "total_accepted": total_accepted_all_stages,
                "total_A2_only": total_A2_only_all_stages,
                "share_A2_only": total_A2_only_all_stages / total_accepted_all_stages
                if total_accepted_all_stages > 0
                else 0.0,
                "theta_true_original": self.obs_meta.get(
                    "theta_true_original", self.obs_meta.get("theta_true_orig", "unknown")
                ),
                "post_mean_original": post_mean_original,
                "post_mean_error": post_mean_error,
                "post_mean_sq_error": post_mean_sq_error,
                "estimation_stage": estimation_stage,
            }
        )

        if hasattr(self, "obs_meta") and self.obs_meta.get("source") == "ALW":
            self.run_meta["theta_case"] = "synthetic"
        else:
            self.run_meta["theta_case"] = "external_data"

        # === 结束输出 ===
        try:
            if self.stage_stats["overall_accept"]:
                acc_mean = np.mean(self.stage_stats["overall_accept"])
                print(f"\n=== [RUN END] {n_stages} stages finished. Avg accepted per stage: {acc_mean:.2f} ===")
                print("=== 效率摘要 ===")
                print(f"总批次数: {total_batches}")
                print(f"总模型模拟次数: {total_M_simulated}")
                print(f"全局接受率: {global_accept_rate:.3%}")
                print(f"运行时间: {wall_clock_seconds:.2f} 秒")
                print(
                    f"仅A2接受的粒子数: {total_A2_only_all_stages} "
                    f"({self.run_meta['share_A2_only']:.1%} of accepted)"
                )
                if hasattr(self, "eps_schedule"):
                    final_scale = self.eps_schedule[min(n_stages - 1, len(self.eps_schedule) - 1)]
                    print(f"最终 epsilon 缩放因子: {final_scale:.2f}")
            else:
                print("\n=== [RUN END] completed (no accept stats recorded) ===")
        except Exception as e:
            print(f"\n=== [RUN END] completed with stats error: {e} ===")

        # === 可选：保存运行元数据到文件 ===
        if getattr(self, "output_mode", "console") != "console":
            # 1) 保存 meta
            try:
                import json
                import os

                ts = time.strftime("%Y%m%d_%H%M%S", time.localtime(self.start_time))
                seed = getattr(self, "master_seed", 0)
                run_id = f"{ts}_seed{seed}"
                meta_file = os.path.join(self.results_dir, f"run_meta_{run_id}.json")

                with open(meta_file, "w") as f:
                    json.dump(self.run_meta, f, indent=2)

                print(f"[RUN] Run metadata saved to: {meta_file}")
            except Exception as e:
                print(f"[RUN] Failed to save run metadata: {e}")

            # 2) 保存最后一个 stage 的粒子到 CSV
            try:
                if self.stage_particles and len(self.stage_particles[-1]) > 0:
                    final_particles_internal = self.stage_particles[-1]
                    try:
                        final_particles = self._scale_down(final_particles_internal)
                    except Exception:
                        final_particles = final_particles_internal

                    csv_file = os.path.join(self.results_dir, f"particles_seed_{getattr(self, 'master_seed', 0)}.csv")
                    np.savetxt(csv_file, final_particles, delimiter=",")
                    print(f"[RUN] Final-stage particles saved to: {csv_file}")
                else:
                    print("[RUN] No particles to save for final stage.")
            except Exception as e:
                print(f"[RUN] Failed to save final particles CSV: {e}")

        # === 返回最后一轮粒子 ===
        if self.stage_particles and len(self.stage_particles[-1]) > 0:
            return self.stage_particles[-1]
        else:
            print("[run] Warning: No particles accepted in any stage")
            return np.empty((0, d))

    def _calculate_stage_accept_summary(self, stage):
        """计算阶段接受结构摘要"""
        if stage >= len(self.stage_accept_level):
            return {}
        
        accept_level = self.stage_accept_level[stage]
        rescue_group = self.stage_rescue_group[stage]
        
        # 统计各层级粒子数
        n_L0 = accept_level.count("L0")
        n_L1 = accept_level.count("L1") 
        n_L2 = accept_level.count("L2")
        n_total = len(accept_level)
        
        # 计算占比
        share_L0 = n_L0 / n_total if n_total > 0 else 0.0
        share_L1 = n_L1 / n_total if n_total > 0 else 0.0
        share_L2 = n_L2 / n_total if n_total > 0 else 0.0
        share_A2_only = (n_L1 + n_L2) / n_total if n_total > 0 else 0.0
        
        # 统计救回组分布
        rescue_counts = {"CORE": 0, "AUX": 0, "TAIL": 0}
        for group in rescue_group:
            if group in rescue_counts:
                rescue_counts[group] += 1
        
        rescue_shares = {}
        total_rescued = n_L1 + n_L2
        for group, count in rescue_counts.items():
            rescue_shares[group] = count / total_rescued if total_rescued > 0 else 0.0
        
        return {
            "N_stage": n_total,
            "n_L0": n_L0,
            "n_L1": n_L1,
            "n_L2": n_L2,
            "share_L0": share_L0,
            "share_L1": share_L1,
            "share_L2": share_L2,
            "share_A2_only": share_A2_only,
            "rescue_counts": rescue_counts,
            "rescue_shares": rescue_shares
        }
    def _run_stage(self, stage, batch_provider=None):
        """
        单阶段执行（按组 epsilon 调度机制 + 分位放宽二段复核）。
        进入本函数前应已调用 self._update_pss_weights(stage) 固定当轮 ρ_g。
        需要传入 batch_provider：每次调用返回 (thetas, per_theta_sstats, per_theta_group_dists)。
        
        动态批次：持续运行直到收集到 n_target 个粒子或达到最大批次数限制。
        console 模式下：仅打印摘要，不写任何文件。
        """

        if batch_provider is None:
            raise ValueError("_run_stage 需要 batch_provider 来提供每批数据。")

        accepted = []
        # [2.4.3] 新增：粒子级标签列表
        accept_level = []      # 接受层级：L0, L1, L2
        rescue_group = []      # 救回组：CORE/AUX/TAIL/None
        batch_id = []          # 批次ID

        # —— 确保 stage 级统计容器已初始化 —— #
        def _ensure_stage_bins():
            while len(self.stage_stats["total_attempts"]) <= stage:
                self.stage_stats["total_attempts"].append(0)
                self.stage_stats["overall_accept"].append(0)
                self.stage_stats.setdefault("attempts_by_group", []).append({g: 0 for g in self.active_groups})
                self.stage_stats.setdefault("accepted_by_group", []).append({g: 0 for g in self.active_groups})
                self.stage_stats.setdefault("rejections_by_group", []).append({g: 0 for g in self.active_groups})
                self.stage_stats.setdefault("near_miss_enqueued_by_group", []).append({g: 0 for g in self.active_groups})
        _ensure_stage_bins()

        # 本轮固定 ρ_g（若上层没算到，则均匀兜底）
        rho_g = getattr(self, "rho_g", None) or {g: 1.0 / len(self.active_groups) for g in self.active_groups}
        self.rho_g = rho_g

        # τ₀（基线分位）
        tau0 = float(getattr(self, "tau_target", getattr(self, "v21_tau0", 0.80)))

        # —— 为"批阈值轨迹"准备容器（每个 stage 一份）—— #
        self.stage_stats.setdefault("group_eps", [])
        while len(self.stage_stats["group_eps"]) <= stage:
            self.stage_stats["group_eps"].append({
                "A0": [],
                "A2": [],
                "accept_rate": [],
                "tau0": float(tau0),
                "tau_relax": None,   # 这个字段不再使用，但保留结构兼容性
                "rho_g": None,       # 形如 {"CORE":…, "AUX":…, "TAIL":…}
                "counts": [],        # [2.4.3] 改为 L0/L1/L2: {"trials":N,"L0":x,"L1":y,"L2":z,"reject":r}
                "dg_stats": [],      # 每批 append: {g: {"median":..,"p90":..}}
                "scale_factor": None, # 新增：记录当前阶段的epsilon缩放因子
                "eps0_base_ref": None, # 新增：记录基准A0阈值参考
                "eps_relax_base_ref": None # 新增：记录基准A2阈值参考
            })

        # 在 stage 开头固化 rho_g（只写一次）
        if self.stage_stats["group_eps"][stage]["rho_g"] is None:
            self.stage_stats["group_eps"][stage]["rho_g"] = {g: float(self.rho_g[g]) for g in self.active_groups}

        # —— 辅助函数：获取当前阶段的epsilon缩放因子 —— #
        def get_eps_scale(stage_idx):
            """获取指定阶段的epsilon缩放因子"""
            if stage_idx < len(self.eps_schedule):
                return self.eps_schedule[stage_idx]
            else:
                # 如果阶段索引超出调度表范围，使用最后一个值
                return self.eps_schedule[-1]

        # 记录当前阶段的缩放因子
        current_scale = get_eps_scale(stage)
        self.stage_stats["group_eps"][stage]["scale_factor"] = current_scale

        # —— 阶段聚合容器（跨批累加；循环后再汇总/打印/或写 CSV）—— #
        if not hasattr(self, "_stage_agg"):
            self._stage_agg = {}
        if stage not in self._stage_agg:
            self._stage_agg[stage] = {
                "M_total": 0, "accepted_total": 0, "n_rej_total": 0, "a2_only_total": 0,
                "rej_counts": {g: 0 for g in self.active_groups},
                "rescue_counts": {g: 0 for g in self.active_groups},
                "batches": 0,
            }

        # === 获取目标粒子数 ===
        n_target = self.run_meta.get("n_particles_target", 2000)
        
        # === 设置最大批次数限制 ===
        max_batches = getattr(self, "v21_max_batches", 100)
        
        # === 动态批次循环：直到收集足够粒子或达到最大批次数 ===
        b = 0  # 批次计数器
        
        while b < max_batches and len(accepted) < n_target:
            print(f"[Stage {stage} Batch {b+1}] 已收集: {len(accepted)}/{n_target} 粒子")
            
            # === 取这一批的数据 ===
            thetas, per_theta_sstats, per_theta_group_dists = batch_provider()

            # per-batch counters for audit
            rej_counts_by_group = {g: 0 for g in self.active_groups}     # 最终拒绝：A0 首次越界组
            rescue_counts_by_group = {g: 0 for g in self.active_groups}  # A2-only 接受：决定性放宽组

            # === 本批 D_g 集合（用于分位/诊断） ===
            Dg_batch = {
                g: [float(gd.get(g, np.inf)) for gd in per_theta_group_dists]
                for g in self.active_groups
            }

            # === (1) epsilon 阈值计算：根据阶段采用不同策略 ===
            eps0 = {}
            eps_relax = {}

            if stage == 0 and b == 0:
                # 阶段0第一批：计算并存储基准 A0
                for g in self.active_groups:
                    vals = [v for v in Dg_batch[g] if np.isfinite(v)]
                    # 基准 A0
                    self.eps0_base[g] = self._v21_quantile(vals, tau0, fallback=float('inf'))
                    # 注意：不再计算 eps_relax_base[g]

                self._eps_base_initialized = True

                # 记录基准参考值（方便审计）
                self.stage_stats["group_eps"][stage]["eps0_base_ref"] = {
                    g: float(self.eps0_base[g]) for g in self.active_groups
                }
                # eps_relax_base_ref 字段保留但内容改为当前阶段的 eps_relax[g]
                # 将在下面计算后填充

                # 当批就用"基准 × 调度因子"得到当前 eps0，再计算 eps_relax
                scale = get_eps_scale(stage)
                for g in self.active_groups:
                    eps0[g] = scale * self.eps0_base[g]
                    # 新口径：eps_relax[g] = eps0[g] + (1 - tau0) * rho_g[g]
                    eps_relax[g] = eps0[g] + (1 - tau0) * float(rho_g.get(g, 0.0))

                # 记录当前阶段的 eps_relax（作为 eps_relax_base_ref）
                self.stage_stats["group_eps"][stage]["eps_relax_base_ref"] = {
                    g: float(eps_relax[g]) for g in self.active_groups
                }

                if getattr(self, "verbose", False):
                    print(f"[EPS-BASE] Stage 0 基准A0阈值: {{ "
                        f"{', '.join(f'{k}:{self.eps0_base[k]:.4g}' for k in self.active_groups)} }}")
                    print(f"[EPS-SCHEDULE] 当前缩放因子: {scale}")
                    print(f"[EPS-RELAX] Stage 0 当前A2阈值: {{ "
                        f"{', '.join(f'{k}:{eps_relax[k]:.4g}' for k in self.active_groups)} }}")

            else:
                # 所有其他情况（Stage 0 后续批次 + Stage ≥ 1）：
                # 都直接用"基准 × 调度"得到 eps0，再用新公式计算 eps_relax
                if not self._eps_base_initialized:
                    raise RuntimeError("基准 epsilon 未初始化！必须在 Stage 0 第一批先计算。")

                scale = get_eps_scale(stage)
                for g in self.active_groups:
                    eps0[g] = scale * self.eps0_base[g]
                    # 新口径：eps_relax[g] = eps0[g] + (1 - tau0) * rho_g[g]
                    eps_relax[g] = eps0[g] + (1 - tau0) * float(rho_g.get(g, 0.0))

                if getattr(self, "verbose", False):
                    print(f"[EPS-CURRENT] Stage {stage} Batch {b+1}: 使用基准×调度，不再重新计算分位数")
                    print(f"  缩放因子: {scale:.3f}")
                    print(f"  eps0: {{ {', '.join(f'{k}:{eps0[k]:.4g}' for k in self.active_groups)} }}")
                    print(f"  eps_relax: {{ {', '.join(f'{k}:{eps_relax[k]:.4g}' for k in self.active_groups)} }}")

            # === (2) 第一段硬筛：∀g: D_g ≤ ε_g^(0) ===
            pass_mask, fail_counts = [], []
            for gd in per_theta_group_dists:
                fails = [(not np.isfinite(gd.get(g, np.inf))) or (gd[g] > eps0[g]) for g in self.active_groups]
                fail_counts.append(int(sum(fails)))
                pass_mask.append(not any(fails))

            # 记录本批 A0/A2 阈值（不再记录 tau_relax）
            self.stage_stats["group_eps"][stage]["A0"].append({g: float(eps0[g]) for g in self.active_groups})
            self.stage_stats["group_eps"][stage]["A2"].append({g: float(eps_relax[g]) for g in self.active_groups})

            if stage == 0 and b == 0 and getattr(self, "verbose", False):
                print(f"[A0] eps0:      {{ {', '.join(f'{k}:{eps0[k]:.4g}' for k in self.active_groups)} }}")
                print(f"[A2] eps_relax: {{ {', '.join(f'{k}:{eps_relax[k]:.4g}' for k in self.active_groups)} }}")

            # === [2.4.3] (3) A2 复核 + L0/L1/L2 计数（重命名层级）===
            n_L0 = n_L1 = n_L2 = n_rej = 0
            batch_accept = []
            # [2.4.3] 新增：批级标签列表
            batch_accept_level = []
            batch_rescue_group = []
            batch_batch_id = []

            for th, s_sim, gd, ok, fc in zip(thetas, per_theta_sstats, per_theta_group_dists, pass_mask, fail_counts):
                # 统计：总尝试 / 各组尝试
                self.stage_stats["total_attempts"][stage] += 1
                for g in self.active_groups:
                    self.stage_stats["attempts_by_group"][stage][g] = \
                        self.stage_stats["attempts_by_group"][stage].get(g, 0) + 1

                # —— 该粒子在 A0 下未过的组 —— #
                failed_groups_list = [g for g in self.active_groups
                                    if (not np.isfinite(gd.get(g, np.inf))) or (gd[g] > eps0[g])]

                if ok:
                    # [2.4.3] L0：三组均 ≤ ε_g^(0) - A0直接接受
                    batch_accept.append(th)
                    n_L0 += 1
                    self.stage_stats["overall_accept"][stage] += 1
                    for g in self.active_groups:
                        self.stage_stats["accepted_by_group"][stage][g] = \
                            self.stage_stats["accepted_by_group"][stage].get(g, 0) + 1
                    # [2.4.3] 记录标签
                    batch_accept_level.append("L0")
                    batch_rescue_group.append(None)
                    batch_batch_id.append(b)
                    continue

                # 二筛判定
                if self._second_stage_check(th, s_sim, gd, eps0, eps_relax):
                    batch_accept.append(th)
                    self.stage_stats["overall_accept"][stage] += 1
                    for g in self.active_groups:
                        self.stage_stats["accepted_by_group"][stage][g] = \
                            self.stage_stats["accepted_by_group"][stage].get(g, 0) + 1
                    
                    # [2.4.3] 确定接受层级和救回组
                    current_level = ""
                    current_rescue_group = None
                    
                    if fc == 1:
                        # L1：A0 下 1 个组超阈值，A2 放宽后接受
                        n_L1 += 1
                        current_level = "L1"
                    else:
                        # L2：A0 下 ≥2 个组超阈值，A2 放宽后接受  
                        n_L2 += 1
                        current_level = "L2"
                    
                    # 确定决定性放宽组
                    if fc >= 1 and len(failed_groups_list) > 0:
                        best_g = max(
                            failed_groups_list,
                            key=lambda g: (eps_relax[g] - gd[g], -self.active_groups.index(g))
                        )
                        rescue_counts_by_group[best_g] += 1
                        current_rescue_group = best_g
                    
                    # [2.4.3] 记录标签
                    batch_accept_level.append(current_level)
                    batch_rescue_group.append(current_rescue_group)
                    batch_batch_id.append(b)
                else:
                    n_rej += 1
                    self._record_rejection(th, s_sim, gd, eps0, self.active_groups, stage)
                    # "瓶颈组"：按 active_groups 顺序取 A0 下的首次越界组
                    for g in self.active_groups:
                        if g in failed_groups_list:
                            rej_counts_by_group[g] += 1
                            self.stage_stats["rejections_by_group"][stage][g] = \
                                self.stage_stats["rejections_by_group"][stage].get(g, 0) + 1
                            break

            # —— 批级接受率与诊断 —— #
            attempts_in_batch = len(per_theta_group_dists)  # = M_batch
            accepted_in_batch = len(batch_accept)
            rate = (accepted_in_batch / attempts_in_batch) if attempts_in_batch else 0.0
            self.stage_stats["group_eps"][stage]["accept_rate"].append(float(rate))

            # [2.4.3] 更新计数为 L0/L1/L2
            self.stage_stats["group_eps"][stage]["counts"].append({
                "trials": int(attempts_in_batch),
                "L0": int(n_L0),    # A0直接接受
                "L1": int(n_L1),    # A2放宽接受（1组超阈值）
                "L2": int(n_L2),    # A2放宽接受（≥2组超阈值）
                "reject": int(n_rej)  # 最终拒绝
            })

            dg_stats_batch = {}
            for g in self.active_groups:
                arr = np.asarray(Dg_batch[g], dtype=float)
                arr = arr[np.isfinite(arr)]
                if arr.size:
                    dg_stats_batch[g] = {"median": float(np.nanmedian(arr)),
                                        "p90": float(np.nanquantile(arr, 0.90))}
                else:
                    dg_stats_batch[g] = {"median": float("nan"), "p90": float("nan")}
            self.stage_stats["group_eps"][stage]["dg_stats"].append(dg_stats_batch)

            # [2.4.3] 合并批级结果到阶段级
            accepted.extend(batch_accept)
            accept_level.extend(batch_accept_level)
            rescue_group.extend(batch_rescue_group)
            batch_id.extend(batch_batch_id)

            # —— 批级"审计落盘"改为：仅在非 console 模式下执行 —— #
            accepted_A0 = int(n_L0)           # L0 = A0直接接受
            accepted_A2_only = int(n_L1 + n_L2)  # L1+L2 = A2放宽接受
            accepted_total = int(accepted_in_batch)
            reject_total = int(n_rej)
            M_curr = int(attempts_in_batch)

            fail_shares = {g: (rej_counts_by_group[g] / reject_total) if reject_total else 0.0
                        for g in self.active_groups}
            rescue_shares = {g: (rescue_counts_by_group[g] / accepted_A2_only) if accepted_A2_only else 0.0
                            for g in self.active_groups}
            bottleneck_group = max(fail_shares, key=fail_shares.get) if reject_total else ""
            bottleneck_share = float(fail_shares.get(bottleneck_group, 0.0)) if bottleneck_group else 0.0
            dominant_relax_group = max(rescue_shares, key=rescue_shares.get) if accepted_A2_only else ""
            relax_share = float(rescue_shares.get(dominant_relax_group, 0.0)) if dominant_relax_group else 0.0

            if getattr(self, "output_mode", "console") != "console" and hasattr(self, "audit") and self.audit:
                # 计算relax_increment用于审计记录（替代原来的tau_relax）
                relax_increment = {g: (1 - tau0) * float(rho_g.get(g, 0.0)) for g in self.active_groups}
                
                self.audit.write_per_batch_json(
                    stage=stage, batch=b,
                    pss_moments=getattr(self, "sensitivity_weights", None),
                    pss_groups=self.rho_g,
                    eps0={g: float(eps0[g]) for g in self.active_groups},
                    tau_relax=relax_increment,  # 使用relax_increment替代原来的tau_relax
                    eps_relax={g: float(eps_relax[g]) for g in self.active_groups},
                    accept={
                        "M": M_curr,
                        "accepted_A0": accepted_A0,
                        "accepted_A2_only": accepted_A2_only,
                        "accepted_total": accepted_total,
                        "accept_rate_total": float(rate),
                    },
                    bottleneck={
                        "fail_counts": {g: int(v) for g, v in rej_counts_by_group.items()},
                        "fail_shares": {g: float(v) for g, v in fail_shares.items()},
                        "bottleneck_group": bottleneck_group,
                        "bottleneck_share": bottleneck_share,
                    },
                    relaxation={
                        "rescue_counts": {g: int(v) for g, v in rescue_counts_by_group.items()},
                        "rescue_shares": {g: float(v) for g, v in rescue_shares.items()},
                        "dominant_relax_group": dominant_relax_group,
                        "relax_share": relax_share,
                    },
                )
                self.audit.append_overview(stage, b, M_curr, accepted_A0, accepted_A2_only, accepted_total, float(rate))
                self.audit.append_bottleneck(stage, b, fail_shares, bottleneck_group, bottleneck_share,
                                            rescue_shares, dominant_relax_group, relax_share)

            # —— 阶段聚合（留到循环结束统一汇总/打印/或写 CSV）—— #
            agg = self._stage_agg[stage]
            agg["M_total"]        += M_curr
            agg["accepted_total"] += accepted_total
            agg["n_rej_total"]    += reject_total
            agg["a2_only_total"]  += accepted_A2_only
            for g in self.active_groups:
                agg["rej_counts"][g]    += int(rej_counts_by_group[g])
                agg["rescue_counts"][g] += int(rescue_counts_by_group[g])
            agg["batches"] += 1
            
            # 批次计数器递增
            b += 1

        # === 检查是否达到目标 ===
        if len(accepted) < n_target:
            raise RuntimeError(
                f"Stage {stage}: 未能收集到 {n_target} 个粒子。"
                f"在 {b} 批后只接受了 {len(accepted)} 个粒子 (最大: {max_batches})。"
                f"这表明本阶段的接受率太低。"
            )
        else:
            print(f"[SUCCESS] Stage {stage}: 收集到 {len(accepted)} 个粒子 (目标: {n_target}) "
                f"在 {b} 批后完成")

        # —— 批循环结束：阶段汇总 —— #
        if hasattr(self, "_stage_agg") and stage in self._stage_agg:
            agg = self._stage_agg.pop(stage)
            M_total = max(1, int(agg["M_total"]))
            accept_rate_weighted = float(agg["accepted_total"]) / M_total
            n_rej_total   = int(agg["n_rej_total"])
            a2_only_total = int(agg["a2_only_total"])
            fail_shares_stage = {g: (agg["rej_counts"][g] / n_rej_total) if n_rej_total else 0.0
                                for g in self.active_groups}
            rescue_shares_stage = {g: (agg["rescue_counts"][g] / a2_only_total) if a2_only_total else 0.0
                                for g in self.active_groups}
            btl_g = max(fail_shares_stage, key=fail_shares_stage.get) if n_rej_total else ""
            btl_sh = float(fail_shares_stage.get(btl_g, 0.0)) if btl_g else 0.0
            dom_g = max(rescue_shares_stage, key=rescue_shares_stage.get) if a2_only_total else ""
            dom_sh = float(rescue_shares_stage.get(dom_g, 0.0)) if dom_g else 0.0

            # console：打印阶段摘要；非 console：写 CSV 摘要
            if getattr(self, "output_mode", "console") == "console":
                # 新增：显示epsilon调度信息
                scale_info = f"eps_scale={current_scale:.2f}" if hasattr(self, 'eps_schedule') else ""
                print(f"[stage {stage}] weighted_accept_rate={accept_rate_weighted:.1%} {scale_info}; "
                    f"bottleneck={btl_g or 'NA'}({btl_sh:.1%}); "
                    f"dominant_relax={dom_g or 'NA'}({dom_sh:.1%})")
            elif hasattr(self, "audit") and self.audit:
                self.audit.append_stage_summary(
                    stage=stage,
                    batches=int(agg["batches"]),
                    accept_rate_weighted=float(accept_rate_weighted),
                    fail_shares_stage=fail_shares_stage,
                    rescue_shares_stage=rescue_shares_stage,
                    bottleneck_group_stage=btl_g,
                    bottleneck_share_stage=btl_sh,
                    dominant_relax_group_stage=dom_g,
                    relax_share_stage=dom_sh,
                )

        # [2.4.3] 返回元组：粒子数组 + 三个标签列表 + 实际批次数
        return (
            np.asarray(accepted, dtype=float),
            accept_level,
            rescue_group, 
            batch_id,
            b  # 新增：返回实际批次数
        )
    def _second_stage_check(self, theta, s_sim, group_dists, eps0, eps_relax):
        """
        二次筛选（A2）：分位放宽版
        - 先相对 A0 基线阈值 eps0 判定未过的组集合 failed；
        - 仅当 failed 为 1 组或 2 组时，检查这些未过组在放宽阈值 eps_relax 下是否通过：
            * 1 组未过：D_g ≤ eps_relax[g] → 接受
            * 2 组未过：两组分别 ≤ 各自 eps_relax → 接受
        - 其它情况（0 组或 ≥3 组未过）不在 A2 范围内（0 组在 A0 已接受；≥3 组直接淘汰）。
        """

        # 计算相对 A0 的未过组
        failed = []
        for g in self.active_groups:
            d = group_dists.get(g, np.inf)
            e0 = eps0.get(g, np.nan)
            if (not np.isfinite(d)) or (not np.isfinite(e0)) or (d > e0):
                failed.append(g)

        # 仅处理 1 组或 2 组未过
        if len(failed) == 1:
            g = failed[0]
            d = float(group_dists.get(g, np.inf))
            e_relax = float(eps_relax.get(g, np.nan))
            return bool(np.isfinite(d) and np.isfinite(e_relax) and d <= e_relax)

        elif len(failed) == 2:
            g1, g2 = failed
            d1 = float(group_dists.get(g1, np.inf))
            d2 = float(group_dists.get(g2, np.inf))
            e1 = float(eps_relax.get(g1, np.nan))
            e2 = float(eps_relax.get(g2, np.nan))
            return bool(
                np.isfinite(d1) and np.isfinite(e1) and d1 <= e1 and
                np.isfinite(d2) and np.isfinite(e2) and d2 <= e2
            )

        return False  # 0 组已在 A0 接受；≥3 组不进入 A2



    def _ensure_stat_dict_format(self, s_sim):
        """统一统计量格式为字典"""
        if isinstance(s_sim, dict):
            return s_sim
        elif isinstance(s_sim, (list, np.ndarray)):
            if len(s_sim) != len(self.moment_names):
                raise ValueError(f"Statistic length mismatch: got {len(s_sim)}, expected {len(self.moment_names)}")
            return dict(zip(self.moment_names, s_sim))
        else:
            raise TypeError(f"Unsupported statistic format: {type(s_sim)}")

    def _record_rejection(self, theta, s_sim, group_dists, group_eps, active_groups, stage):
        """
    按组阈值(ε_g)拒绝时的记录（适配 group-wise ε + quantile 流程）。
    - 失败定义：存在激活组 g 使 D_g(theta) > ε_g
    - 附带 violations = {g: D_g - ε_g}, ratios = {g: D_g / ε_g}
    - 若仅单组失败且“接近通过”，可入 near-miss 队列（用于二次放宽时快速补录）
    返回：{"failed_groups":[...], "max_ratio":float, "max_violation":float}
        """
    # --- 初始化容器 ---
        if not hasattr(self, "rejection_records") or not isinstance(self.rejection_records, dict):
            self.rejection_records = {
                "theta": [],
                "group_dists": [],
                "group_eps": [],
                "failed_groups": [],
                "active_groups": [],
                "violations": [],   # d - eps（失败为正）
                "ratios": [],       # d / eps
                "s_sim": [],
                "stage": []
            }

        failed, violations, ratios = [], {}, {}
        for g in active_groups:
            d = group_dists.get(g, np.inf)
            e = group_eps.get(g, np.nan)
            if not np.isfinite(d) or not np.isfinite(e):
                failed.append(g)
                violations[g] = np.inf
                ratios[g] = np.inf
            else:
                v = float(d) - float(e)
                violations[g] = v
                ratios[g] = float(d) / float(e) if e > 0 else np.inf
                if v > 0:
                    failed.append(g)

    # --- 容量裁剪 ---
        max_records = int(getattr(self, "max_rejection_records", 1000))
        if len(self.rejection_records["theta"]) >= max_records:
            for k in self.rejection_records:
                if len(self.rejection_records[k]) > 0:
                    self.rejection_records[k].pop(0)

    # --- 写入记录 ---
        self.rejection_records["theta"].append(np.asarray(theta, dtype=float))
        self.rejection_records["group_dists"].append(dict(group_dists))
        self.rejection_records["group_eps"].append(dict(group_eps))
        self.rejection_records["failed_groups"].append(list(failed))
        self.rejection_records["active_groups"].append(list(active_groups))
        self.rejection_records["violations"].append(dict(violations))
        self.rejection_records["ratios"].append(dict(ratios))
        self.rejection_records["s_sim"].append(s_sim if s_sim is not None else None)
        self.rejection_records["stage"].append(int(stage))

    # --- 分组拒绝计数（带健壮性）---
        try:
            if not hasattr(self, "stage_stats") or not isinstance(self.stage_stats, dict):
                self.stage_stats = {}
            if "rejections_by_group" not in self.stage_stats or not isinstance(self.stage_stats["rejections_by_group"], list):
                self.stage_stats["rejections_by_group"] = []
            while len(self.stage_stats["rejections_by_group"]) <= stage:
                self.stage_stats["rejections_by_group"].append({})
            for g in failed:
                self.stage_stats["rejections_by_group"][stage][g] = (
                    self.stage_stats["rejections_by_group"][stage].get(g, 0) + 1)
        except Exception:
            pass

    # --- near-miss 入队（若实现了该函数）---
        if hasattr(self, "_maybe_enqueue_near_miss"):
            try:
                self._maybe_enqueue_near_miss(theta, s_sim, group_dists, group_eps, failed, violations, ratios, stage)
            except Exception:
                pass

    # 给上层一个简短摘要（可选用）
        max_ratio = max(ratios[g] for g in ratios) if ratios else np.inf
        max_violation = max(violations[g] for g in violations) if violations else np.inf
        return {"failed_groups": failed, "max_ratio": float(max_ratio), "max_violation": float(max_violation)}
    
    def _maybe_enqueue_near_miss(self, theta, s_sim, group_dists, group_eps, failed, violations, ratios, stage):
        """
        将“单组失败且接近通过”的粒子放入对应组的 near-miss 队列，供二次筛选放宽 ε_g 时复核。
        可配置项（作为 self 属性）：
      - near_miss_relax_band: float，默认 0.10（允许 d ≤ (1+10%) * ε）
      - near_miss_relax_abs:  float，默认 None（如果给定，则允许 d - ε ≤ 该绝对阈值）
      - near_miss_queue_cap: int，每组队列上限，默认 200
        """
        if len(failed) != 1:
            return  # 只接受“恰好一组失败”的候选

        g = failed[0]
        v = violations.get(g, np.inf)
        r = ratios.get(g, np.inf)

        relax_band = float(getattr(self, "near_miss_relax_band", 0.10))  # 10%
        relax_abs  = getattr(self, "near_miss_relax_abs", None)          # e.g., 0.02
        queue_cap  = int(getattr(self, "near_miss_queue_cap", 200))

        near_by_ratio = np.isfinite(r) and (r <= 1.0 + relax_band)
        near_by_abs   = (relax_abs is not None) and np.isfinite(v) and (v <= float(relax_abs))

        if not (near_by_ratio or near_by_abs):
            return

        if not hasattr(self, "near_miss_queues") or not isinstance(self.near_miss_queues, dict):
            self.near_miss_queues = {}
        if g not in self.near_miss_queues:
            self.near_miss_queues[g] = []

        item = {
            "theta": np.asarray(theta, dtype=float),
            "s_sim": s_sim,
            "group_dists": dict(group_dists),
            "group_eps": dict(group_eps),
            "failed_group": g,             # 新增
            "violation": float(v),
            "ratio": float(r),
            "stage": int(stage),
        }

        self.near_miss_queues[g].append(item)
        # 修正排序：有限优先，其次按 violation 升序（越小越靠前）
        self.near_miss_queues[g].sort(
            key=lambda it: (not np.isfinite(it["violation"]), it["violation"])
        )
        # 容量裁剪
        if len(self.near_miss_queues[g]) > queue_cap:
            self.near_miss_queues[g] = self.near_miss_queues[g][:queue_cap]

        # 可选统计
        try:
            if hasattr(self, "stage_stats"):
                if "near_miss_enqueued_by_group" not in self.stage_stats:
                    self.stage_stats["near_miss_enqueued_by_group"] = []
                while len(self.stage_stats["near_miss_enqueued_by_group"]) <= stage:
                    self.stage_stats["near_miss_enqueued_by_group"].append({})
                self.stage_stats["near_miss_enqueued_by_group"][stage][g] = \
                    self.stage_stats["near_miss_enqueued_by_group"][stage].get(g, 0) + 1
        except Exception:
            pass

    def retrieve_now_passing_near_misses(self, new_group_eps, active_groups, max_take_per_group=None, stage=None):
        """
        在放宽/更新组阈值 new_group_eps 后，从 near-miss 队列里筛出“现在已满足所有激活组阈值”的粒子。
        - active_groups: 参与判定的组集合/列表
        - max_take_per_group: 每组最多提取多少个（None 表示不限）
        - stage: 仅提取某个阶段入队的 near-miss（None 表示不过滤）
        返回: list[dict]，元素结构与 _maybe_enqueue_near_miss 入队的 item 相同。
        """

        if not hasattr(self, "near_miss_queues") or not self.near_miss_queues:
            return []

        # 与主流程一致的“通过判定”容差
        rel_tol = float(getattr(self, "epsilon_pass_rel_tol", 0.0))  # 例如 1e-6
        abs_tol = float(getattr(self, "epsilon_pass_abs_tol", 0.0))  # 例如 1e-12

        def _passes_groupwise(dists, eps, groups):
            for g in groups:
                d = dists.get(g, np.inf)
                e = eps.get(g, np.nan)
                if (not np.isfinite(d)) or (not np.isfinite(e)):
                    return False
                # 允许相对/绝对容差
                if (d - e) > max(abs_tol, rel_tol * e):
                    return False
            return True

        taken = []

        # 遍历每个组的队列；迭代时用 list(...)，以便修改原 dict
        for g, queue in list(self.near_miss_queues.items()):
            if not queue:
                del self.near_miss_queues[g]
                continue

            picked, remain = [], []
            cap = int(max_take_per_group) if (max_take_per_group is not None) else None

            for it in queue:
                # 可选：按阶段过滤
                if (stage is not None) and (int(it.get("stage", -1)) != int(stage)):
                    remain.append(it)
                    continue

                dists = it.get("group_dists", {})
                if _passes_groupwise(dists, new_group_eps, active_groups):
                    if (cap is None) or (len(picked) < cap):
                        picked.append(it)
                    else:
                        remain.append(it)
                else:
                    remain.append(it)

            # 更新/清理队列
            if remain:
                self.near_miss_queues[g] = remain
            else:
                del self.near_miss_queues[g]

            taken.extend(picked)

            # 统计：被提升（promoted）的 near-miss 数
            try:
                if hasattr(self, "stage_stats"):
                    key = "near_miss_promoted_by_group"
                    if key not in self.stage_stats:
                        self.stage_stats[key] = []
                    # 确保索引存在
                    idx = int(stage) if stage is not None else 0
                    while len(self.stage_stats[key]) <= idx:
                        self.stage_stats[key].append({})
                    self.stage_stats[key][idx][g] = self.stage_stats[key][idx].get(g, 0) + len(picked)
            except Exception:
                pass

        return taken

    
    def _print_stage_summary(self, stage):

        print(f"\n=== Stage {stage+1} Summary ===")

        # 1) 总体通过率
        total = self.stage_stats['total_attempts'][stage] if stage < len(self.stage_stats['total_attempts']) else 0
        acc   = self.stage_stats['overall_accept'][stage] if stage < len(self.stage_stats['overall_accept']) else 0
        rate  = (acc / total) if total else 0.0
        print(f"Attempts: {total}  |  Accepted: {acc}  |  Acceptance: {rate:.1%}")

        # 2) 按组通过/拒绝计数（如果有就打印）
        if 'accepted_by_group' in self.stage_stats and stage < len(self.stage_stats['accepted_by_group']):
            print("Accepted by group:", {g: c for g, c in self.stage_stats['accepted_by_group'][stage].items()})
        if 'rejections_by_group' in self.stage_stats and stage < len(self.stage_stats['rejections_by_group']):
            print("Rejected  by group:", {g: c for g, c in self.stage_stats['rejections_by_group'][stage].items()})

        # 3) A0/A2 阈值（如果在 _run_stage 里已存入 group_eps，就取“本阶段最后一批”的值）
        if 'group_eps' in self.stage_stats and stage < len(self.stage_stats['group_eps']):
            ge = self.stage_stats['group_eps'][stage]
            if ge.get("A0"):
                last_a0 = ge["A0"][-1]
                print("A0 eps (last batch):", {k: f"{v:.4g}" for k, v in last_a0.items()})
            if ge.get("A2"):
                last_a2 = ge["A2"][-1]
                print("A2 eps (last batch):", {k: f"{v:.4g}" for k, v in last_a2.items()})

        # 4) “谁在堵”：基于本阶段的拒绝记录，给出堵塞占比与紧张度（中位数/90分位的 d/eps）
        idxs = [i for i, st in enumerate(self.rejection_records.get('stage', [])) if int(st) == int(stage)]
        if idxs:
            print("Bottlenecks (based on rejections in this stage):")
            for g in self.active_groups:
                # 被点名为 failed 的频次占比
                fail_share = np.mean([g in self.rejection_records['failed_groups'][i] for i in idxs])

                # 该组的 d/eps 比例（只看有限值）
                ratios = []
                for i in idxs:
                    r = self.rejection_records['ratios'][i].get(g, np.nan)
                    if np.isfinite(r):
                        ratios.append(float(r))
                if ratios:
                    med = float(np.nanmedian(ratios))
                    p90 = float(np.nanquantile(ratios, 0.90))
                    print(f"  - {g}: share={fail_share:.1%} | d/eps median={med:.3f}, p90={p90:.3f}")
                else:
                    print(f"  - {g}: share={fail_share:.1%} | d/eps (insufficient data)")

        # 5) near-miss 队列（若有）
        if 'near_miss_enqueued_by_group' in self.stage_stats and stage < len(self.stage_stats['near_miss_enqueued_by_group']):
            print("Near-miss enqueued:", self.stage_stats['near_miss_enqueued_by_group'][stage])
        if 'near_miss_promoted_by_group' in self.stage_stats and stage < len(self.stage_stats['near_miss_promoted_by_group']):
            print("Near-miss promoted:", self.stage_stats['near_miss_promoted_by_group'][stage])

        # 6) 本轮 PSS 组权重（若已计算到 rho_g）
        if getattr(self, "rho_g", None):
            print("Group weights (rho_g):", {k: f"{v:.3f}" for k, v in self.rho_g.items()})


    def visualize(self, save_path=None, param_names=None, param_bounds=None, show_ci=True):
        """增强的可视化方法

        Args:
            save_path: 图片保存路径（可选）
            param_names: 参数名称列表（默认['a','b','sigma_f']）
            param_bounds: 参数范围约束（默认[0,0,0]到[0.1,0.2,0.15]）
            show_ci: 是否在轨迹图中显示置信区间
        """
        if not self.stage_particles:
            print("无有效粒子数据，跳过可视化")
            return

    # === 新增：转换为原始尺度用于可视化 ===
        true_params_plot = self._scale_down(self.true_params)  # 使用前面添加的尺度转换方法
        stage_particles_plot = [self._scale_down(particles) for particles in self.stage_particles]
    
    # 参数配置
        n_params = len(true_params_plot)
        param_names = param_names or ['α', 'β', 'σ_f']  # 更直观的默认名称
    
    # === 修改：使用原始尺度边界 ===
        default_bounds = np.array([[0, 0.1], [0, 0.2], [0, 0.15]])
        param_bounds = param_bounds if param_bounds is not None else default_bounds[:n_params]
    
        plt.style.use('seaborn-v0_8') 
    
    # 创建保存目录（如果需要保存）
        if save_path:
            from pathlib import Path
            save_dir = Path(save_path).parent
            save_dir.mkdir(parents=True, exist_ok=True)

    # ===== 参数轨迹图 =====
        plt.figure(figsize=(12, 8))
        colors = plt.cm.viridis(np.linspace(0, 1, n_params))
        markers = ['o', 's', 'D', '^', 'v']  # 不同的标记样式

        for i in range(n_params):
            stage_means = []
            stage_q25 = []  # 25%分位数
            stage_q75 = []  # 75%分位数
            valid_stages = []
    
            for stage_idx, stage_particles in enumerate(stage_particles_plot):  # 使用转换后的粒子
                if len(stage_particles) > 0:
                    param_values = stage_particles[:, i]
                    param_values = param_values[~np.isnan(param_values)]  # 过滤NaN
            
                    if len(param_values) > 0:
                        stage_means.append(np.mean(param_values))
                        if len(param_values) > 1:
                            stage_q25.append(np.quantile(param_values, 0.25))
                            stage_q75.append(np.quantile(param_values, 0.75))
                        else:
                            stage_q25.append(stage_means[-1])
                            stage_q75.append(stage_means[-1])
                        valid_stages.append(stage_idx + 1)
    
            if valid_stages:
            # 绘制均值轨迹
                plt.plot(valid_stages, stage_means, 
                         marker=markers[i % len(markers)], linestyle='-', 
                         color=colors[i], label=param_names[i], markersize=8)
        
            # 绘制真实参数值（使用转换后的）
                plt.axhline(true_params_plot[i], color=colors[i], linestyle=':', alpha=0.7)
        
            # 绘制置信区间（如果启用）
                if show_ci and len(stage_q25) > 0:
                    plt.fill_between(valid_stages, stage_q25, stage_q75, 
                                    color=colors[i], alpha=0.2)

    # 图形装饰
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.title("Parameter Trajectory across Stages (Original Scale)", fontsize=16)  # 注明是原始尺度
        plt.xlabel("Stage", fontsize=14)
        plt.ylabel("Parameter Value (Original Scale)", fontsize=14)  # 注明是原始尺度
        plt.grid(True, alpha=0.3)
        plt.xticks(range(1, len(stage_particles_plot)+1))  # 确保x轴刻度为整数

    # 添加阶段信息
        for stage in range(len(stage_particles_plot)):
            n_particles = len(stage_particles_plot[stage])
            if n_particles > 0:
                plt.annotate(f"n={n_particles}", (stage+1, plt.ylim()[0]), 
                            ha='center', va='top', fontsize=9)

        plt.tight_layout()

        if save_path:
           plt.savefig(f"{save_path}_trajectory.png", dpi=150, bbox_inches='tight')
        plt.show()
            # ===== 后验分布图 =====
    # 只使用最后阶段的粒子（转换为原始尺度）
        final_particles_original = self._scale_down(self.stage_particles[-1]) if self.stage_particles else None
        if final_particles_original is None or len(final_particles_original) == 0:
            print("最后阶段无粒子，跳过分布图")
            return

        plt.figure(figsize=(min(15, 5*n_params), 5))  # 更大的高度

        for i in range(n_params):
            plt.subplot(1, n_params, i+1)
            values = final_particles_original[:, i]  # 使用转换后的粒子
    
        # 异常值过滤（处理可能的NaN）
            values = values[~np.isnan(values)]
            n_samples = len(values)
    
            if n_samples == 0:
                plt.annotate("No valid samples", xy=(0.5, 0.5), ha='center', va='center')
                plt.axis('off')
                continue
    
        # 处理单值分布
            unique_vals = np.unique(values)
            if len(unique_vals) == 1:
                plt.annotate(f"Constant value: {unique_vals[0]:.6f}\n(All samples identical)",  # 增加小数位数显示
                            xy=(0.5, 0.5), ha='center', va='center', 
                            fontsize=10, 
                            bbox=dict(boxstyle="round", fc="wheat", ec="orange", alpha=0.8))
                plt.axis('off')
                continue
    
        # 动态范围计算（考虑参数边界）
            data_min = np.nanmin(values)
            data_max = np.nanmax(values)
            lower = max(data_min - 0.01, param_bounds[i][0])  # 使用原始尺度边界
            upper = min(data_max + 0.01, param_bounds[i][1])  # 使用原始尺度边界
    
        # 生成网格
            x = np.linspace(lower, upper, 200)
    
        # 使用直方图作为KDE的备选
            use_kde = True
            if n_samples < 10:
               use_kde = False   

            try:
                if use_kde:
                # KDE估计
                    kde = gaussian_kde(values, bw_method='silverman')
                    pdf = kde(x)
                    plt.plot(x, pdf, color=colors[i], lw=2, label='Density')
                else:
                # 直方图（当样本太少时）
                    plt.hist(values, bins=10, density=True, 
                         alpha=0.7, color=colors[i], label='Histogram')
        
            # 计算统计量
                mean_val = np.nanmean(values)
                median_val = np.nanmedian(values)
                ci_low, ci_high = np.nanquantile(values, [0.025, 0.975])
        
            # 绘制统计线
                plt.axvline(mean_val, color='red', ls='--', lw=1.5, alpha=0.8, label='Mean')
                plt.axvline(median_val, color='purple', ls='-.', lw=1.5, alpha=0.8, label='Median')
        
                if use_kde:
                # 绘制置信区间
                    mask = (x >= ci_low) & (x <= ci_high)
                    plt.fill_between(x[mask], pdf[mask], color=colors[i], alpha=0.15)
        
            # 添加统计信息
                stats_text = (f"Samples: {n_samples}\n"
                          f"Mean: {mean_val:.6f}\n"  # 增加小数位数
                          f"Median: {median_val:.6f}\n"  # 增加小数位数
                          f"95% CI: [{ci_low:.6f}, {ci_high:.6f}]")  # 增加小数位数
                plt.text(0.97, 0.85, stats_text, transform=plt.gca().transAxes,
                     ha='right', va='top', fontsize=9,
                     bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray'))
        
            # 绘制真实参数值（使用转换后的）
                plt.axvline(true_params_plot[i], color='green', ls='-', lw=2, alpha=0.6, label='True')
        
            except Exception as e:
                print(f"参数 {param_names[i]} 可视化失败: {str(e)}")
                plt.annotate(f"Visualization failed\n{str(e)}", xy=(0.5, 0.5), ha='center', va='center')
                continue
    
        # 图形装饰
            plt.title(f"{param_names[i]} (Original Scale)", fontsize=12, pad=15)  # 注明是原始尺度
            plt.xlabel("Value (Original Scale)", fontsize=11)  # 注明是原始尺度
            plt.ylabel("Density" if use_kde else "Frequency", fontsize=11)
            plt.gca().tick_params(axis='both', labelsize=10)
            plt.grid(True, alpha=0.2)
    
            if i == 0:  # 仅第一个子图显示图例
                plt.legend(fontsize=8, loc='upper right')

        plt.tight_layout(pad=3.0)  # 增加子图间距

        if save_path:
            plt.savefig(f"{save_path}_posterior.png", dpi=200, bbox_inches='tight')

        plt.show()

    # ===== 参数相关性图 =====
        if len(final_particles_original) > 10 and n_params > 1:
            try:
                plt.figure(figsize=(10, 8))
                df = pd.DataFrame(final_particles_original, columns=param_names)  # 使用转换后的粒子
        
            # 计算相关性
                corr = df.corr()
        
            # 创建热力图
                sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', 
                        vmin=-1, vmax=1, cbar_kws={'label': 'Correlation'})
                plt.title("Parameter Correlation Matrix (Original Scale)", fontsize=16, pad=20)  # 注明是原始尺度
                plt.xticks(fontsize=12)
                plt.yticks(fontsize=12)
                plt.tight_layout()
        
                if save_path:
                    plt.savefig(f"{save_path}_correlation.png", dpi=150, bbox_inches='tight')
          
                plt.show()
        
            # 创建散点图矩阵
                g = sns.pairplot(df, diag_kind='kde', corner=True)
                g.map_lower(sns.kdeplot, levels=4, color=".2")
                g.fig.suptitle("Parameter Pairwise Relationships (Original Scale)", y=1.0, fontsize=20)  # 注明是原始尺度
                g.fig.set_size_inches(10, 8)          # 明确设一下大小
                g.fig.subplots_adjust(top=0.92)       # 给标题留一点空间
        
                if save_path:
                    plt.savefig(f"{save_path}_pairplot.png", dpi=150, bbox_inches='tight')
        
                plt.show()
            except Exception as e:
                print(f"参数相关性图创建失败: {str(e)}")
    
# ===================== 3. 可视化辅助函数 =====================
def plot_sensitivity(sensitivity_weights, top_n=None, save_path=None):
    """
    绘制统计量敏感性热力图（增强版，兼容无 seaborn 环境；更稳健的边界与标签）
    """
    try:
        import seaborn as sns
        _has_seaborn = True
    except Exception:
        _has_seaborn = False

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        # 样式可能在部分环境不可用，做个兜底
        try:
            plt.style.use('seaborn-v0_8-whitegrid')
        except Exception:
            pass

        # 数据准备
        if not sensitivity_weights:
            print("警告：敏感性权重为空，跳过绘图")
            return

        # 支持 dict / 显式转换为 DataFrame
        df = pd.DataFrame(list(sensitivity_weights.items()), columns=['Moment', 'Sensitivity'])
        df['Sensitivity'] = pd.to_numeric(df['Sensitivity'], errors='coerce')
        df = df.dropna(subset=['Sensitivity'])
        if df.empty:
            print("警告：敏感性权重无有效数值，跳过绘图")
            return

        # 排序与截断
        df = df.sort_values('Sensitivity', ascending=False)
        if top_n is not None:
            try:
                top_n = int(top_n)
                if top_n <= 0:
                    print("提示：top_n<=0，无需绘图")
                    return
                df = df.head(min(top_n, len(df)))
            except Exception:
                pass

        n = len(df)
        if n == 0:
            print("警告：无有效数据可绘制")
            return
            
        colors = plt.cm.viridis(np.linspace(0.2, 0.8, n))

        # 计算坐标范围（防止标签被裁剪）
        s_max = float(df['Sensitivity'].max())
        s_min = float(df['Sensitivity'].min())
        xmin = min(0.0, s_min)  # 若出现负值则扩到负侧
        pad = 0.1 * (s_max - xmin if s_max > xmin else 1.0)
        xmax = s_max + pad
        label_pad = 0.02 * (s_max if s_max > 0 else 1.0)

        # 画图
        plt.figure(figsize=(10, max(5, n * 0.5)))
        if _has_seaborn:
            ax = sns.barplot(
                x='Sensitivity',
                y='Moment',
                data=df,
                palette=colors,
                edgecolor='w'
            )
            ax.set_xlim(xmin, xmax)

            # 添加数值标签（在条形右侧）
            for i, (_, row) in enumerate(df.iterrows()):
                ax.text(row.Sensitivity + label_pad, i, f'{row.Sensitivity:.3f}',
                        va='center', fontsize=9)
        else:
            # 纯 Matplotlib 兜底
            ax = plt.gca()
            bars = ax.barh(df['Moment'], df['Sensitivity'], color=colors, edgecolor='w')
            ax.set_xlim(xmin, xmax)
            for bar in bars:
                val = bar.get_width()
                y = bar.get_y() + bar.get_height() / 2.0
                ax.text(val + label_pad, y, f'{val:.3f}', va='center', fontsize=9)

        # 图形装饰
        plt.title("Statistical Moments Sensitivity Ranking", fontsize=16, pad=15)
        plt.xlabel("Normalized Sensitivity", fontsize=12)
        plt.ylabel("")
        plt.grid(axis='x', alpha=0.3)

        # 解释性文本
        plt.figtext(0.5, 0.01,
                    "Higher values indicate greater sensitivity to parameter changes",
                    ha="center", fontsize=10, style='italic')

        plt.tight_layout(rect=[0, 0.05, 1, 0.95])

        if save_path:
            from pathlib import Path
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(f"{save_path}_sensitivity.png", dpi=150, bbox_inches='tight')

        plt.show()
# ===================== 4. 主程序 =====================
if __name__ == "__main__":
    # 可复现性
    np.random.seed(42)

    # —— 让内置 ALW 生成更长观测序列（类属性生效于 __init__ 内的生成）——
    EnhancedABCSMC.T_emp = 10000

    # 尺度因子（内部放大）
    scale_factor = 1

    # 真值（原始尺度）与放大后真值（内部尺度）
    true_params_original = [0.0003, 0.0014, 0.03]
    true_params_scaled   = [p * scale_factor for p in true_params_original]
    print(f"原始参数: {true_params_original}")
    print(f"放大参数: {true_params_scaled}")

    # ← 不再外部生成 y_obs，交由类内部的 ALW 生成（seed=42，_validate_and_init_data 已实现）
    epsilons = None  # 阈值采用“本批组距分位”机制

    # 初始化（内部尺度）
    abc = EnhancedABCSMC(
        y_obs=None,                    # 忽略；内部会自动生成 ALW 观测序列
        epsilons=epsilons,
        n_particles=2000,
        standardization='quantile',
        scale_factor=scale_factor,
        true_params=true_params_scaled,
        param_bounds=np.array([
            [0, 0.1],
            [0, 0.1],
            [0, 0.1]
        ]),
        # 👇 指定 CSV 存放目录（注意用 r"" 或双反斜杠）
        results_dir=r"F:\CAU\last semester\漫漫长路\最后一轮粒子\no-pss",
        # 👇 只要不是 "console" 就会触发保存 meta + 你刚加的 CSV 逻辑
        output_mode="file",
        # 👇 本次运行的随机种子，同时也会被你用来做 CSV 文件名
        master_seed=30
    )

    # 可选明确：abc.obs_seed = 42  # 默认为 42，不设也行

    # 基本运行配置
    abc.v21_tau0 = 0.80            # 基线分位 τ0
    abc.v21_batch_M = 1000         # 每批 M 粒子
    abc.verbose = True             # 打印 A0/A2 分位与接受率

   # PSS 分析器（内部尺度；步长统一 0.01，由 _update_pss_weights 传入）
    analyzer = SensitivityAnalyzer(
        true_params=true_params_scaled,
        param_bounds=abc.param_bounds
    )
    abc.attach_analyzer(analyzer)  # 轮初会自动计算并固定本轮 w_j/ρ_g
    abc.use_pss = True

    # 运行（每轮 3~5 批、默认 3 轮；需要更多就调大 n_stages）
    particles = abc.run(n_stages=5)

    # 控制台可视化（只显示，不保存）
    plot_sensitivity(abc.sensitivity_weights)  # 不传 save_path
    abc.visualize(
        save_path=None,  # 不保存图
        param_names=['Base rate (α)', 'Herding effect (β)', 'Volatility (σ)']
    )

    # 打印最终粒子范围（不保存文件）
    if particles.size > 0:
        print(f"最终接受粒子数: {len(particles)}")
        print(f"粒子范围 - a: [{particles[:,0].min():.3f}, {particles[:,0].max():.3f}]")
        print(f"粒子范围 - b: [{particles[:,1].min():.3f}, {particles[:,1].max():.3f}]")
        print(f"粒子范围 - σ: [{particles[:,2].min():.3f}, {particles[:,2].max():.3f}]")
