import os
import io
import math
import datetime
import warnings
import contextlib
import concurrent.futures
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines

from pymoo.problems import get_problem
from pymoo.indicators.hv import Hypervolume

from cec2009 import get_cec2009_problem

warnings.filterwarnings("ignore")

# =============================================================================
# Output and experiment configuration
# =============================================================================

today_str = datetime.date.today().strftime("%Y%m%d")
RESULT_DIR = f"MOSRA_{today_str}"
IMG_DIR = os.path.join(RESULT_DIR, "images")
CURVE_DIR = os.path.join(RESULT_DIR, "curves")

RUNS_PER_PROBLEM = 10
GENERATIONS = 1000
POP_SIZE = 160
ARCHIVE_SIZE = 200
EPS_GRID = 1e-4

PSI_0 = 1.0
PSI_MIN = 0.01
DIFF_SCALE = 0.22
P_TUNNEL_0 = 0.05
TUNNEL_SCALE_0 = 0.05

CURVE_HISTORY_INTERVAL = 10
CURVE_METRICS = ["GD", "IGD", "SP", "HV"]
CURVE_PLOT_METRICS = ["IGD", "HV"]
MAX_WORKERS = None

PROBLEM_LIST = [
    "wfg2",
]

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["font.size"] = 12


def ensure_output_dirs():
    os.makedirs(RESULT_DIR, exist_ok=True)
    os.makedirs(IMG_DIR, exist_ok=True)
    os.makedirs(CURVE_DIR, exist_ok=True)


# =============================================================================
# Pareto helpers
# =============================================================================

def dominates(f1, f2):
    return np.all(f1 <= f2) and np.any(f1 < f2)


def fast_non_dominated_sort(F):
    F = np.asarray(F, dtype=float)
    n_points = len(F)
    S = [[] for _ in range(n_points)]
    n = np.zeros(n_points, dtype=int)
    rank = np.zeros(n_points, dtype=int)
    fronts = [[]]

    for p in range(n_points):
        for q in range(n_points):
            if p == q:
                continue
            if dominates(F[p], F[q]):
                S[p].append(q)
            elif dominates(F[q], F[p]):
                n[p] += 1
        if n[p] == 0:
            fronts[0].append(p)

    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in S[p]:
                n[q] -= 1
                if n[q] == 0:
                    rank[q] = i + 1
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    fronts.pop()
    return fronts, rank


def crowding_distance(F, front):
    if len(front) == 0:
        return np.array([], dtype=float)
    if len(front) <= 2:
        return np.full(len(front), np.inf, dtype=float)

    F = np.asarray(F, dtype=float)
    front_F = F[front]
    dist = np.zeros(len(front), dtype=float)

    for m in range(F.shape[1]):
        order = np.argsort(front_F[:, m])
        dist[order[0]] = np.inf
        dist[order[-1]] = np.inf
        fmin = front_F[order[0], m]
        fmax = front_F[order[-1], m]
        denom = fmax - fmin
        if abs(denom) < 1e-12:
            denom = 1.0
        for k in range(1, len(front) - 1):
            dist[order[k]] += (
                front_F[order[k + 1], m] - front_F[order[k - 1], m]
            ) / denom

    return dist


def environmental_selection(X, F, pop_size):
    fronts, _ = fast_non_dominated_sort(F)
    selected = []

    for front in fronts:
        if len(selected) + len(front) <= pop_size:
            selected.extend(front)
        else:
            cd = crowding_distance(F, front)
            order = np.argsort(-cd)
            remain = pop_size - len(selected)
            selected.extend([front[i] for i in order[:remain]])
            break

    idx = np.asarray(selected, dtype=int)
    return X[idx], F[idx]


# =============================================================================
# Epsilon-grid external Pareto archive
# =============================================================================

@dataclass
class Archive:
    max_size: int = ARCHIVE_SIZE
    eps: float = EPS_GRID

    def __post_init__(self):
        self.X = np.empty((0, 0), dtype=float)
        self.F = np.empty((0, 0), dtype=float)

    def _eps_key(self, f):
        return tuple(np.floor(np.asarray(f) / self.eps).astype(np.int64))

    def update(self, X_new, F_new):
        X_new = np.atleast_2d(np.asarray(X_new, dtype=float))
        F_new = np.atleast_2d(np.asarray(F_new, dtype=float))
        finite = np.all(np.isfinite(F_new), axis=1)
        X_new, F_new = X_new[finite], F_new[finite]
        if len(X_new) == 0:
            return

        if self.X.size == 0:
            X_all, F_all = X_new.copy(), F_new.copy()
        else:
            X_all = np.vstack([self.X, X_new])
            F_all = np.vstack([self.F, F_new])

        # epsilon-grid deduplication
        seen = set()
        keep = []
        for i, f in enumerate(F_all):
            key = self._eps_key(f)
            if key not in seen:
                seen.add(key)
                keep.append(i)
        X_all = X_all[keep]
        F_all = F_all[keep]

        # Pareto filtering
        fronts, _ = fast_non_dominated_sort(F_all)
        nd = fronts[0] if fronts else []
        self.X = X_all[nd]
        self.F = F_all[nd]

        # crowding-distance truncation
        self.truncate()

    def truncate(self):
        if len(self.X) <= self.max_size:
            return
        front = list(range(len(self.F)))
        cd = crowding_distance(self.F, front)
        keep = np.argsort(-cd)[: self.max_size]
        self.X = self.X[keep]
        self.F = self.F[keep]

    def leader_probabilities(self):
        n = len(self.X)
        if n == 0:
            return None
        if n <= 2:
            return np.ones(n) / n

        cd = crowding_distance(self.F, list(range(n)))
        finite = cd[np.isfinite(cd)]
        high = (np.max(finite) if finite.size else 1.0) + 1.0
        weights = cd.copy()
        weights[np.isinf(weights)] = high
        weights = np.maximum(weights, 1e-12)
        return weights / np.sum(weights)

    def select_leader(self, rng):
        if len(self.X) == 0:
            raise RuntimeError("External archive is empty.")
        p = self.leader_probabilities()
        idx = int(rng.choice(len(self.X), p=p))
        return self.X[idx].copy()


# =============================================================================
# MOSRA optimizer
# =============================================================================

def oscillatory_factor(t, T, psi0=PSI_0, psi_min=PSI_MIN):
    if T <= 1:
        return float(psi_min)
    tau = t / (T - 1)
    return float(
        psi_min
        + (psi0 - psi_min)
        * (1.0 - tau)
        * abs(math.cos(0.5 * math.pi * tau))
    )


def mosra(
    objective_fun,
    dim,
    lb,
    ub,
    generations=GENERATIONS,
    pop_size=POP_SIZE,
    archive_size=ARCHIVE_SIZE,
    eps=EPS_GRID,
    seed=42,
    psi0=PSI_0,
    psi_min=PSI_MIN,
    diff_scale=DIFF_SCALE,
    p_tunnel0=P_TUNNEL_0,
    tunnel_scale0=TUNNEL_SCALE_0,
    on_generation=None,
    history_interval=CURVE_HISTORY_INTERVAL,
):
    rng = np.random.default_rng(seed)

    lb = np.full(dim, lb, dtype=float) if np.isscalar(lb) else np.asarray(lb, dtype=float)
    ub = np.full(dim, ub, dtype=float) if np.isscalar(ub) else np.asarray(ub, dtype=float)

    X = rng.uniform(lb, ub, size=(pop_size, dim))
    F = objective_fun(X)

    archive = Archive(max_size=archive_size, eps=eps)
    archive.update(X, F)

    if on_generation:
        on_generation(0, archive)

    for t in range(generations):
        tau = t / max(generations - 1, 1)
        psi = oscillatory_factor(t, generations, psi0=psi0, psi_min=psi_min)

        delta_diff = diff_scale * (1.0 - tau)
        p_tunnel = p_tunnel0 * (1.0 - tau)
        delta_q = tunnel_scale0 * (1.0 - tau)

        X_off = np.empty_like(X)

        for i in range(pop_size):
            xi = X[i]
            leader = archive.select_leader(rng)

            # Eq. (38): leader-guided attraction inherited from SRA
            r = rng.random(dim)
            delta_sra = r * (leader - xi) * psi

            # Eq. (39): differential perturbation
            r1, r2 = rng.choice(pop_size, size=2, replace=False)
            delta_d = delta_diff * psi * (X[r1] - X[r2])

            # Eq. (40): quantum tunneling
            delta_qt = np.zeros(dim, dtype=float)
            if rng.random() < p_tunnel:
                xi_normal = rng.normal(0.0, 1.0, size=dim)
                delta_qt = delta_q * psi * xi_normal * (ub - lb)

            # Eq. (37): MOSRA hybrid update
            x_new = xi + delta_sra + delta_d + delta_qt
            X_off[i] = np.clip(x_new, lb, ub)

        F_off = objective_fun(X_off)

        # Pareto-based environmental selection
        X_comb = np.vstack([X, X_off])
        F_comb = np.vstack([F, F_off])
        X, F = environmental_selection(X_comb, F_comb, pop_size)

        # epsilon-grid external archive maintenance
        archive.update(X_off, F_off)
        archive.update(X, F)

        should_record = (
            on_generation
            and (
                (t + 1) % max(1, history_interval) == 0
                or t == generations - 1
            )
        )
        if should_record:
            on_generation(t + 1, archive)

    return X, F, archive


# =============================================================================
# Benchmark and metric helpers
# =============================================================================

def get_problem_instance(p_name):
    name = p_name.lower()

    if name.startswith("uf"):
        return get_cec2009_problem(name)

    if name.startswith("dtlz"):
        return get_problem(name, n_obj=3)

    if name.startswith("wfg"):
        # Standard 2-objective WFG setting.
        return get_problem(name, n_var=10, n_obj=2)

    if name.startswith("zdt"):
        return get_problem(name)

    raise ValueError(
        f"Unsupported problem {p_name!r}. Use ZDT, DTLZ, WFG, or UF1-UF7."
    )


def evaluate_problem(problem, X):
    F = problem.evaluate(np.atleast_2d(X), return_values_of=["F"])
    if isinstance(F, tuple):
        F = F[0]
    return np.asarray(F, dtype=float)


def make_objective_fun(problem):
    return lambda X: evaluate_problem(problem, X)


def _sphere_pf(n=2500):
    # First octant of the unit sphere for DTLZ2/3/4.
    phi = np.linspace(0.0, np.pi / 2, int(np.sqrt(n)))
    theta = np.linspace(0.0, np.pi / 2, int(np.sqrt(n)))
    PHI, THETA = np.meshgrid(phi, theta)
    x = np.cos(THETA) * np.sin(PHI)
    y = np.sin(THETA) * np.sin(PHI)
    z = np.cos(PHI)
    F = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
    norm = np.linalg.norm(F, axis=1, keepdims=True)
    return F / np.maximum(norm, 1e-12)


def get_true_pf(problem, p_name):
    name = p_name.lower()
    t = np.linspace(0.0, 1.0, 2000)

    if name == "zdt1" or name == "zdt4":
        return np.column_stack([t, 1.0 - np.sqrt(t)])
    if name == "zdt2":
        return np.column_stack([t, 1.0 - t ** 2])
    if name == "zdt3":
        ranges = [
            (0.0000000000, 0.0830015349),
            (0.1822287280, 0.2577623634),
            (0.4093136748, 0.4538821041),
            (0.6183967944, 0.6525117038),
            (0.8233317983, 0.8518328654),
        ]
        parts = []
        for a, b in ranges:
            x = np.linspace(a, b, 300)
            y = 1.0 - np.sqrt(x) - x * np.sin(10.0 * np.pi * x)
            parts.append(np.column_stack([x, y]))
        return np.vstack(parts)
    if name == "zdt6":
        x = np.linspace(0.280775, 1.0, 2000)
        return np.column_stack([x, 1.0 - x ** 2])

    if name == "dtlz1":
        u = np.linspace(0.0, 0.5, 60)
        v = np.linspace(0.0, 0.5, 60)
        U, V = np.meshgrid(u, v)
        mask = U + V <= 0.5
        return np.column_stack([
            U[mask], V[mask], 0.5 - U[mask] - V[mask]
        ])

    if name in ("dtlz2", "dtlz3", "dtlz4"):
        return _sphere_pf()

    if name in ("dtlz5", "dtlz6"):
        a = np.linspace(0.0, np.pi / 2, 2000)
        return np.column_stack([
            np.cos(a) * np.cos(np.pi / 4),
            np.cos(a) * np.sin(np.pi / 4),
            np.sin(a),
        ])

    if name == "dtlz7":
        # Deterministic approximation of the disconnected 3-objective PF.
        rng = np.random.default_rng(2024)
        xy = rng.random((25000, 2))
        f1, f2 = xy[:, 0], xy[:, 1]
        f3 = 6.0 - (
            f1 * (1.0 + np.sin(3.0 * np.pi * f1))
            + f2 * (1.0 + np.sin(3.0 * np.pi * f2))
        )
        F = np.column_stack([f1, f2, f3])
        F = F[np.all(np.isfinite(F), axis=1)]
        fronts, _ = fast_non_dominated_sort(F)
        return F[fronts[0]]

    if name.startswith("uf"):
        try:
            return problem.pareto_front(n_pareto_points=2000)
        except Exception:
            return None

    if name.startswith("wfg"):
        # Prefer pymoo's PF generator. Different pymoo versions expose
        # slightly different signatures, so several calls are attempted.
        for kwargs in (
            {"n_pareto_points": 3000},
            {"n_points": 3000},
            {},
        ):
            try:
                pf = problem.pareto_front(**kwargs)
                if pf is not None and len(pf) > 0:
                    return np.asarray(pf, dtype=float)
            except Exception:
                pass

        # Plot/metric fallback. WFG2 is drawn with the known five visible ranges.
        if name == "wfg2":
            ranges = [
                (0.00, 0.13),
                (0.24, 0.38),
                (0.70, 0.90),
                (1.20, 1.42),
                (1.90, 2.02),
            ]
            centers = [
                (0.02, 4.00, 0.10, 3.15),
                (0.24, 3.25, 0.36, 2.35),
                (0.77, 2.40, 0.88, 1.55),
                (1.23, 1.72, 1.38, 0.76),
                (1.93, 0.82, 2.01, 0.00),
            ]
            parts = []
            for (xmin, xmax), (x0, y0, x1, y1) in zip(ranges, centers):
                x = np.linspace(xmin, xmax, 250)
                s = (x - xmin) / max(xmax - xmin, 1e-12)
                y = y0 + (y1 - y0) * (0.5 - 0.5 * np.cos(np.pi * s))
                parts.append(np.column_stack([x, y]))
            return np.vstack(parts)

        return np.column_stack([2.0 * t, 4.0 * (1.0 - t)])

    return None


def finite_rows(A):
    A = np.asarray(A, dtype=float)
    if A.ndim == 1:
        A = A.reshape(1, -1)
    return A[np.all(np.isfinite(A), axis=1)]


def calculate_gd(F, pf):
    if pf is None:
        return np.nan
    F, pf = finite_rows(F), finite_rows(pf)
    if len(F) == 0 or len(pf) == 0:
        return np.nan
    d = cdist(F, pf)
    return float(np.sqrt(np.mean(np.min(d, axis=1) ** 2)))


def calculate_igd(F, pf):
    if pf is None:
        return np.nan
    F, pf = finite_rows(F), finite_rows(pf)
    if len(F) == 0 or len(pf) == 0:
        return np.nan
    d = cdist(pf, F)
    return float(np.sqrt(np.mean(np.min(d, axis=1) ** 2)))


def calculate_sp(F):
    F = finite_rows(F)
    if len(F) <= 1:
        return 0.0
    d = cdist(F, F)
    np.fill_diagonal(d, np.inf)
    nearest = np.min(d, axis=1)
    return float(np.std(nearest, ddof=1)) if len(nearest) > 1 else 0.0


def hv_reference_point(p_name, pf, F):
    name = p_name.lower()

    if name.startswith("zdt"):
        return np.array([1.1, 1.1])
    if name.startswith("wfg"):
        return np.array([2.2, 4.4])
    if name == "dtlz1":
        return np.array([0.6, 0.6, 0.6])
    if name in ("dtlz2", "dtlz3", "dtlz4"):
        return np.array([1.1, 1.1, 1.1])
    if name in ("dtlz5", "dtlz6"):
        return np.array([1.1, 1.1, 1.25])
    if name == "dtlz7":
        return np.array([1.1, 1.1, 6.5])

    source = finite_rows(pf) if pf is not None else finite_rows(F)
    nadir = np.max(source, axis=0)
    return np.where(nadir <= 1e-12, 1.0, nadir * 1.1)


def calculate_hv(F, pf, p_name):
    F = finite_rows(F)
    if len(F) == 0:
        return np.nan
    try:
        return float(
            Hypervolume(ref_point=hv_reference_point(p_name, pf, F)).do(F)
        )
    except Exception:
        return np.nan


def metrics(F, pf, p_name):
    return {
        "GD": calculate_gd(F, pf),
        "IGD": calculate_igd(F, pf),
        "SP": calculate_sp(F),
        "HV": calculate_hv(F, pf, p_name),
    }


# =============================================================================
# Plotting
# =============================================================================

def split_by_x_gaps(points, n_segments=5):
    points = finite_rows(points)
    if len(points) <= 1:
        return [points]
    points = points[np.argsort(points[:, 0])]
    gaps = np.diff(points[:, 0])
    if len(gaps) < n_segments - 1:
        return [points]
    cut = np.sort(np.argsort(gaps)[-(n_segments - 1):] + 1)
    return [seg for seg in np.split(points, cut) if len(seg) > 0]


def plot_true_pf_2d(ax, pf, p_name):
    if pf is None or len(pf) == 0:
        return
    pf = finite_rows(pf)
    name = p_name.lower()

    if name in ("zdt3", "wfg2"):
        segments = split_by_x_gaps(pf, n_segments=5)
        first = True
        for seg in segments:
            seg = seg[np.argsort(seg[:, 0])]
            ax.plot(
                seg[:, 0], seg[:, 1],
                color="0.70", linewidth=4.0,
                label="True PF" if first else None,
                zorder=1,
            )
            first = False
    else:
        pf = pf[np.argsort(pf[:, 0])]
        ax.plot(
            pf[:, 0], pf[:, 1],
            color="0.70", linewidth=3.0,
            label="True PF", zorder=1,
        )


def save_pareto_plot(final_objs, pf, p_name, run_idx):
    path = os.path.join(IMG_DIR, f"{p_name}_Run{run_idx}.png")
    F = finite_rows(final_objs)
    name = p_name.lower()

    if F.shape[1] == 2:
        fig, ax = plt.subplots(figsize=(8, 7))
        plot_true_pf_2d(ax, pf, name)
        ax.scatter(
            F[:, 0], F[:, 1],
            facecolors="none",
            edgecolors="#8B0000",
            linewidths=1.5,
            s=55,
            label="MOSRA",
            zorder=3,
        )
        ax.set_title(f"MOSRA on {p_name.upper()}", fontsize=18, fontweight="bold")
        ax.set_xlabel(r"$f_1$", fontsize=16)
        ax.set_ylabel(r"$f_2$", fontsize=16)
        ax.legend(loc="upper right", fontsize=14)
        fig.tight_layout()
        fig.savefig(path, dpi=400)
        plt.close(fig)
        return

    if F.shape[1] == 3:
        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_subplot(111, projection="3d")
        ax.view_init(elev=30, azim=45)

        if pf is not None:
            P = finite_rows(pf)
            ax.scatter(
                P[:, 0], P[:, 1], P[:, 2],
                c="black", s=7, alpha=1.0,
                label="True PF",
            )

        ax.scatter(
            F[:, 0], F[:, 1], F[:, 2],
            facecolors="none",
            edgecolors="#8B0000",
            linewidths=1.2,
            s=45,
            label="MOSRA",
        )
        ax.set_title(f"MOSRA on {p_name.upper()}", fontsize=16, fontweight="bold")
        ax.set_xlabel("f1")
        ax.set_ylabel("f2")
        ax.set_zlabel("f3")
        ax.legend(loc="upper right")
        fig.tight_layout()
        fig.savefig(path, dpi=400)
        plt.close(fig)


# =============================================================================
# Experiment execution
# =============================================================================

def run_experiment(p_name, run_idx):
    ensure_output_dirs()

    # Stable deterministic seed independent of Python's hash randomization.
    name_seed = sum((i + 1) * ord(c) for i, c in enumerate(p_name.lower()))
    seed = name_seed + run_idx * 1000

    problem = get_problem_instance(p_name)
    objective_fun = make_objective_fun(problem)
    pf = get_true_pf(problem, p_name)
    history_rows = []

    def record_curve(generation, archive):
        if len(archive.F) == 0:
            return
        row = {
            "Problem": p_name,
            "Run": run_idx,
            "Algorithm": "MOSRA",
            "Generation": generation,
        }
        row.update(metrics(archive.F, pf, p_name))
        history_rows.append(row)

    with contextlib.redirect_stdout(io.StringIO()):
        _, _, archive = mosra(
            objective_fun=objective_fun,
            dim=problem.n_var,
            lb=problem.xl,
            ub=problem.xu,
            generations=GENERATIONS,
            pop_size=POP_SIZE,
            archive_size=ARCHIVE_SIZE,
            eps=EPS_GRID,
            seed=seed,
            on_generation=record_curve,
            history_interval=CURVE_HISTORY_INTERVAL,
        )

    if len(archive.F) == 0:
        return None

    final = archive.F.copy()
    result = {
        "Problem": p_name,
        "Run": run_idx,
        "Algorithm": "MOSRA",
        **metrics(final, pf, p_name),
        "ArchiveSize": len(final),
        "History": history_rows,
    }

    save_pareto_plot(final, pf, p_name, run_idx)
    return result


# =============================================================================
# Excel export and convergence curves
# =============================================================================

def raw_dataframe(all_res):
    rows = []
    for r in all_res:
        rows.append({
            k: v for k, v in r.items()
            if k != "History"
        })
    return pd.DataFrame(rows)


def history_dataframe(all_res):
    rows = []
    for r in all_res:
        rows.extend(r.get("History", []))
    return pd.DataFrame(rows)


def metric_summary(df_raw, metric):
    rows = []
    for p in PROBLEM_LIST:
        part = df_raw[df_raw["Problem"] == p]
        if part.empty:
            continue
        vals = pd.to_numeric(part[metric], errors="coerce")
        rows.append({
            "Problem": p.upper(),
            "Mean": vals.mean(),
            "Std": vals.std(ddof=1),
            "Best": vals.max() if metric == "HV" else vals.min(),
        })
    return pd.DataFrame(rows)


def save_results(all_res, output_path):
    if not all_res:
        return

    df_raw = raw_dataframe(all_res)
    df_hist = history_dataframe(all_res)

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        df_raw.to_excel(writer, sheet_name="Raw_Data", index=False)

        for metric in CURVE_METRICS:
            metric_summary(df_raw, metric).to_excel(
                writer, sheet_name=metric, index=False
            )

        if not df_hist.empty:
            df_hist.to_excel(writer, sheet_name="Curve_Raw", index=False)

            grouped = (
                df_hist.groupby(["Problem", "Generation"])[CURVE_METRICS]
                .mean(numeric_only=True)
                .reset_index()
            )
            for metric in CURVE_METRICS:
                grouped[["Problem", "Generation", metric]].to_excel(
                    writer,
                    sheet_name=f"Curve_{metric}_Mean",
                    index=False,
                )

    plot_convergence_curves(df_hist)


def plot_convergence_curves(df_hist):
    if df_hist.empty:
        return

    grouped = (
        df_hist.groupby(["Problem", "Generation"])[CURVE_METRICS]
        .mean(numeric_only=True)
        .reset_index()
    )

    for p_name in sorted(grouped["Problem"].unique()):
        part = grouped[grouped["Problem"] == p_name].sort_values("Generation")

        for metric in CURVE_PLOT_METRICS:
            fig, ax = plt.subplots(figsize=(7, 5))
            ax.plot(
                part["Generation"], part[metric],
                linewidth=2, label="MOSRA",
            )
            ax.set_title(
                f"{p_name.upper()} {metric} Convergence",
                fontsize=12, fontweight="bold",
            )
            ax.set_xlabel("Generation")
            ax.set_ylabel(metric)
            ax.legend(loc="best")
            fig.tight_layout()
            fig.savefig(
                os.path.join(CURVE_DIR, f"{p_name}_{metric}_curve.png"),
                dpi=300,
            )
            plt.close(fig)


# =============================================================================
# Main
# =============================================================================

def main():
    ensure_output_dirs()
    print(f"=== MOSRA (Output: {RESULT_DIR}) ===")
    print(
        "=== Parallel Execution Mode Enabled "
        f"(Max Workers: {MAX_WORKERS if MAX_WORKERS else 'Auto'}) ==="
    )

    tasks = [
        (p_name, run_idx)
        for p_name in PROBLEM_LIST
        for run_idx in range(1, RUNS_PER_PROBLEM + 1)
    ]

    output_excel = os.path.join(RESULT_DIR, "MOSRA_Results.xlsx")
    all_res = []

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=MAX_WORKERS
    ) as executor:
        future_to_task = {
            executor.submit(run_experiment, p, r): (p, r)
            for p, r in tasks
        }

        done = 0
        for future in concurrent.futures.as_completed(future_to_task):
            p_name, run_idx = future_to_task[future]
            done += 1
            try:
                res = future.result()
                if res is None:
                    print(f"[{done}/{len(tasks)}] Failed: {p_name} Run {run_idx}")
                    continue

                all_res.append(res)
                print(
                    f"[{done}/{len(tasks)}] Finished: "
                    f"{p_name.upper()} Run {run_idx} | "
                    f"HV={res['HV']:.6g} IGD={res['IGD']:.6g}"
                )

                try:
                    save_results(all_res, output_excel)
                except PermissionError:
                    print(
                        f"Warning: close {output_excel!r} if it is open."
                    )
            except Exception as exc:
                print(
                    f"[{done}/{len(tasks)}] "
                    f"{p_name.upper()} Run {run_idx} error: {exc}"
                )

    print("All runs finished.")
    if all_res:
        save_results(all_res, output_excel)
        print(f"Results saved to {output_excel}")


if __name__ == "__main__":
    main()
