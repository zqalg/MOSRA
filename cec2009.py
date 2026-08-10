import numpy as np


class CEC2009UFProblem:
    """Self-contained CEC2009 UF1-UF7 problem interface."""

    def __init__(self, name, n_var=30):
        self.name = name.lower()
        self.n_var = int(n_var)
        self.n_obj = 2
        self.n_ieq_constr = 0

        if self.name == "uf3":
            self.xl = np.zeros(self.n_var)
            self.xu = np.ones(self.n_var)
        elif self.name == "uf4":
            self.xl = np.array([0.0] + [-2.0] * (self.n_var - 1), dtype=float)
            self.xu = np.array([1.0] + [2.0] * (self.n_var - 1), dtype=float)
        else:
            self.xl = np.array([0.0] + [-1.0] * (self.n_var - 1), dtype=float)
            self.xu = np.array([1.0] + [1.0] * (self.n_var - 1), dtype=float)

    def evaluate(self, X, return_values_of=("F",), **kwargs):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        F = self._evaluate_F(X)

        if return_values_of is None:
            return F

        keys = list(return_values_of)
        outs = []
        for key in keys:
            if key == "F":
                outs.append(F)
            elif key == "G":
                outs.append(None)
            else:
                outs.append(None)
        return outs[0] if len(outs) == 1 else tuple(outs)

    def pareto_front(self, n_pareto_points=1000, **kwargs):
        t = np.linspace(0.0, 1.0, int(n_pareto_points))
        if self.name in ("uf1", "uf2", "uf3"):
            return np.column_stack([t, 1.0 - np.sqrt(t)])
        if self.name == "uf4":
            return np.column_stack([t, 1.0 - t ** 2])
        if self.name == "uf5":
            return np.column_stack([t, 1.0 - t])
        if self.name == "uf6":
            # Disconnected shape is problem-dependent; dense analytic guide for metrics/plotting.
            return np.column_stack([t, 1.0 - t])
        if self.name == "uf7":
            s = np.power(t, 0.2)
            return np.column_stack([s, 1.0 - s])
        return None

    def _split(self):
        j = np.arange(2, self.n_var + 1, dtype=float)
        odd = (j.astype(int) % 2 == 1)
        even = ~odd
        return j, odd, even

    @staticmethod
    def _sum_count(values, mask):
        part = values[:, mask]
        if part.shape[1] == 0:
            return np.zeros(values.shape[0]), 1
        return np.sum(part, axis=1), part.shape[1]

    def _common_y(self, X):
        x1 = X[:, [0]]
        Xj = X[:, 1:]
        j, odd, even = self._split()
        y = Xj - np.sin(6.0 * np.pi * x1 + j * np.pi / self.n_var)
        return x1[:, 0], y, j, odd, even

    def _evaluate_F(self, X):
        method = getattr(self, "_" + self.name, None)
        if method is None:
            raise ValueError(f"Unsupported problem: {self.name}")
        return method(X)

    def _uf1(self, X):
        x1, y, _, odd, even = self._common_y(X)
        s1, n1 = self._sum_count(y ** 2, odd)
        s2, n2 = self._sum_count(y ** 2, even)
        return np.column_stack([
            x1 + 2.0 * s1 / n1,
            1.0 - np.sqrt(np.maximum(x1, 0.0)) + 2.0 * s2 / n2,
        ])

    def _uf2(self, X):
        x1 = X[:, [0]]
        Xj = X[:, 1:]
        j, odd, even = self._split()
        phase = 6.0 * np.pi * x1 + j * np.pi / self.n_var
        base = 0.3 * x1 ** 2 * np.cos(
            24.0 * np.pi * x1 + 4.0 * j * np.pi / self.n_var
        ) + 0.6 * x1
        y = np.zeros_like(Xj)
        y[:, odd] = Xj[:, odd] - base[:, odd] * np.cos(phase[:, odd])
        y[:, even] = Xj[:, even] - base[:, even] * np.sin(phase[:, even])
        s1, n1 = self._sum_count(y ** 2, odd)
        s2, n2 = self._sum_count(y ** 2, even)
        x = x1[:, 0]
        return np.column_stack([
            x + 2.0 * s1 / n1,
            1.0 - np.sqrt(np.maximum(x, 0.0)) + 2.0 * s2 / n2,
        ])

    def _uf3(self, X):
        x1 = X[:, [0]]
        Xj = X[:, 1:]
        j, odd, even = self._split()
        exponent = 0.5 * (1.0 + 3.0 * (j - 2.0) / (self.n_var - 2.0))
        y = Xj - x1 ** exponent
        p = np.cos(20.0 * np.pi * y / np.sqrt(j))
        s1, n1 = self._sum_count(y ** 2, odd)
        s2, n2 = self._sum_count(y ** 2, even)
        prod1 = np.prod(p[:, odd], axis=1)
        prod2 = np.prod(p[:, even], axis=1)
        x = x1[:, 0]
        return np.column_stack([
            x + 2.0 * (4.0 * s1 - 2.0 * prod1 + 2.0) / n1,
            1.0 - np.sqrt(np.maximum(x, 0.0))
            + 2.0 * (4.0 * s2 - 2.0 * prod2 + 2.0) / n2,
        ])

    def _uf4(self, X):
        x1, y, _, odd, even = self._common_y(X)
        h = np.abs(y) / (1.0 + np.exp(2.0 * np.abs(y)))
        s1, n1 = self._sum_count(h, odd)
        s2, n2 = self._sum_count(h, even)
        return np.column_stack([
            x1 + 2.0 * s1 / n1,
            1.0 - x1 ** 2 + 2.0 * s2 / n2,
        ])

    def _uf5(self, X):
        x1, y, _, odd, even = self._common_y(X)
        N, eps = 10.0, 0.1
        h = 2.0 * y ** 2 - np.cos(4.0 * np.pi * y) + 1.0
        s1, n1 = self._sum_count(h, odd)
        s2, n2 = self._sum_count(h, even)
        penalty = (0.5 / N + eps) * np.abs(np.sin(2.0 * N * np.pi * x1))
        return np.column_stack([
            x1 + penalty + 2.0 * s1 / n1,
            1.0 - x1 + penalty + 2.0 * s2 / n2,
        ])

    def _uf6(self, X):
        x1, y, j, odd, even = self._common_y(X)
        N, eps = 2.0, 0.1
        p = np.cos(20.0 * np.pi * y / np.sqrt(j))
        s1, n1 = self._sum_count(y ** 2, odd)
        s2, n2 = self._sum_count(y ** 2, even)
        prod1 = np.prod(p[:, odd], axis=1)
        prod2 = np.prod(p[:, even], axis=1)
        penalty = 2.0 * (0.5 / N + eps) * np.sin(2.0 * N * np.pi * x1)
        penalty = np.maximum(0.0, penalty)
        return np.column_stack([
            x1 + penalty + 2.0 * (4.0 * s1 - 2.0 * prod1 + 2.0) / n1,
            1.0 - x1 + penalty
            + 2.0 * (4.0 * s2 - 2.0 * prod2 + 2.0) / n2,
        ])

    def _uf7(self, X):
        x1, y, _, odd, even = self._common_y(X)
        s1, n1 = self._sum_count(y ** 2, odd)
        s2, n2 = self._sum_count(y ** 2, even)
        xterm = np.power(np.maximum(x1, 0.0), 0.2)
        return np.column_stack([
            xterm + 2.0 * s1 / n1,
            1.0 - xterm + 2.0 * s2 / n2,
        ])


def get_cec2009_problem(name):
    name = name.lower()
    if name in {f"uf{i}" for i in range(1, 8)}:
        return CEC2009UFProblem(name)
    raise ValueError(
        f"This MOSRA release currently includes CEC2009 UF1-UF7 only; got {name!r}."
    )
