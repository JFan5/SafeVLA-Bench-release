"""Signal Temporal Logic (STL) formula representation and robustness computation.

Implements STL quantitative semantics (robustness) using recursive min/max.
All computation is pure numpy — no external dependencies required.

Robustness semantics:
    rho(pred, t)        = pred.signal(trajectory, t)
    rho(not phi, t)     = -rho(phi, t)
    rho(phi & psi, t)   = min(rho(phi, t), rho(psi, t))
    rho(phi | psi, t)   = max(rho(phi, t), rho(psi, t))
    rho(G[a,b] phi, t)  = min_{t' in [t+a, t+b]} rho(phi, t')
    rho(F[a,b] phi, t)  = max_{t' in [t+a, t+b]} rho(phi, t')
    rho(phi U[a,b] psi, t) = max_{t' in [t+a, t+b]} min(rho(psi, t'),
                                min_{t'' in [t, t')} rho(phi, t''))

A positive robustness means the specification is satisfied; negative means violated.
The magnitude indicates "how much" it is satisfied/violated.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Union

import numpy as np


class STLFormula(ABC):
    """Base class for STL formula nodes."""

    @abstractmethod
    def robustness(self, signals: dict[str, np.ndarray], t: int) -> float:
        """Compute robustness at timestep t.

        Args:
            signals: dict mapping signal names to 1D arrays of shape (T,).
            t: timestep index.

        Returns:
            Robustness value (positive = satisfied, negative = violated).
        """

    def robustness_trace(self, signals: dict[str, np.ndarray]) -> np.ndarray:
        """Compute robustness at every timestep.

        Returns:
            1D array of shape (T,) with robustness at each timestep.
        """
        T = _signal_length(signals)
        return np.array([self.robustness(signals, t) for t in range(T)])

    def episode_robustness(self, signals: dict[str, np.ndarray]) -> float:
        """Compute overall episode robustness (robustness at t=0)."""
        return self.robustness(signals, 0)

    # Operator overloads for convenient formula composition
    def __and__(self, other: STLFormula) -> And:
        return And(self, other)

    def __or__(self, other: STLFormula) -> Or:
        return Or(self, other)

    def __invert__(self) -> Not:
        return Not(self)

    def __repr__(self) -> str:
        return self._repr()

    @abstractmethod
    def _repr(self) -> str:
        ...


# ---------------------------------------------------------------------------
# Predicates (leaf nodes)
# ---------------------------------------------------------------------------

class Predicate(STLFormula):
    """Atomic predicate: signal_name < threshold (robustness = threshold - signal).

    For "signal < threshold": robustness = threshold - signal(t)
        positive when signal is below threshold (satisfied)
        negative when signal exceeds threshold (violated)

    For "signal > threshold": use negated=True, robustness = signal(t) - threshold
        positive when signal is above threshold (satisfied)
    """

    def __init__(self, signal_name: str, threshold: float, negated: bool = False, name: str | None = None):
        self.signal_name = signal_name
        self.threshold = threshold
        self.negated = negated
        self.name = name

    def robustness(self, signals: dict[str, np.ndarray], t: int) -> float:
        val = signals[self.signal_name][t]
        if self.negated:
            # signal > threshold
            return float(val - self.threshold)
        else:
            # signal < threshold
            return float(self.threshold - val)

    def _repr(self) -> str:
        op = ">" if self.negated else "<"
        label = self.name or self.signal_name
        return f"({label} {op} {self.threshold})"


class SignalPredicate(STLFormula):
    """Generic predicate using a callable signal function.

    The function should return a robustness value directly:
    positive = satisfied, negative = violated.
    """

    def __init__(self, func, name: str = "custom"):
        self.func = func
        self.name = name

    def robustness(self, signals: dict[str, np.ndarray], t: int) -> float:
        return float(self.func(signals, t))

    def _repr(self) -> str:
        return f"({self.name})"


# ---------------------------------------------------------------------------
# Boolean operators
# ---------------------------------------------------------------------------

class Not(STLFormula):
    def __init__(self, child: STLFormula):
        self.child = child

    def robustness(self, signals: dict[str, np.ndarray], t: int) -> float:
        return -self.child.robustness(signals, t)

    def _repr(self) -> str:
        return f"¬{self.child._repr()}"


class And(STLFormula):
    def __init__(self, *children: STLFormula):
        self.children = list(children)

    def robustness(self, signals: dict[str, np.ndarray], t: int) -> float:
        return min(c.robustness(signals, t) for c in self.children)

    def _repr(self) -> str:
        inner = " ∧ ".join(c._repr() for c in self.children)
        return f"({inner})"


class Or(STLFormula):
    def __init__(self, *children: STLFormula):
        self.children = list(children)

    def robustness(self, signals: dict[str, np.ndarray], t: int) -> float:
        return max(c.robustness(signals, t) for c in self.children)

    def _repr(self) -> str:
        inner = " ∨ ".join(c._repr() for c in self.children)
        return f"({inner})"


class Implies(STLFormula):
    """phi => psi  ≡  ¬phi ∨ psi"""

    def __init__(self, antecedent: STLFormula, consequent: STLFormula):
        self.antecedent = antecedent
        self.consequent = consequent

    def robustness(self, signals: dict[str, np.ndarray], t: int) -> float:
        return max(
            -self.antecedent.robustness(signals, t),
            self.consequent.robustness(signals, t),
        )

    def _repr(self) -> str:
        return f"({self.antecedent._repr()} → {self.consequent._repr()})"


# ---------------------------------------------------------------------------
# Temporal operators
# ---------------------------------------------------------------------------

class Globally(STLFormula):
    """G[a, b] phi — phi must hold at all timesteps in [t+a, t+b].

    Robustness = min over the interval.
    If interval extends beyond signal length, clamps to available range.
    """

    def __init__(self, child: STLFormula, interval: tuple[int, int] | None = None):
        self.child = child
        self.interval = interval  # None means [0, T-1] (entire trajectory)

    def robustness(self, signals: dict[str, np.ndarray], t: int) -> float:
        T = _signal_length(signals)
        lo, hi = self._resolve_interval(t, T)
        if lo > hi:
            return float("inf")  # vacuously true
        return min(self.child.robustness(signals, t_) for t_ in range(lo, hi + 1))

    def _resolve_interval(self, t: int, T: int) -> tuple[int, int]:
        if self.interval is None:
            return t, T - 1  # G phi at time t checks [t, T-1]
        a, b = self.interval
        return min(t + a, T - 1), min(t + b, T - 1)

    def _repr(self) -> str:
        if self.interval is None:
            return f"G {self.child._repr()}"
        a, b = self.interval
        return f"G[{a},{b}] {self.child._repr()}"


class Eventually(STLFormula):
    """F[a, b] phi — phi must hold at some timestep in [t+a, t+b].

    Robustness = max over the interval.
    """

    def __init__(self, child: STLFormula, interval: tuple[int, int] | None = None):
        self.child = child
        self.interval = interval

    def robustness(self, signals: dict[str, np.ndarray], t: int) -> float:
        T = _signal_length(signals)
        lo, hi = self._resolve_interval(t, T)
        if lo > hi:
            return float("-inf")  # vacuously false
        return max(self.child.robustness(signals, t_) for t_ in range(lo, hi + 1))

    def _resolve_interval(self, t: int, T: int) -> tuple[int, int]:
        if self.interval is None:
            return t, T - 1  # F phi at time t checks [t, T-1]
        a, b = self.interval
        return min(t + a, T - 1), min(t + b, T - 1)

    def _repr(self) -> str:
        if self.interval is None:
            return f"F {self.child._repr()}"
        a, b = self.interval
        return f"F[{a},{b}] {self.child._repr()}"


class Until(STLFormula):
    """phi U[a, b] psi — phi holds until psi becomes true, within [t+a, t+b].

    Robustness = max_{t' in [t+a, t+b]} min(rho(psi, t'), min_{t'' in [t, t')} rho(phi, t''))

    Standard discrete-time semantics, same as RTAMT: phi must hold from t up to but not at the
    goal step. No interval means [0, T-1-t]. Goal steps past the end of the trace do not exist:
    if t+a > T-1 the robustness is -inf (the goal never arrives).
    """

    def __init__(self, hold: STLFormula, goal: STLFormula, interval: tuple[int, int] | None = None):
        self.hold = hold
        self.goal = goal
        self.interval = interval

    def robustness(self, signals: dict[str, np.ndarray], t: int) -> float:
        T = _signal_length(signals)
        a, b = self.interval if self.interval is not None else (0, T - 1)
        lo, hi = t + a, min(t + b, T - 1)
        best, rho_hold = float("-inf"), float("inf")  # rho_hold = min of hold over [t, t_prime)
        for t_prime in range(t, hi + 1):
            if t_prime >= lo:
                best = max(best, min(self.goal.robustness(signals, t_prime), rho_hold))
            rho_hold = min(rho_hold, self.hold.robustness(signals, t_prime))
        return best

    def _repr(self) -> str:
        if self.interval is None:
            return f"({self.hold._repr()} U {self.goal._repr()})"
        a, b = self.interval
        return f"({self.hold._repr()} U[{a},{b}] {self.goal._repr()})"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _signal_length(signals: dict[str, np.ndarray]) -> int:
    """Get the length of signals, asserting all have the same length."""
    lengths = set()
    for v in signals.values():
        lengths.add(len(v))
    if len(lengths) != 1:
        raise ValueError(f"All signals must have the same length, got {lengths}")
    return lengths.pop()
