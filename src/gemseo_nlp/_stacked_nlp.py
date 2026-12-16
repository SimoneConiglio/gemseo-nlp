"""Stack GEMSEO constraints into one sparse NLP constraint block.

Solvers such as IPOPT and Uno expect ``c_L <= c(x) <= c_U`` with one Jacobian in
coordinate (COO) format. This module builds that block from an
:class:`.OptimizationProblem` after GEMSEO's preprocessing (normalization, database):

- constraints whose original function is an :class:`.MDOLinearFunction` come first;
  their Jacobian is read once at ``x_0`` (already in GEMSEO's database), stored with
  its exact sparsity pattern and never evaluated again;
- nonlinear constraints follow; their pattern is dense, unless their Jacobian at
  ``x_0`` is a SciPy sparse matrix, in which case that pattern is assumed constant;
- equality constraints get ``c_L = c_U = 0`` and inequality ones ``c_L = -inf``,
  ``c_U = 0`` (GEMSEO convention ``g(x) <= 0``, so no sign flip is needed).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from gemseo.algos.stop_criteria import TerminationCriterion
from gemseo.core.mdo_functions.mdo_function import MDOFunction
from gemseo.core.mdo_functions.mdo_linear_function import MDOLinearFunction
from numpy import arange
from numpy import atleast_1d
from numpy import atleast_2d
from numpy import clip
from numpy import concatenate
from numpy import full
from numpy import inf
from numpy import int64
from numpy import ndarray
from numpy import real
from numpy import repeat
from numpy import tile
from numpy import zeros
from scipy.sparse import coo_array
from scipy.sparse import csr_array
from scipy.sparse import issparse

if TYPE_CHECKING:
    from gemseo.algos.optimization_problem import OptimizationProblem


@dataclass
class _Block:
    """One GEMSEO constraint inside the stacked constraint vector."""

    function: MDOFunction
    is_linear: bool
    is_equality: bool
    row_offset: int
    size: int
    rows: ndarray
    """The local row indices of the structural non-zeros."""
    cols: ndarray
    """The column indices of the structural non-zeros."""
    is_sparse: bool
    constant_values: ndarray | None
    """The Jacobian values for linear constraints, ``None`` otherwise."""


def _as_2d(jac, n: int):
    if issparse(jac):
        return csr_array(jac)
    jac = atleast_2d(real(jac))
    if jac.shape[1] != n:
        jac = jac.reshape(-1, n)
    return jac


class TerminationGuard:
    """Remember a GEMSEO termination criterion raised inside a solver callback.

    Some solvers (e.g. Uno) catch exceptions raised in callbacks and treat them as
    evaluation errors; the guard keeps the exception so that the library can stop
    the solver and re-raise it afterwards, as GEMSEO expects.
    """

    def __init__(self) -> None:
        self.exception: TerminationCriterion | None = None

    def wrap(self, function):
        def wrapped(*args):
            try:
                return function(*args)
            except TerminationCriterion as error:
                if self.exception is None:
                    self.exception = error
                raise

        return wrapped

    def reraise(self) -> None:
        if self.exception is not None:
            raise self.exception


class StackedNLP:
    """The objective and stacked constraints of a GEMSEO problem in NLP form."""

    def __init__(
        self,
        problem: OptimizationProblem,
        x_0: ndarray,
        lower: ndarray | None = None,
        upper: ndarray | None = None,
    ) -> None:
        self.problem = problem
        # Solvers may step outside the bounds by round-off (or bound relaxation);
        # GEMSEO rejects such points, so every callback projects onto the bounds.
        self._lower = full(x_0.size, -inf) if lower is None else lower
        self._upper = full(x_0.size, inf) if upper is None else upper
        self.n = x_0.size
        constraints = list(problem.constraints)
        constraints.sort(key=lambda c: not isinstance(c.original, MDOLinearFunction))
        self.blocks: list[_Block] = []
        offset = 0
        n = self.n
        for constraint in constraints:
            is_linear = isinstance(constraint.original, MDOLinearFunction)
            jac = _as_2d(constraint.jac(x_0), n)
            size = jac.shape[0]
            is_sparse = issparse(jac)
            if is_linear:
                coo = coo_array(jac)
                coo.eliminate_zeros()
                rows, cols, values = coo.row, coo.col, coo.data.copy()
                if rows.size == 0:  # keep at least one entry per block
                    rows, cols, values = zeros(1, int64), zeros(1, int64), zeros(1)
            elif is_sparse:
                coo = coo_array(jac)
                rows, cols, values = coo.row, coo.col, None
            else:
                rows = repeat(arange(size), n)
                cols = tile(arange(n), size)
                values = None
            self.blocks.append(
                _Block(
                    function=constraint,
                    is_linear=is_linear,
                    is_equality=constraint.f_type == MDOFunction.ConstraintType.EQ,
                    row_offset=offset,
                    size=size,
                    rows=rows.astype(int64),
                    cols=cols.astype(int64),
                    is_sparse=is_sparse,
                    constant_values=values,
                )
            )
            offset += size
        self.m = offset
        self.lower = full(self.m, -inf)
        self.upper = zeros(self.m)
        for block in self.blocks:
            if block.is_equality:
                self.lower[block.row_offset : block.row_offset + block.size] = 0.0
        if self.blocks:
            self.jac_rows = concatenate([b.rows + b.row_offset for b in self.blocks])
            self.jac_cols = concatenate([b.cols for b in self.blocks])
        else:
            self.jac_rows = zeros(0, int64)
            self.jac_cols = zeros(0, int64)
        self.nnz = self.jac_rows.size
        self.n_linear_rows = sum(b.size for b in self.blocks if b.is_linear)

    # ------------------------------------------------------------------ flags
    def _all_linear(self, equality: bool) -> bool:
        blocks = [b for b in self.blocks if b.is_equality == equality]
        return bool(blocks) and all(b.is_linear for b in blocks)

    @property
    def equality_jacobian_is_constant(self) -> bool:
        return self._all_linear(True)

    @property
    def inequality_jacobian_is_constant(self) -> bool:
        return self._all_linear(False)

    # ------------------------------------------------------------- callbacks
    def project(self, x: ndarray) -> ndarray:
        return clip(x, self._lower, self._upper)

    def objective(self, x: ndarray) -> float:
        x = self.project(x)
        return float(real(atleast_1d(self.problem.objective.evaluate(x))[0]))

    def gradient(self, x: ndarray) -> ndarray:
        x = self.project(x)
        return real(self.problem.objective.jac(x)).ravel()

    def constraints(self, x: ndarray) -> ndarray:
        x = self.project(x)
        if not self.blocks:
            return zeros(0)
        return concatenate([
            real(atleast_1d(b.function.evaluate(x))).ravel() for b in self.blocks
        ])

    def _block_jacobian_values(self, block: _Block, x: ndarray) -> ndarray:
        if block.is_linear:
            return block.constant_values
        jac = _as_2d(block.function.jac(x), self.n)
        if block.is_sparse:
            jac = csr_array(jac)
            values = jac[block.rows, block.cols]
            if abs(abs(values).sum() - abs(jac.data).sum()) > 1e-12 * (1 + abs(jac.data).sum()):
                msg = (
                    f"The sparsity pattern of the Jacobian of {block.function.name} "
                    "changed since the initial point; non-zeros would be lost."
                )
                raise ValueError(msg)
            return values
        if issparse(jac):
            jac = jac.toarray()
        return jac.ravel()

    def jacobian_values(self, x: ndarray) -> ndarray:
        x = self.project(x)
        if not self.blocks:
            return zeros(0)
        return concatenate([self._block_jacobian_values(b, x) for b in self.blocks])

    def jacobian_matrix(self, x: ndarray) -> csr_array:
        return csr_array(
            (self.jacobian_values(x), (self.jac_rows, self.jac_cols)),
            shape=(self.m, self.n),
        )
