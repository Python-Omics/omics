# This file is part of pythomics, a Python port of mixOmics.
#
# pythomics is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3.
#
# SPDX-License-Identifier: AGPL-3.0-only

from .mint_helpers import *
from .mint_helpers import _g
from .rcc_utilities import explained_variance

"""Port of the internal block engine of mixOmics.

The module ports ``mixOmics::internal_mint.block`` and the two iteration
routines that it uses, ``sparse.mint.block_iteration`` and
``sparse.rgcca_iteration``.  The MINT models and the native block models
share this engine.
"""

# --------------------------
# internal_mint.block()
# --------------------------

@dataclass
class InternalMintBlockResult:
    A: list  # the centred and scaled blocks that were used for the fit
    indY: int
    ncomp: list
    mode: str
    variates: list  # one array (n, ncomp[k]) per block
    loadings: list  # one array (p_k, ncomp[k]) per block
    variates_partial: list  # one dictionary per block and study, or None when tau is set
    loadings_partial: list  # one dictionary per block and study, or None when tau is set
    study: np.ndarray
    crit: list  # the convergence criterion of every component
    iter: list  # the number of iterations of every component
    tau: list  # the tau that was used, or None when tau is None
    design: np.ndarray
    scheme: str
    tol: float
    max_iter: int
    scale: bool
    loadings_star: list | None = None
    AVE: dict | None = None
    mat_c: np.ndarray | None = None
    prop_expl_var: list | None = None


def _build_tau_matrix(tau, N, J):
    """
    Replica:
    if (is.vector(tau))
        tau = matrix(rep(tau, N), nrow = N, ncol = length(tau), byrow = TRUE)

    A scalar tau, such as 0.5, is the same value for every block and
    every component.  A list of length N is used as it is, one value per
    component.
    """
    if isinstance(tau, str):
        if tau != "optimal":
            raise ValueError(
                "tau must be 'optimal', a vector of length J, or a list of "
                "length N of such vectors."
            )
        return ["optimal"] * N

    # scalar tau (e.g. tau=0.5) means the same fixed value for every block and component
    if np.isscalar(tau):
        return [[float(tau)] * J for _ in range(N)]

    tau_list = list(tau)
    # When the first element is a list of length J, or the string "optimal",
    # the values are already given per component.
    first = tau_list[0]
    already_per_comp = isinstance(first, str) or hasattr(first, "__len__")

    if already_per_comp:
        if len(tau_list) != N:
            raise ValueError(
                f"the tau of every component must have length N={N}."
            )
        return tau_list
    else:
        if len(tau_list) != J:
            raise ValueError(
                f"tau must have length J={J} (one per block)."
            )
        return [list(tau_list)] * N


def _column_correlations(X, Y):
    """Return Pearson correlations between columns of X and columns of Y."""
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    denom = np.sqrt(np.sum(Xc ** 2, axis=0))[:, None] * np.sqrt(
        np.sum(Yc ** 2, axis=0)
    )[None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        return (Xc.T @ Yc) / denom


def _missing_aware_projection(A, loading, is_na_A, ind_NA):
    """Project rows using only observed coordinates, as mixOmics does."""
    A = np.asarray(A, dtype=float)
    loading = np.asarray(loading, dtype=float).ravel()
    is_na_A = np.asarray(is_na_A, dtype=bool)
    scores = A @ loading
    denominator = np.full(A.shape[0], loading @ loading, dtype=float)
    rows = np.asarray(ind_NA, dtype=int)
    if rows.size:
        observed_loadings = np.broadcast_to(loading, (rows.size, loading.size)).copy()
        observed_loadings[is_na_A[rows]] = 0.0
        denominator[rows] = np.sum(observed_loadings ** 2, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        scores = scores / denominator
    scores[np.isnan(scores)] = 0.0
    return scores


def internal_mint_block(A, indY=None, design=None, ncomp=None, scheme="horst", scale=True, init="svd.single", tol=1e-6,
                        mode="canonical", max_iter=100, study=None, keepA=None, penalty=None, all_outputs=False, tau=None,
                        normalize_svd_sign=True, handle_missing=False, initialisation=None):
    """
    **notas**
    - R only implements the one-model mode; the multi-model mode still
      needs the tuning of MINT.
    - handle_missing enables the mixOmics-compatible handling of the
      missing values of the two-block, single-study PLS path.
    - the extended outputs (AVE, prop_expl_var, loadings.Astar and mat.c)
      are only computed when all_outputs is true.

    Param:
    A: list of np.ndarray, length J; the blocks of data (not centred, the
    function centres them per study)
    indY: int or None; the 0-based index of the response block (used by
    the modes "classic" and "regression" in the deflation, and by
    init="svd")
    design: np.ndarray (J, J), optional; the design matrix; by default
        every block is connected to the other ones (1 - identity)
    ncomp: list of int, length J, optional; the number of components of
        every block; by default one for all of them
    scheme: {"horst", "factorial", "centroid"}
    scale: bool; whether every block is scaled (besides centred) per study
    init: {"svd", "svd.single"}
    tol, max_iter: the convergence criteria of the inner loop
    mode: {"canonical", "classic", "invariant", "regression"}
    study: array-like, shape (n,), optional; the study of every sample;
        by default a single fake study (a standard multi-block analysis,
        without MINT)
    keepA: list of length N (=max ncomp), optional; keepA[comp] is a list
        of length J (the keepX of every block for that component, or
        None when the block is not sparse)
    penalty: list of length J, optional; the continuous L1 penalty of
        every block (the same for all the components; an alternative to
        keepA)
    all_outputs: bool
    tau: None, "optimal", a vector of length J, or a list of length N of
        such vectors or "optimal"
        - None (the default): sparse_mint_block_iteration is used (with
          the study)
        - any other value: sparse_rgcca_iteration is used (the ridge
          flavour of RGCCA; the study only affects the initial
          centring, not the iteration itself).
    normalize_svd_sign: bool; True (default) applies pythomics' deterministic
        SVD sign convention. Set to False to match mixOmics/R's LAPACK signs.

    Returns: InternalMintBlockResult
    """

    J = len(A)
    A = [np.asarray(a, dtype=float) for a in A]
    n = A[0].shape[0]

    if design is None:
        design = 1 - np.eye(J)
    else:
        design = np.asarray(design, dtype=float)

    if ncomp is None:
        ncomp = [1] * J

    if study is None:
        study = np.zeros(n, dtype=int)
    study = np.asarray(study)

    # --- centring (and the optional scaling) per study, per block ---
    mean_centered = [mean_centering_per_study(a, study, scale) for a in A]
    A = [mc.data for mc in mean_centered]
    levels = mean_centered[0].levels

    misdata = [False] * J
    is_na_A = [None] * J
    ind_NA = [None] * J
    ind_NA_col = [None] * J
    misdata_all = False
    if handle_missing:
        misdata = [bool(np.isnan(block).any()) for block in A]
        misdata_all = any(misdata)
        if misdata_all:
            is_na_A = [
                np.isnan(block) if misdata[q] else None
                for q, block in enumerate(A)
            ]
            ind_NA = [
                np.flatnonzero(mask.any(axis=1)) if mask is not None else None
                for mask in is_na_A
            ]
            ind_NA_col = [
                np.flatnonzero(mask.any(axis=0)) if mask is not None else None
                for mask in is_na_A
            ]

    pjs = [a.shape[1] for a in A]
    R = [a.copy() for a in A]
    N = max(ncomp)
    ndefl = [c - 1 for c in ncomp]

    tau_matrix = _build_tau_matrix(tau, N, J) if tau is not None else None

    variates_A = [np.full((n, N), np.nan) for _ in range(J)]
    loadings_A = [np.full((pjs[k], N), np.nan) for k in range(J)]

    if tau is None:
        loadings_partial_A = [
            {lvl: np.full((pjs[k], N), np.nan) for lvl in levels} for k in range(J)
        ]
        variates_partial_A = [
            {lvl: np.full(((study == lvl).sum(), N), np.nan) for lvl in levels}
            for k in range(J)
        ]
    else:
        loadings_partial_A = None
        variates_partial_A = None

    crit_all = []
    iter_all = []
    tau_all = []
    ave_inner_values = []

    loadings_star = (
        [np.full((pjs[k], N), np.nan) for k in range(J)] if all_outputs else None
    )
    P = [np.full((pjs[k], N), np.nan) for k in range(J)] if all_outputs else None
    pdefl_current = None

    mat_c = None
    if all_outputs and J == 2 and len(levels) == 1:
        mat_c = np.zeros((pjs[0], N))

    for comp in range(N):  # comp: 0-index
        if misdata_all:
            for q in range(J):
                if misdata[q]:
                    R[q][is_na_A[q]] = 0.0
        if initialisation is not None:
            loadings_init = [
                np.asarray(values, dtype=float).ravel()
                for values in initialisation[comp]
            ]
        else:
            loadings_init = initialisation_by_svd(
                R, indY=indY, init=init, normalize_sign=normalize_svd_sign
            )
        keepA_comp = keepA[comp] if keepA is not None else [None] * J

        if tau is None:
            result = sparse_mint_block_iteration(
                R, design, study, loadings_init, keepA=keepA_comp, penalty=penalty,
                scheme=scheme, max_iter=max_iter, tol=tol, all_outputs=all_outputs,
                misdata=misdata, is_na_A=is_na_A, ind_NA=ind_NA,
            )
        else:
            result = sparse_rgcca_iteration(
                R, design, tau=tau_matrix[comp], scheme=scheme, init=init,
                tol=tol, max_iter=max_iter, penalty=penalty, keepA=keepA_comp,
                all_outputs=all_outputs,
            )

        for k in range(J):
            loadings_A[k][:, comp] = result.loadings_A[k]
            variates_A[k][:, comp] = result.variates_A[:, k]
            if tau is None:
                for lvl in levels:
                    loadings_partial_A[k][lvl][:, comp] = result.loadings_partial_A_comp[k][lvl]
                    variates_partial_A[k][lvl][:, comp] = result.variates_partial_A_comp[k][lvl]

        crit_all.append(result.crit)
        iter_all.append(result.iter)
        if tau is not None:
            tau_all.append(result.tau)
        if all_outputs:
            ave_inner_values.append(result.AVE_inner)

        if mat_c is not None:
            t_comp = result.variates_A[:, 0]
            if misdata[0]:
                x_residual = np.where(is_na_A[0], 0.0, R[0])
                numerator = x_residual.T @ t_comp
                denominator = np.full(R[0].shape[1], t_comp @ t_comp)
                missing_columns = ind_NA_col[0]
                if missing_columns.size:
                    observed = ~is_na_A[0][:, missing_columns]
                    denominator[missing_columns] = np.sum(
                        observed * (t_comp[:, None] ** 2), axis=0
                    )
                with np.errstate(divide="ignore", invalid="ignore"):
                    mat_c[:, comp] = numerator / denominator
            else:
                mat_c[:, comp] = (R[0].T @ t_comp) / (t_comp @ t_comp)

        # the deflation, when it is not the last component
        if N != 1 and comp != N - 1:
            resdefl, pdefl = defl_select(
                result.variates_A, R, nncomp=ndefl, nn=comp + 1, nbloc=J,
                indY=indY, mode=mode, aa=result.loadings_A,
                misdata=misdata if misdata_all else None,
                is_na_A=is_na_A if misdata_all else None,
                ind_NA=ind_NA_col if misdata_all else None,
            )
            R = resdefl
            pdefl_current = pdefl

        if all_outputs:
            if comp > 0 and pdefl_current is not None:
                for k in range(J):
                    P[k][:, comp - 1] = pdefl_current[k]

            if comp == 0:
                for k in range(J):
                    loadings_star[k][:, comp] = result.loadings_A[k]
            else:
                for k in range(J):
                    current_loading = result.loadings_A[k]
                    loadings_star[k][:, comp] = current_loading - (
                        loadings_star[k][:, :comp]
                        @ (current_loading @ P[k][:, :comp])
                    )

    # every block is trimmed to its own number of components
    for k in range(J):
        variates_A[k] = variates_A[k][:, :ncomp[k]]
        loadings_A[k] = loadings_A[k][:, :ncomp[k]]
        if tau is None:
            for lvl in levels:
                loadings_partial_A[k][lvl] = loadings_partial_A[k][lvl][:, :ncomp[k]]
                variates_partial_A[k][lvl] = variates_partial_A[k][lvl][:, :ncomp[k]]
        if loadings_star is not None:
            loadings_star[k] = loadings_star[k][:, :ncomp[k]]

    AVE = None
    prop_expl_var = None
    if all_outputs:
        ave_x = []
        for k in range(J):
            corr = _column_correlations(A[k], variates_A[k])
            ave_x.append(np.mean(corr ** 2, axis=0))

        outer = np.full((N, J), np.nan)
        for k in range(J):
            outer[: len(ave_x[k]), k] = ave_x[k]
        AVE_outer = np.sum(pjs * outer, axis=1) / np.sum(pjs)
        AVE = {
            "AVE_X": ave_x,
            "AVE_outer": AVE_outer,
            "AVE_inner": np.asarray(ave_inner_values, dtype=float),
        }

        prop_expl_var = []
        for k in range(J):
            if len(levels) == 1:
                values = explained_variance(A[k], variates_A[k], ncomp[k])
                prop_expl_var.append(np.asarray(values, dtype=float))
            else:
                A_split = study_split(A[k], study, levels=levels)
                values = {
                    lvl: np.asarray(
                        explained_variance(
                            A_split[lvl],
                            variates_partial_A[k][lvl],
                            ncomp[k],
                        ),
                        dtype=float,
                    )
                    for lvl in levels
                }
                values["all data"] = np.asarray(
                    explained_variance(A[k], variates_A[k], ncomp[k]),
                    dtype=float,
                )
                prop_expl_var.append(values)

    return InternalMintBlockResult(
        A=A,
        indY=indY,
        ncomp=ncomp,
        mode=mode,
        variates=variates_A,
        loadings=loadings_A,
        variates_partial=variates_partial_A,
        loadings_partial=loadings_partial_A,
        study=study,
        crit=crit_all,
        iter=iter_all,
        tau=tau_all if tau is not None else None,
        design=design,
        scheme=scheme,
        tol=tol,
        max_iter=max_iter,
        scale=scale,
        loadings_star=loadings_star,
        AVE=AVE,
        mat_c=mat_c,
        prop_expl_var=prop_expl_var,
    )



# ----------------------------------------
# sparse.mint.block_iteration en R
# ----------------------------------------


@dataclass
class MintIterationResult:
    variates_A: np.ndarray # shape (n, J)
    loadings_A: list  # one vector of numpy arrays per block
    crit: np.ndarray  # the convergence criterion of every iteration
    AVE_inner: float  # None when all_outputs is false
    loadings_partial_A_comp: list  # one dictionary of vectors per block and study
    variates_partial_A_comp: list  # one dictionary of vectors per block and study
    iter: int


def sparse_mint_block_iteration(A, design, study, loadings_A, keepA=None, penalty=None, scheme="horst", max_iter=100, 
                                tol=1e-6, all_outputs=False, misdata=None,
                                is_na_A=None, ind_NA=None):
    """
    NIPALS/SGCCA style iterative algorithm, adapted to several studies:
    in every iteration the loading of a block is the sum of the
    contributions of every study, computed separately
    (A_split[q][study].T @ Z_split[study]),
    instead of a single pass over all the data; MINT avoids that the
    effect of the study or the batch contaminates the direction that is
    found.

    Param:
    A: list of np.ndarray, length J; the blocks of data (the current
        residuals, already centred per study)
    design: np.ndarray, shape (J, J); the design matrix (which blocks
        are connected); the diagonal must be zero
    study: array-like, shape (n,); the study of every sample
    loadings_A: list of np.ndarray, length J; the initial loadings (of
        mint_helpers.py/initialisation_by_svd())
    keepA: list of (int or None), length J, optional; the number of
        variables that are kept in every block (the sparsity by count)
    penalty: list of (float or None), length J, optional; the continuous
        L1 penalty of every block (an alternative to keepA)
    scheme: {"horst", "factorial", "centroid"}
    max_iter: int
    tol: float
    all_outputs: bool; when it is true, AVE_inner is computed

    Return: MintIterationResult
    """
    J = len(A)
    n = A[0].shape[0]
    pjs = [a.shape[1] for a in A]
    if misdata is None:
        misdata = [False] * J
    if is_na_A is None:
        is_na_A = [None] * J
    if ind_NA is None:
        ind_NA = [None] * J

    if penalty is not None:
        penalty = [pen * np.sqrt(p) if pen is not None else None
                   for pen, p in zip(penalty, pjs)]

    levels = list(np.unique(np.asarray(study)))
    nlevels_study = len(levels)

    A_split = [study_split(a, study, levels=levels) for a in A]

    loadings_A = [np.asarray(l, dtype=float).ravel().copy() for l in loadings_A]
    variates_A = np.zeros((n, J))

    loadings_partial_A_comp = [dict() for _ in range(J)]

    # the variates are initialised with the initial loadings, and then
    # the loadings are normalised (in that order, as R does)
    for q in range(J):
        if misdata[q]:
            variates_A[:, q] = _missing_aware_projection(
                A[q], loadings_A[q], is_na_A[q], ind_NA[q]
            )
        else:
            variates_A[:, q] = A[q] @ loadings_A[q]
        loadings_A[q] = l2_norm(loadings_A[q])

    loadings_A_old = [l.copy() for l in loadings_A]

    crit_list = []
    iter_ = 1

    while True:
        for q in range(J):
            if scheme == "horst":
                cbycovq = design[q, :].copy()
            elif scheme == "factorial":
                cbycovq = design[q, :] * cov2(variates_A, variates_A[:, [q]]).ravel()
            elif scheme == "centroid":
                cbycovq = design[q, :] * np.sign(cov2(variates_A, variates_A[:, [q]]).ravel())
            else:
                raise ValueError(f"scheme desconocido: {scheme!r}")

            # --- inner component ---
            z_q = variates_A @ cbycovq
            z_split = study_split(z_q.reshape(-1, 1), study, levels=levels)

            # --- outer weight (loading), with the contribution of every
            # study added separately ---
            temp = np.zeros(pjs[q])
            for m in levels:
                partial = A_split[q][m].T @ z_split[m].ravel()
                loadings_partial_A_comp[q][m] = partial
                temp = temp + partial
            loadings_A[q] = temp

            if penalty is not None:
                loadings_A[q] = sparsity(loadings_A[q], keep_a=None, penalty=penalty[q])
            else:
                loadings_A[q] = sparsity(loadings_A[q], keep_a=keepA[q] if keepA is not None else None, penalty=None)

            loadings_A[q] = l2_norm(loadings_A[q])

            if misdata[q]:
                variates_A[:, q] = _missing_aware_projection(
                    A[q], loadings_A[q], is_na_A[q], ind_NA[q]
                )
            else:
                variates_A[:, q] = A[q] @ loadings_A[q]

        crit_list.append(np.sum(design * _g(cov2(variates_A), scheme)))

        diff_value = max(float((loadings_A[x] - loadings_A_old[x]) @ (loadings_A[x] - loadings_A_old[x]))
            for x in range(J)
        )

        if diff_value < tol or iter_ > max_iter:
            if iter_ > max_iter:
                import warnings
                warnings.warn(
                    "sparse_mint_block_iteration: the algorithm did not converge "
                    f"in {max_iter} iterations."
                )
            break

        loadings_A_old = [l.copy() for l in loadings_A]
        iter_ += 1

    variates_partial_A_comp = []
    for q in range(J):
        vpq = study_split(variates_A[:, [q]], study, levels=levels)
        variates_partial_A_comp.append({m: vpq[m].ravel() for m in levels})

    if all_outputs:
        corr = np.corrcoef(variates_A, rowvar=False)
        AVE_inner = np.sum(design * corr ** 2 / 2) / (np.sum(design) / 2)
    else:
        AVE_inner = None

    crit = np.array(crit_list)
    crit = crit[crit != 0]  # R: crit[which(crit != 0)]

    return MintIterationResult(
        variates_A=variates_A,
        loadings_A=loadings_A,
        crit=crit,
        AVE_inner=AVE_inner,
        loadings_partial_A_comp=loadings_partial_A_comp,
        variates_partial_A_comp=variates_partial_A_comp,
        iter=iter_,
    )


# ----------------------------------------
# sparse.rgcca_iteration() en R
# ----------------------------------------


@dataclass
class RgccaIterationResult:
    variates_A: np.ndarray # shape (n, J)
    loadings_A: list  # one vector of numpy arrays per block
    crit: np.ndarray
    AVE_inner: float  # None when all_outputs is false
    tau: np.ndarray  # the tau that was used, or estimated, per block
    scheme: str
    iter: int
    keepA: list


def sparse_rgcca_iteration(A, design, tau="optimal", scheme="horst", init="svd.single", max_iter=100, 
                           tol=np.finfo(float).eps, keepA=None, penalty=None, all_outputs=False):
    """

    Variant of the engine with the tau regularisation.
    **Unlike sparse_mint_block_iteration(), this function does not take
    the study or the batch into account during the iteration.**

    - the blocks with n >= p use the primal formulation (the space of
      the variables, of size p x p)
    - the blocks with n < p use the dual formulation (the space of
      the samples, of size n x n)

    **it also assumes that there are no missing values**
    A: list of np.ndarray, length J; the blocks of data (the current
        residuals, already centred per study)
    design: np.ndarray, shape (J, J);
    tau: "optimal" or a list or array of floats, length J; the intensity
        of the ridge regularisation of every block (0 means no
        regularisation and 1 the strongest regularisation towards the
        identity).  "optimal" estimates every tau[j] with
        tau_estimate(A[j]).
    scheme: {"horst", "factorial", "centroid"}
    init: only "svd.single" is supported (as in R)
    max_iter, tol: the convergence criteria
    keepA: list of (int or None), length J, optional
    penalty: list of (float or None), length J, optional; the precedence
        of keepA and penalty is the opposite of the one of
        sparse_mint_block_iteration(); here, when keepA was given (and
        it is not None), it has priority over penalty (as in R)
    all_outputs: bool

    Return: RgccaIterationResult
    """
    if init != "svd.single":
        raise ValueError('init must be "svd.single".')

    A = [np.asarray(a, dtype=float) for a in A]
    J = len(A)
    n = A[0].shape[0]
    pjs = [a.shape[1] for a in A]

    if penalty is not None:
        penalty = [pen * np.sqrt(p) if pen is not None else None
                   for pen, p in zip(penalty, pjs)]

    if isinstance(tau, str):
        if tau != "optimal":
            raise ValueError(
                "tau must be 'optimal' or a numeric vector of length J."
            )
        tau = [tau_estimate(a) for a in A]
    tau = np.asarray(tau, dtype=float)

    which_primal = [j for j in range(J) if n >= pjs[j]]
    which_dual = [j for j in range(J) if n < pjs[j]]

    loadings_A = [None] * J
    alpha = [None] * J
    M = [None] * J
    Minv = [None] * J
    K = [None] * J

    # R replaces the missing values with zero before initsvd(), to
    # tolerate the missing values of the initialisation (x only does that)
    for j in which_primal:
        loadings_A[j] = initsvd(A[j])
    for j in which_dual:
        alpha[j] = initsvd(A[j])
        K[j] = A[j] @ A[j].T

    variates_A = np.zeros((n, J))
    N_ = n  # the sample size, used to scale K[j] in the dual formulation

    for j in range(J):
        if j in which_primal:
            M[j] = np.linalg.pinv(tau[j] * np.eye(pjs[j]) + (1 - tau[j]) * cov2(A[j]))
            raw = M[j] @ loadings_A[j]
            norm_factor = 1.0 / np.sqrt(loadings_A[j] @ M[j] @ loadings_A[j])
            loadings_A[j] = norm_factor * raw
        else:  # j en which_dual
            M[j] = tau[j] * np.eye(n) + (1 - tau[j]) / N_ * K[j]
            Minv[j] = np.linalg.pinv(M[j])
            norm_factor = 1.0 / np.sqrt(alpha[j] @ M[j] @ K[j] @ alpha[j])
            alpha[j] = norm_factor * alpha[j]
            loadings_A[j] = A[j].T @ alpha[j]
        variates_A[:, j] = A[j] @ loadings_A[j]

    loadings_A_old = [l.copy() for l in loadings_A]
    crit_list = []
    iter_ = 1
    order = which_primal + which_dual

    while True:
        for j in order:
            if scheme == "horst":
                cbycovq = design[j, :].copy()
            elif scheme == "factorial":
                cbycovq = design[j, :] * cov2(variates_A, variates_A[:, [j]]).ravel()
            elif scheme == "centroid":
                cbycovq = design[j, :] * np.sign(cov2(variates_A, variates_A[:, [j]]).ravel())
            else:
                raise ValueError(f"scheme desconocido: {scheme!r}")

            z_j = variates_A @ cbycovq

            if j in which_primal:
                raw = M[j] @ (A[j].T @ z_j)
                norm_factor = 1.0 / np.sqrt(z_j @ A[j] @ M[j] @ A[j].T @ z_j)
                loadings_A[j] = norm_factor * raw
            else:  # dual
                raw_alpha = Minv[j] @ z_j
                norm_factor = 1.0 / np.sqrt(z_j @ K[j] @ Minv[j] @ z_j)
                alpha[j] = norm_factor * raw_alpha
                loadings_A[j] = A[j].T @ alpha[j]

            # the sparsity with keepA or penalty; as described above,
            # keepA has priority over penalty (the opposite of
            # sparse_mint_block_iteration()), and the norm before the
            # sparsity is kept (it is not renormalised to one, unlike
            # sparse_mint_block_iteration())
            if keepA is not None or penalty is not None:
                temp_norm = norm2(loadings_A[j])
                if keepA is not None:
                    loadings_A[j] = sparsity(loadings_A[j], keep_a=keepA[j], penalty=None)
                else:
                    loadings_A[j] = sparsity(loadings_A[j], keep_a=None, penalty=penalty[j])
                loadings_A[j] = (loadings_A[j] / norm2(loadings_A[j])) * temp_norm

            variates_A[:, j] = A[j] @ loadings_A[j]

        crit_list.append(np.sum(design * _g(cov2(variates_A), scheme)))

        diff_value = max(
            float((loadings_A[x] - loadings_A_old[x]) @ (loadings_A[x] - loadings_A_old[x]))
            for x in range(J)
        )

        if diff_value < tol or iter_ > max_iter:
            if iter_ > max_iter:
                import warnings
                warnings.warn(
                    "sparse_rgcca_iteration: the algorithm did not converge "
                    f"in {max_iter} iterations."
                )
            break

        loadings_A_old = [l.copy() for l in loadings_A]
        iter_ += 1

    if all_outputs:
        corr = np.corrcoef(variates_A, rowvar=False)
        AVE_inner = np.sum(design * corr ** 2 / 2) / (np.sum(design) / 2)
    else:
        AVE_inner = None

    crit = np.array(crit_list)
    crit = crit[crit != 0]  # R: crit[which(crit != 0)]

    return RgccaIterationResult(
        variates_A=variates_A,
        loadings_A=loadings_A,
        crit=crit,
        AVE_inner=AVE_inner,
        tau=tau,
        scheme=scheme,
        iter=iter_,
        keepA=keepA,
    )
