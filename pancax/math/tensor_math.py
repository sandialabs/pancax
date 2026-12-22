from functools import partial
from jax import custom_derivatives
from jax import custom_jvp
from jax import jacfwd
from jax import jvp
from jax import lax
from jax import vmap
from jax.lax import while_loop
from jax.scipy import linalg
from pancax.fem.quadrature_rules import create_padded_quadrature_rule_1D
from pancax.math import math, small_matrix
import jax.numpy as np


def if_then_else(cond, val1, val2):
    return lax.cond(cond, lambda x: val1, lambda x: val2, None)


def compute_deviatoric_tensor(strain):
    dil = np.trace(strain)
    return strain - (dil / 3.0) * np.identity(3)


def dev(strain):
    return compute_deviatoric_tensor(strain)


def tensor_norm(tensor):
    return np.linalg.norm(tensor, ord="fro")


def norm_of_deviator_squared(tensor):
    dev = compute_deviatoric_tensor(tensor)
    return np.tensordot(dev, dev)


def norm_of_deviator(tensor):
    return tensor_norm(compute_deviatoric_tensor(tensor))


def mises_equivalent_stress(stress):
    return np.sqrt(1.5) * norm_of_deviator(stress)


def triaxiality(A):
    mean_normal = np.trace(A) / 3.0
    mises_norm = mises_equivalent_stress(A)
    # avoid division by zero in case of spherical tensor
    mises_norm += np.finfo(np.dtype("float64")).eps
    return mean_normal / mises_norm


def sym(A):
    return 0.5 * (A + A.T)


def logh(A):
    d, V = linalg.eigh(A)
    return logh_from_eigen(d, V)


def logh_from_eigen(eVals, eVecs):
    return eVecs @ np.diag(np.log(eVals)) @ eVecs.T


def tensor_2D_to_3D(H):
    return np.zeros((3, 3)).at[0:H.shape[0], 0:H.shape[1]].set(H)


#  Compute eigen values and vectors of a symmetric 3x3 tensor
#  Note, returned eigen vectors may not be unit length
#
#  Note, this routine involves high powers of the input tensor (~M^8).
#  Thus results can start to denormalize when the infinity norm of the input
#  tensor falls outside the range 1.0e-40 to 1.0e+40.
#
#  Outside this range use  eigen_sym33_unit
def eigen_sym33_non_unit(tensor):
    evals, evecs = _eigen_sym33_non_unit_unsorted(tensor)
    idx = np.argsort(evals)
    return evals[idx], evecs[:, idx]


def _eigen_sym33_non_unit_unsorted(tensor):
    cxx = tensor[0, 0]
    cyy = tensor[1, 1]
    czz = tensor[2, 2]
    cxy = 0.5 * (tensor[0, 1] + tensor[1, 0])
    cyz = 0.5 * (tensor[1, 2] + tensor[2, 1])
    czx = 0.5 * (tensor[2, 0] + tensor[0, 2])

    c1 = (cxx + cyy + czz) / (3.0)
    cxx -= c1
    cyy -= c1
    czz -= c1

    cxy_cxy = cxy * cxy
    cyz_cyz = cyz * cyz
    czx_czx = czx * czx
    cxx_cyy = cxx * cyy

    c2 = cxx_cyy + cyy * czz + czz * cxx - cxy_cxy - cyz_cyz - czx_czx

    c2Negative = c2 < 0
    denom = np.where(c2Negative, c2, 1.0)
    ThreeOverA = np.where(c2Negative, -3.0 / denom, 1.0)
    sqrtThreeOverA = np.where(c2Negative, np.sqrt(ThreeOverA), 1.0)

    c3 = (
        cxx * cyz_cyz
        + cyy * czx_czx
        - 2.0 * cxy * cyz * czx
        + czz * (cxy_cxy - cxx_cyy)
    )

    rr = -0.5 * c3 * ThreeOverA * sqrtThreeOverA

    arg = np.minimum(abs(rr), 1.0)  # Check in the case rr = -1-eps

    cos_thd3 = cos_of_acos_divided_by_3(arg)

    two_cos_thd3 = 2.0 * cos_thd3 * np.sign(rr)

    eval2 = np.where(c2Negative, two_cos_thd3 / sqrtThreeOverA, 1.0)

    crow0 = np.array([cxx - eval2, cxy, czx])
    crow1 = np.array([cxy, cyy - eval2, cyz])
    crow2 = np.array([czx, cyz, czz - eval2])

    #
    # do QR decomposition with column pivoting
    #
    k0 = crow0[0] * crow0[0] + cxy_cxy + czx_czx
    k1 = cxy_cxy + crow1[1] * crow1[1] + cyz_cyz
    k2 = czx_czx + cyz_cyz + crow2[2] * crow2[2]

    # returns zero or nan
    k0gk1 = k1 <= k0
    k0gk2 = k2 <= k0
    k1gk2 = k2 <= k1

    k0_largest = k0gk1 & k0gk2
    k1_largest = k1gk2 & (~k0gk1)
    k2_largest = ~(k0_largest | k1_largest)
    # k_largest = np.array([k0_largest, k1_largest, k2_largest])

    k_row1_0 = (
        if_then_else(k0_largest, crow0[0], 0.0)
        + if_then_else(k1_largest, crow1[0], 0.0)
        + if_then_else(k2_largest, crow2[0], 0.0)
    )

    k_row1_1 = (
        if_then_else(k0_largest, crow0[1], 0.0)
        + if_then_else(k1_largest, crow1[1], 0.0)
        + if_then_else(k2_largest, crow2[1], 0.0)
    )

    k_row1_2 = (
        if_then_else(k0_largest, crow0[2], 0.0)
        + if_then_else(k1_largest, crow1[2], 0.0)
        + if_then_else(k2_largest, crow2[2], 0.0)
    )

    k_row1 = np.array([k_row1_0, k_row1_1, k_row1_2])

    row2_0 = if_then_else(k0_largest, crow1[0], crow0[0])
    row2_1 = if_then_else(k0_largest, crow1[1], crow0[1])
    row2_2 = if_then_else(k0_largest, crow1[2], crow0[2])
    row2 = np.array([row2_0, row2_1, row2_2])

    row3_0 = if_then_else(k2_largest, crow1[0], crow2[0])
    row3_1 = if_then_else(k2_largest, crow1[1], crow2[1])
    row3_2 = if_then_else(k2_largest, crow1[2], crow2[2])
    row3 = np.array([row3_0, row3_1, row3_2])

    ki_ki = 1.0 / (
        if_then_else(k0_largest, k0, 0.0)
        + if_then_else(k1_largest, k1, 0.0)
        + if_then_else(k2_largest, k2, 0.0)
    )

    ki_dpr1 = ki_ki * (
        k_row1[0] * row2[0] + k_row1[1] * row2[1] + k_row1[2] * row2[2]
    )
    ki_dpr2 = ki_ki * (
        k_row1[0] * row3[0] + k_row1[1] * row3[1] + k_row1[2] * row3[2]
    )

    row2 = row2 - ki_dpr1 * k_row1
    row3 = row3 - ki_dpr2 * k_row1

    a0 = row2[0] * row2[0] + row2[1] * row2[1] + row2[2] * row2[2]
    a1 = row3[0] * row3[0] + row3[1] * row3[1] + row3[2] * row3[2]

    a0lea1 = a0 <= a1

    a_row2 = if_then_else(a0lea1, row3, row2)
    ai_ai = 1.0 / if_then_else(a0lea1, a1, a0)

    evec2 = np.array(
        [
            k_row1[1] * a_row2[2] - k_row1[2] * a_row2[1],
            k_row1[2] * a_row2[0] - k_row1[0] * a_row2[2],
            k_row1[0] * a_row2[1] - k_row1[1] * a_row2[0],
        ]
    )

    k_atr11 = cxx * k_row1[0] + cxy * k_row1[1] + czx * k_row1[2]
    k_atr21 = cxy * k_row1[0] + cyy * k_row1[1] + cyz * k_row1[2]
    k_atr31 = czx * k_row1[0] + cyz * k_row1[1] + czz * k_row1[2]

    a_atr12 = cxx * a_row2[0] + cxy * a_row2[1] + czx * a_row2[2]
    a_atr22 = cxy * a_row2[0] + cyy * a_row2[1] + cyz * a_row2[2]
    a_atr32 = czx * a_row2[0] + cyz * a_row2[1] + czz * a_row2[2]

    rm2xx = (
        k_row1[0] * k_atr11 + k_row1[1] * k_atr21 + k_row1[2] * k_atr31
    ) * ki_ki
    k_a_rm2xy = k_row1[0] * a_atr12 + k_row1[1] * a_atr22 + k_row1[2] * a_atr32
    rm2yy = (
        a_row2[0] * a_atr12 + a_row2[1] * a_atr22 + a_row2[2] * a_atr32
    ) * ai_ai
    rm2xy_rm2xy = k_a_rm2xy * k_a_rm2xy * ai_ai * ki_ki

    #
    # Wilkinson shift
    #
    b = 0.5 * (rm2xx - rm2yy)

    sqrtTerm = math.safe_sqrt(b * b + rm2xy_rm2xy) * np.sign(b)
    # sqrtTerm = np.sqrt(b*b+rm2xy_rm2xy)*np.sign(b)

    eval0 = rm2yy + b - sqrtTerm
    eval1 = rm2xx + rm2yy - eval0

    rm2xx -= eval0
    rm2yy -= eval0

    rm2xx2 = rm2xx * rm2xx
    rm2yy2 = rm2yy * rm2yy

    fac1 = if_then_else(rm2xx2 < rm2yy2, k_a_rm2xy * ai_ai, rm2xx)
    fac2 = if_then_else(rm2xx2 < rm2yy2, rm2yy, ki_ki * k_a_rm2xy)

    evec0 = fac1 * a_row2 - fac2 * k_row1

    rm2xx2iszero = rm2xx2 == (0.0)
    rm2xy_rm2xyiszero = rm2xy_rm2xy == (0.0)
    both_zero = rm2xx2iszero & rm2xy_rm2xyiszero

    # check degeneracy

    evec0 = if_then_else(both_zero, a_row2, evec0)

    evec1 = np.array(
        [
            evec2[1] * evec0[2] - evec2[2] * evec0[1],
            evec2[2] * evec0[0] - evec2[0] * evec0[2],
            evec2[0] * evec0[1] - evec2[1] * evec0[0],
        ]
    )

    eval0 = eval0 + c1
    eval1 = eval1 + c1
    eval2 = eval2 + c1

    c2tol = (c1 * c1) * (-1.0e-30)

    c2lsmall_neg = c2 < c2tol

    eval0 = if_then_else(c2lsmall_neg, eval0, c1)
    eval1 = if_then_else(c2lsmall_neg, eval1, c1)
    eval2 = if_then_else(c2lsmall_neg, eval2, c1)

    evec0 = if_then_else(c2lsmall_neg, evec0, np.array([1.0, 0.0, 0.0]))
    evec1 = if_then_else(c2lsmall_neg, evec1, np.array([0.0, 1.0, 0.0]))
    evec2 = if_then_else(c2lsmall_neg, evec2, np.array([0.0, 0.0, 1.0]))

    evals = np.array([eval0, eval1, eval2])
    evecs = np.column_stack((evec0, evec1, evec2))
    return evals, evecs


def eigen_sym33_unit(tensor):
    evals, evecs = _eigen_sym33_unit_unsorted(tensor)
    idx = np.argsort(evals)
    return evals[idx], evecs[:, idx]


# Isotropic tensor functions do not depend on the order of the eigenvalues, so
# they can skip the sort, which can't be fused with the operations around it.
def _eigen_sym33_unit_unsorted(tensor):
    cmax = np.linalg.norm(tensor, ord=np.inf)
    cmaxInv = if_then_else(cmax > 0.0, 1.0 / cmax, 1.0)
    scaledTensor = cmaxInv * tensor

    evals, evecs = _eigen_sym33_non_unit_unsorted(scaledTensor)

    evec0 = evecs[:, 0] / np.linalg.norm(evecs[:, 0])
    evec1 = evecs[:, 1] / np.linalg.norm(evecs[:, 1])
    evec2 = evecs[:, 2] / np.linalg.norm(evecs[:, 2])

    evecs = np.column_stack((evec0, evec1, evec2))
    evals = cmax * evals

    return (evals, evecs)


# Helper function for 3x3 spectral decompositions
# Pade approximation to cos( acos(x)/3 )
# was obtained from Mathematica with the following commands:
#
# Needs["FunctionApproximations`"]
# r1 = MiniMaxApproximation[Cos[ArcCos[x]/3],
# {x, {0, 1}, 6, 5}, WorkingPrecision -> 18, MaxIterations -> 500]
#
# 6 and 5 indicate the polynomial order in the numerator and denominator.
def cos_of_acos_divided_by_3(x):

    x2 = x * x
    x4 = x2 * x2

    numer = (
        0.866025403784438713
        + 2.12714890259493060 * x
        + (
            (1.89202064815951569 + 0.739603278343401613 * x) * x2
            + (
                0.121973926953064794
                + x * (0.00655637626263929360 + 0.0000390884982780803443 * x)
            )
            * x4
        )
    )

    denom = (
        1.0
        + 2.26376989330935617 * x
        + (
            (1.80461009751278976 + 0.603976798217196003 * x) * x2
            + (0.0783255761115461708 + 0.00268525944538021629 * x) * x4
        )
    )

    return numer / denom


# Helpers for isotropic functions of a symmetric 3x3 tensor, i.e.
# f(A) = V diag(f(lam)) V^T. The derivative in the direction H is
# V (D * V^T H V) V^T, where D holds the divided differences
# D_ij = (f(lam_i) - f(lam_j)) / (lam_i - lam_j) and D_ii = f'(lam_i)
def _from_eigen_basis(V, A):
    return small_matrix.matmul(small_matrix.matmul(V, A), V.T)


def _to_eigen_basis(V, A):
    return small_matrix.matmul(small_matrix.matmul(V.T, sym(A)), V)


def _symmetric_from_pairs(diag, d01, d12, d20):
    return np.array([
        [diag[0], d01, d20],
        [d01, diag[1], d12],
        [d20, d12, diag[2]]
    ])


def _log_divided_differences(lam, x):
    """
    :param lam: eigenvalues
    :param x: log(lam)
    """
    def pair(i, j):
        close = np.abs(lam[i] - lam[j]) <= 0.05 * np.minimum(lam[i], lam[j])
        dlam = np.where(close, 1.0, lam[i] - lam[j])
        return np.where(
            close,
            relative_log_difference_taylor(lam[i], lam[j]),
            (x[i] - x[j]) / dlam
        )

    return _symmetric_from_pairs(1.0 / lam, pair(0, 1), pair(1, 2), pair(2, 0))


def _pow_divided_differences(lam, x, m):
    """
    Written as the divided differences of exp(m x), with x = log(lam), times
    those of the logarithm so that repeated eigenvalues are well behaved
    """
    q = np.exp(0.5 * m * x)
    p = q * q

    def pair(i, j):
        dx = x[i] - x[j]
        z = 0.5 * m * dx
        z2 = z * z
        close = np.abs(z) < 0.05
        # m * sinh(z) / z, scaled by exp(m * (x_i + x_j) / 2)
        series = 1.0 + z2 / 6.0 * (1.0 + z2 / 20.0 * (1.0 + z2 / 42.0))
        return np.where(
            close,
            m * q[i] * q[j] * series,
            (p[i] - p[j]) / np.where(close, 1.0, dx)
        )

    D = _symmetric_from_pairs(m * p, pair(0, 1), pair(1, 2), pair(2, 0))
    return D * _log_divided_differences(lam, x)


def _second_divided_differences(lam, D, coefficients, scale):
    """
    Second divided differences f[lam_i, lam_k, lam_j], indexed by [i][k][j].
    Entries with i = k aren't needed and are zero.

    These follow from the first ones, D, unless the eigenvalues are close. Then
    they come from the Taylor series of f around the mean of the eigenvalues.

    :param coefficients: c_2, c_3, ... in
        f(M (1 + y)) = scale(M) (c_0 + c_1 y + c_2 y^2 + ...)
    """
    def evaluate(i, k, j):
        a, b, c = lam[i], lam[k], lam[j]
        # put the pair that is furthest apart in the denominator
        dab, dbc, dac = np.abs(a - b), np.abs(b - c), np.abs(a - c)
        use_ac = (dac >= dab) & (dac >= dbc)
        use_ab = ~use_ac & (dab >= dbc)
        num = np.where(
            use_ac, D[i, k] - D[k, j],
            np.where(use_ab, D[i, j] - D[k, j], D[i, k] - D[i, j])
        )
        den = np.where(use_ac, a - c, np.where(use_ab, a - b, b - c))

        M = (a + b + c) / 3.0
        close = np.abs(den) <= 0.05 * M
        x, y, z = a / M - 1.0, b / M - 1.0, c / M - 1.0
        # Complete homogeneous symmetric polynomials h_n of x, y and z, which
        # are the divided differences of y^(n + 2). Note x + y + z = 0.
        e2, e3 = x * y + y * z + z * x, x * y * z
        h = [1.0, 0.0, -e2]
        for n in range(3, len(coefficients)):
            h.append(-e2 * h[n - 2] + e3 * h[n - 3])
        series = sum(c_n * h_n for c_n, h_n in zip(coefficients, h))
        return np.where(
            close,
            scale(M) * series / (M * M),
            num / np.where(close, 1.0, den)
        )

    # symmetric in all of its arguments
    vals = {
        (i, k, j): evaluate(i, k, j)
        for i in range(3) for k in range(i, 3) for j in range(k, 3)
        if not i == k == j
    }
    zero = np.zeros_like(lam[0])
    return np.array([[[
        zero if i == k else vals[tuple(sorted((i, k, j)))]
        for j in range(3)] for k in range(3)] for i in range(3)
    ])


_N_TAYLOR = 10
_LOG_COEFFICIENTS = [(-1.0)**(n + 1) / n for n in range(2, 2 + _N_TAYLOR)]


def _pow_coefficients(m):
    c = [m]
    for n in range(2, 2 + _N_TAYLOR):
        c.append(c[-1] * (m - n + 1.0) / n)
    return c[1:]


@custom_jvp
def mtk_log_sqrt_and_pow(A, m):
    """
    ``mtk_log_sqrt(A)`` and ``mtk_pow(A, m)`` from one eigen decomposition.

    Also differentiable with respect to ``m``. First and second derivatives
    are correct for repeated eigenvalues, higher ones only for distinct ones.
    As ``expm(c * mtk_log_sqrt(A)) = mtk_pow(A, c / 2)``, this replaces matrix
    exponentials of tensors that are coaxial with a logarithmic strain.
    """
    lam, V = _eigen_sym33_unit_unsorted(A)
    x = np.log(lam)
    return (
        _from_eigen_basis(V, np.diag(0.5 * x)),
        _from_eigen_basis(V, np.diag(np.exp(m * x)))
    )


# NOTE: this gets its primals by calling the function itself, so that higher
# derivatives also go through this rule. The compiler removes repeated work.
@partial(mtk_log_sqrt_and_pow.defjvp, symbolic_zeros=True)
def _mtk_log_sqrt_and_pow_jvp(primals, tangents):
    A, m = primals
    H, dm = tangents
    log_sqrtA, powA = mtk_log_sqrt_and_pow(A, m)
    dlog, dpow = np.zeros_like(A), np.zeros_like(A)

    if not _is_zero(H):
        lam, V = _safe_eigen_sym33(A)
        x = np.log(lam)
        h = _to_eigen_basis(V, H)
        log_correction, pow_correction = _close_pair_correction(A, m)

        def derivative(D, correction):
            c = sum(correction[:, n, :] * h[None, n, :] for n in range(3))
            return _from_eigen_basis(V, D * h + c + c.T)

        dlog = derivative(
            0.5 * _log_divided_differences(lam, x), log_correction
        )
        dpow = derivative(_pow_divided_differences(lam, x, m), pow_correction)

    if not _is_zero(dm):
        # A^m log(A)
        dpow = dpow + 2.0 * dm * small_matrix.matmul(log_sqrtA, powA)
    return (log_sqrtA, powA), (dlog, dpow)


# Second derivatives of isotropic functions need the derivatives of the
# eigenvectors, dV = V W with W_ik = K_ik / (lam_k - lam_i). This is singular
# for repeated eigenvalues, although its product with the differences of
# divided differences that it appears with is not:
#     W_ik (D_kj - D_ij) = K_ik f[lam_i, lam_k, lam_j]
# So for close pairs, W_ik is set to zero and the right hand side is added.
def _close_pairs(lam):
    # balances round off, eps / tol, with the range where this is used
    tol = np.finfo(lam.dtype).eps ** (1.0 / 3.0)
    dlam = lam[None, :] - lam[:, None]
    return np.abs(dlam) <= tol * np.max(np.abs(lam)), dlam


@custom_jvp
def _safe_eigen_sym33(A):
    return _eigen_sym33_unit_unsorted(A)


@_safe_eigen_sym33.defjvp
def _safe_eigen_sym33_jvp(primals, tangents):
    lam, V = _safe_eigen_sym33(*primals)
    k = _to_eigen_basis(V, *tangents)
    close, dlam = _close_pairs(lam)
    W = np.where(close, 0.0, k / np.where(close, 1.0, dlam))
    return (lam, V), (np.diag(k), small_matrix.matmul(V, W))


@custom_jvp
def _close_pair_correction(A, m):
    """
    Zero, but its derivative is ``K_ik f[lam_i, lam_k, lam_j]`` for the close
    pairs i, k of the logarithm and the power.

    A custom rule on the derivative that uses this would be simpler, but Jax
    drops rules on functions of tangents when it builds a reverse pass.
    """
    # Has to depend on A for vmap to work in all cases. The compiler sees that
    # it is a constant.
    zero = np.where(False, A[0, 0], np.zeros_like(A[0, 0]))
    zeros = np.broadcast_to(zero, (3, 3, 3))
    return zeros, zeros


@partial(_close_pair_correction.defjvp, symbolic_zeros=True)
def _close_pair_correction_jvp(primals, tangents):
    A, m = primals
    K, _ = tangents
    zeros = _close_pair_correction(A, m)
    if _is_zero(K):
        return zeros, zeros

    lam, V = _safe_eigen_sym33(A)
    x = np.log(lam)
    close, _ = _close_pairs(lam)
    k = np.where(close, _to_eigen_basis(V, K), 0.0)[:, :, None]
    return zeros, (
        0.5 * k * _second_divided_differences(
            lam, _log_divided_differences(lam, x),
            _LOG_COEFFICIENTS, lambda M: 1.0
        ),
        k * _second_divided_differences(
            lam, _pow_divided_differences(lam, x, m),
            _pow_coefficients(m), lambda M: np.exp(m * np.log(M))
        )
    )


def _is_zero(tangent):
    return isinstance(tangent, custom_derivatives.SymbolicZero)


def mtk_log_sqrt(A):
    # the power isn't computed when it isn't used
    return mtk_log_sqrt_and_pow(A, 1.0)[0]


def mtk_pow(A, m):
    return mtk_log_sqrt_and_pow(A, m)[1]


def relative_log_difference_taylor(lam1, lam2):
    # Compute a more accurate (mtk::log(lam1) - log(lam2)) /
    # (lam1-lam2) as lam1 -> lam2
    third2 = 2.0 / 3.0
    fifth2 = 2.0 / 5.0
    seventh2 = 2.0 / 7.0
    ninth2 = 2.0 / 9.0

    frac = (lam1 - lam2) / (lam1 + lam2)
    frac2 = frac * frac
    frac4 = frac2 * frac2

    # relative tolerance of 0.05 for this approx (with more terms
    # its valid over larger range)
    return (
        2.0
        + third2 * frac2
        + fifth2 * frac4
        + seventh2 * frac4 * frac2
        + ninth2 * frac4 * frac4
    ) / (lam1 + lam2)


def relative_log_difference_no_tolerance_check(lam1, lam2):
    return np.log(lam1 / lam2) / (lam1 - lam2)


def relative_log_difference(lam1, lam2):
    haveLargeDiff = np.abs(lam1 - lam2) > 0.05 * np.minimum(lam1, lam2)
    lamFake = np.where(haveLargeDiff, lam2, 2.0 * lam2)
    return np.where(
        haveLargeDiff,
        relative_log_difference_no_tolerance_check(lam1, lamFake),
        relative_log_difference_taylor(lam1, lam2),
    )


# C must be symmetric!
@custom_jvp
def log_sqrt(C):
    return 0.5 * logh(C)


@log_sqrt.defjvp
def log_jvp(Cpack, Hpack):
    return log_sqrt(*Cpack), jvp(mtk_log_sqrt, Cpack, Hpack)[1]


@custom_jvp
def sqrtm(A):
    sqrtA, _ = sqrtm_dbp(A)
    return sqrtA


@sqrtm.defjvp
def jvp_sqrtm(primals, tangents):
    (A,) = primals
    (H,) = tangents
    sqrtA = sqrtm(A)
    dim = A.shape[0]
    # TODO(brandon): Use a stable algorithm for solving a Sylvester equation.
    # See https://en.wikipedia.org/wiki/Bartels%E2%80%93Stewart_algorithm
    # The following will only reliably work for small matrices.
    Iden = np.identity(dim)
    M = np.kron(sqrtA.T, Iden) + np.kron(Iden, sqrtA)
    Hvec = H.T.ravel()
    return sqrtA, (linalg.solve(M, Hvec)).reshape((dim, dim)).T


def sqrtm_dbp(A):
    """Matrix square root by product form of Denman-Beavers iteration.

    Translated from the Matrix Function Toolbox
    http://www.ma.man.ac.uk/~higham/mftoolbox
    Nicholas J. Higham, Functions of Matrices: Theory and Computation,
    SIAM, Philadelphia, PA, USA, 2008. ISBN 978-0-898716-46-7,
    """
    dim = A.shape[0]
    # must be reachable in the working precision, or all maxIters are used
    tol = 0.5 * np.sqrt(dim) * np.finfo(A.dtype).eps
    maxIters = 32
    scaleTol = 0.01

    def scaling(M):
        d = np.abs(linalg.det(M)) ** (1.0 / (2.0 * dim))
        g = 1.0 / d
        return g

    def cond_f(loopData):
        _, _, error, k, _ = loopData
        p = np.array([k < maxIters, error > tol], dtype=bool)
        return np.all(p)

    def body_f(loopData):
        X, M, error, k, diff = loopData
        g = np.where(diff >= scaleTol, scaling(M), 1.0)

        X *= g
        M *= g * g

        Y = X
        N = linalg.inv(M)
        Iden = np.identity(dim, dtype=A.dtype)
        X = 0.5 * X @ (Iden + N)
        M = 0.5 * (Iden + 0.5 * (M + N))
        error = np.linalg.norm(M - Iden, "fro")
        diff = np.linalg.norm(X - Y, "fro") / np.linalg.norm(X, "fro")
        k += 1
        return (X, M, error, k, diff)

    X0 = A
    M0 = A
    error0 = np.asarray(np.finfo(A.dtype).max, dtype=A.dtype)
    k0 = 0
    # want to force scaling on first iteration
    diff0 = np.asarray(2.0 * scaleTol, dtype=A.dtype)
    loopData0 = (X0, M0, error0, k0, diff0)

    X, _, _, k, _ = while_loop(cond_f, body_f, loopData0)

    return X, k


@custom_jvp
def logm_iss(A):
    X, k, m = _logm_iss(A)
    return (1 << k) * log_pade_pf(X - np.identity(A.shape[0]), m)


@logm_iss.defjvp
def logm_jvp(primals, tangents):
    (A,) = primals
    (H,) = tangents
    logA = logm_iss(A)
    DexpLogA = jacfwd(linalg.expm)(logA)
    dim = A.shape[0]
    JVP = linalg.solve(DexpLogA.reshape(dim * dim, -1), H.ravel())
    return logA, JVP.reshape(dim, dim)


def _logm_iss(A):
    """Logarithmic map by inverse scaling and squaring and Padé approximants

    Translated from the Matrix Function Toolbox
    http://www.ma.man.ac.uk/~higham/mftoolbox
    Nicholas J. Higham, Functions of Matrices: Theory and Computation,
    SIAM, Philadelphia, PA, USA, 2008. ISBN 978-0-898716-46-7,
    """
    dim = A.shape[0]
    c15 = log_pade_coefficients[15]

    def cond_f(loopData):
        _, _, k, _, _, converged = loopData
        conditions = np.array([~converged, k < 16], dtype=bool)
        return conditions.all()

    def compute_pade_degree(diff, j, itk):
        j += 1
        # Manually force the return type of searchsorted to
        # be 64-bit int, because it
        # returns 32-bit ints, ignoring the global `jax_enable_x64`
        # flag. This looks
        # like a bug. I filed an issue (#11375) with Jax to correct this.
        # If they fix it, the conversions on p and q can be removed.
        p = np.searchsorted(log_pade_coefficients[2:16], diff, side="right")\
            .astype(np.int64)
        p += 2
        q = np.searchsorted(
            log_pade_coefficients[2:16], diff / 2.0, side="right"
        ).astype(np.int64)
        q += 2
        m, j, converged = if_then_else(
            (2 * (p - q) // 3 < itk) | (j == 2), (p + 1, j, True),
            (0, j, False)
        )
        return m, j, converged

    def body_f(loopData):
        X, j, k, m, itk, converged = loopData
        diff = np.linalg.norm(X - np.identity(dim), ord=1)
        m, j, converged = if_then_else(
            diff < c15, compute_pade_degree(diff, j, itk), (m, j, converged)
        )
        X, itk = sqrtm_dbp(X)
        k += 1
        return X, j, k, m, itk, converged

    X = A
    j = 0
    k = 0
    m = 0
    itk = 5
    converged = False
    X, j, k, m, itk, converged = while_loop(
        cond_f, body_f, (X, j, k, m, itk, converged)
    )
    return X, k, m


def log_pade_pf(A, n):
    """Logarithmic map by Padé approximant and partial fractions"""
    Iden = np.identity(A.shape[0])
    X = np.zeros_like(A)
    quadPrec = 2 * n - 1
    xs, ws = create_padded_quadrature_rule_1D(quadPrec)

    def get_log_inc(A, x, w):
        B = Iden + x * A
        dXT = w * linalg.solve(B.T, A.T)
        return dXT

    dXsTransposed = vmap(get_log_inc, (None, 0, 0))(A, xs, ws)
    X = np.sum(dXsTransposed, axis=0).T

    return X


log_pade_coefficients = np.array(
    [
        1.100343044625278e-05,
        1.818617533662554e-03,
        1.620628479501567e-02,
        5.387353263138127e-02,
        1.135280226762866e-01,
        1.866286061354130e-01,
        2.642960831111435e-01,
        3.402172331985299e-01,
        4.108235000556820e-01,
        4.745521256007768e-01,
        5.310667521178455e-01,
        5.806887133441684e-01,
        6.240414344012918e-01,
        6.618482563071411e-01,
        6.948266172489354e-01,
        7.236382701437292e-01,
        7.488702930926310e-01,
        7.710320825151814e-01,
        7.905600074925671e-01,
        8.078252198050853e-01,
        8.231422814010787e-01,
        8.367774696147783e-01,
        8.489562661576765e-01,
        8.598698723737197e-01,
        8.696807597657327e-01,
        8.785273397512191e-01,
        8.865278635527148e-01,
        8.937836659824918e-01,
        9.003818585631236e-01,
        9.063975647545747e-01,
        9.118957765024351e-01,
        9.169328985287867e-01,
        9.215580354375991e-01,
        9.258140669835052e-01,
        9.297385486977516e-01,
        9.333644683151422e-01,
        9.367208829050256e-01,
        9.398334570841484e-01,
        9.427249190039424e-01,
        9.454154478075423e-01,
        9.479230038146050e-01,
        9.502636107090112e-01,
        9.524515973891873e-01,
        9.544998058228285e-01,
        9.564197701703862e-01,
        9.582218715590143e-01,
        9.599154721638511e-01,
        9.615090316568806e-01,
        9.630102085912245e-01,
        9.644259488813590e-01,
        9.657625632018019e-01,
        9.670257948457799e-01,
        9.682208793510226e-01,
        9.693525970039069e-01,
        9.704253191689650e-01,
        9.714430492527785e-01,
        9.724094589950460e-01,
        9.733279206814576e-01,
        9.742015357899175e-01,
        9.750331605111618e-01,
        9.758254285248543e-01,
        9.765807713611383e-01,
        9.773014366339591e-01,
        9.779895043950849e-01,
    ]
)
