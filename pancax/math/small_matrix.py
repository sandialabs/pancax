"""
Closed form operations for the small matrices found at quadrature points.

``jnp.linalg.det`` and ``jnp.linalg.inv`` use pivoted LU factorizations and
triangular solves, either directly or when differentiated. Batched over every
quadrature point these dominate the cost of energy based losses, whereas the
expressions below compile to a few multiplications.
"""
import jax.numpy as jnp


def det(A):
    """
    :param A: matrices of shape ``(..., n, n)``
    :return: determinants of shape ``(...)``
    """
    n = _size(A)
    if n == 1:
        return A[..., 0, 0]
    elif n == 2:
        return A[..., 0, 0] * A[..., 1, 1] - A[..., 0, 1] * A[..., 1, 0]
    elif n == 3:
        return (
            A[..., 0, 0] * _minor(A, 1, 2, 1, 2)
            - A[..., 0, 1] * _minor(A, 1, 2, 0, 2)
            + A[..., 0, 2] * _minor(A, 1, 2, 0, 1)
        )
    return jnp.linalg.det(A)


def inv(A):
    """
    :param A: matrices of shape ``(..., n, n)``
    :return: inverses of shape ``(..., n, n)``
    """
    n = _size(A)
    if n == 1:
        return 1. / A
    elif n == 2:
        adj = [
            [A[..., 1, 1], -A[..., 0, 1]],
            [-A[..., 1, 0], A[..., 0, 0]]
        ]
    elif n == 3:
        # adjugate, i.e. the transpose of the cofactor matrix
        adj = [
            [
                _minor(A, 1, 2, 1, 2),
                -_minor(A, 0, 2, 1, 2),
                _minor(A, 0, 1, 1, 2)
            ],
            [
                -_minor(A, 1, 2, 0, 2),
                _minor(A, 0, 2, 0, 2),
                -_minor(A, 0, 1, 0, 2)
            ],
            [
                _minor(A, 1, 2, 0, 1),
                -_minor(A, 0, 2, 0, 1),
                _minor(A, 0, 1, 0, 1)
            ]
        ]
    else:
        return jnp.linalg.inv(A)

    adj = jnp.stack([jnp.stack(row, axis=-1) for row in adj], axis=-2)
    return adj / det(A)[..., None, None]


def matmul(A, B):
    """
    ``A @ B`` for 3x3 matrices in functions that are vmapped over many points

    In double precision a batched ``@`` becomes a separate BLAS call on GPUs,
    which is slow for small matrices and splits up the kernels around it.
    Written elementwise it compiles into those kernels instead. In single
    precision ``@`` is already compiled into them and is the faster option.
    """
    if jnp.result_type(A, B) != jnp.float64:
        return A @ B
    return sum(A[:, k, None] * B[None, k, :] for k in range(A.shape[1]))


def sum_over_nodes(a, b):
    """
    ``sum_n a[q, n, ...] (x) b[n, :]``, e.g. to interpolate the nodal values
    ``b`` with shape functions ``a``. Shape ``(nq, ..., b.shape[1])``

    Elementwise for the same reason as ``matmul``, but here that is faster in
    both precisions.
    """
    return sum(a[:, n, ..., None] * b[n] for n in range(b.shape[0]))


def _minor(A, r0, r1, c0, c1):
    return A[..., r0, c0] * A[..., r1, c1] - A[..., r0, c1] * A[..., r1, c0]


def _size(A):
    assert A.ndim >= 2 and A.shape[-1] == A.shape[-2], \
        f"Expected square matrices, got shape {A.shape}"
    return A.shape[-1]
