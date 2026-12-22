import pytest


def symmetric_tensors():
    import jax.numpy as jnp
    from scipy.spatial.transform import Rotation
    R = jnp.asarray(Rotation.random(random_state=41).as_matrix())
    lams = [
        [2.0, 0.5, 1.3], [2.0, 0.5, 2.0], [1.2, 1.2, 1.2],
        [1.0, 1.0 + 1e-9, 0.7], [1.0, 1.03, 0.99], [40.0, 1.0, 0.02]
    ]
    return [R @ jnp.diag(jnp.array(lam)) @ R.T for lam in lams]


def direction():
    import jax.numpy as jnp
    return jnp.array([[0.3, -0.5, 0.2], [-0.5, 0.1, 0.7], [0.2, 0.7, -0.4]])


def central_difference(f, A, H, eps):
    return (f(A + eps * H) - f(A - eps * H)) / (2.0 * eps)


@pytest.mark.parametrize("n", range(6))
def test_log_sqrt_and_derivative(n):
    from pancax.math import tensor_math
    import jax
    import numpy as np
    import scipy.linalg

    def ref(A):
        return 0.5 * scipy.linalg.logm(np.asarray(A)).real

    C, H = symmetric_tensors()[n], direction()
    for func in (tensor_math.mtk_log_sqrt, tensor_math.log_sqrt):
        val, dval = jax.jvp(func, (C,), (H,))
        assert np.allclose(val, ref(C), atol=1e-12)
        fd = central_difference(ref, C, H, 1e-6)
        assert np.allclose(dval, fd, rtol=1e-5, atol=1e-7)


# The direction does not commute with the tensor here, so this also covers the
# derivatives of the eigenvectors
@pytest.mark.parametrize("m", [-0.5, 0.25, 3.0])
@pytest.mark.parametrize("n", range(6))
def test_pow_and_derivative(n, m):
    from pancax.math import tensor_math
    import jax
    import jax.numpy as jnp
    import numpy as np

    def ref(A):
        lam, V = np.linalg.eigh(np.asarray(A))
        return V @ np.diag(lam**m) @ V.T

    C, H = symmetric_tensors()[n], direction()
    val, dval = jax.jvp(lambda A: tensor_math.mtk_pow(A, m), (C,), (H,))
    fd = central_difference(ref, C, H, 1e-6)
    assert np.allclose(val, ref(C), rtol=1e-10, atol=1e-10)
    assert np.allclose(dval, fd, rtol=1e-5, atol=1e-5 * np.abs(fd).max())

    (log, val_2), (dlog, dval_2) = jax.jvp(
        lambda A: tensor_math.mtk_log_sqrt_and_pow(A, m), (C,), (H,)
    )
    log_ref, dlog_ref = jax.jvp(tensor_math.mtk_log_sqrt, (C,), (H,))
    assert jnp.allclose(log, log_ref) and jnp.allclose(dlog, dlog_ref)
    assert jnp.allclose(val_2, val) and jnp.allclose(dval_2, dval)


def test_log_sqrt_and_pow_exponent_derivative():
    from jax.test_util import check_grads
    from pancax.math import tensor_math
    for C in symmetric_tensors()[:3]:
        check_grads(
            lambda m: tensor_math.mtk_log_sqrt_and_pow(C, m)[1],
            (0.3,), order=1, modes=["fwd", "rev"]
        )


def test_pow_is_exponential_of_log():
    from pancax.math import tensor_math
    import jax
    import jax.numpy as jnp
    for C in symmetric_tensors():
        E, P = tensor_math.mtk_log_sqrt_and_pow(C, 0.35)
        assert jnp.allclose(P, jax.scipy.linalg.expm(0.7 * E), rtol=1e-10)


# the second derivative must also use the custom rule, or it is wrong here
def test_log_sqrt_second_derivative_at_identity():
    from pancax.math import tensor_math
    import jax
    import jax.numpy as jnp

    def energy(F):
        E = tensor_math.mtk_log_sqrt(F.T @ F)
        return jnp.sum(E * E)

    H = direction()
    _, d2 = jax.jvp(jax.grad(energy), (jnp.eye(3),), (H,))
    # small strain limit, energy = sym(H) : sym(H)
    assert jnp.allclose(jnp.sum(d2 * H), 2.0 * jnp.sum(H * H))


def test_sqrtm_converges_in_single_precision():
    from pancax.math import tensor_math
    import jax.numpy as jnp
    C = jnp.asarray(symmetric_tensors()[0], dtype=jnp.float32)
    X, k = tensor_math.sqrtm_dbp(C)
    assert k < 10
    assert jnp.allclose(X @ X, C, atol=1e-5)


# Compares against differences of the first derivative, taken from the formula
# with an accurate eigen solver, for repeated, close and distinct eigenvalues
@pytest.mark.parametrize("mode", ["fwd-fwd", "fwd-rev", "rev-rev"])
@pytest.mark.parametrize("m", [None, 0.25, -0.5])
@pytest.mark.parametrize("n", range(5))
def test_second_derivatives(n, m, mode):
    from pancax.math import tensor_math
    import jax
    import jax.numpy as jnp
    import numpy as np

    C, H = symmetric_tensors()[n], direction()
    K = jnp.array([[0.1, 0.4, -0.3], [0.4, -0.6, 0.2], [-0.3, 0.2, 0.5]])
    W = jnp.array([[0.7, 0.2, 0.1], [0.2, -0.3, 0.6], [0.1, 0.6, 0.4]])

    def func(A):
        if m is None:
            return jnp.sum(W * tensor_math.mtk_log_sqrt(A))
        return jnp.sum(W * tensor_math.mtk_pow(A, m))

    def first_derivative(A):
        lam, V = np.linalg.eigh(np.asarray(A))
        a, b = lam[:, None], lam[None, :]
        is_close = np.abs(a - b) < 1e-4
        d = np.where(is_close, 1.0, a - b)
        mid = 0.5 * (a + b)
        if m is None:
            D = np.where(is_close, 0.5 / mid, 0.5 * np.log(a / b) / d)
        else:
            D = np.where(is_close, m * mid**(m - 1.0), (a**m - b**m) / d)
        return np.sum(W * (V @ (D * (V.T @ H @ V)) @ V.T))

    if mode == "fwd-fwd":
        val = jax.jvp(
            lambda A: jax.jvp(func, (A,), (H,))[1], (C,), (K,)
        )[1]
    elif mode == "fwd-rev":
        val = jnp.sum(H * jax.jvp(jax.grad(func), (C,), (K,))[1])
    else:
        val = jnp.sum(K * jax.grad(
            lambda A: jnp.sum(H * jax.grad(func)(A))
        )(C))
    ref = central_difference(first_derivative, C, K, 1e-3)
    fine = central_difference(first_derivative, C, K, 5e-4)
    ref = (4.0 * fine - ref) / 3.0
    assert np.allclose(val, ref, rtol=1e-6, atol=1e-7)
