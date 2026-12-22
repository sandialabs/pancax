from pancax.math import small_matrix
import jax
import jax.numpy as jnp
import pytest


def matrices(n):
    # well conditioned, and including negative determinants
    key = jax.random.PRNGKey(n)
    A = 0.2 * jax.random.normal(key, (6, 5, n, n)) + jnp.eye(n)
    return A.at[0, :, 0, :].multiply(-1.)


@pytest.mark.parametrize("n", [1, 2, 3, 4])
@pytest.mark.parametrize("func", ["det", "inv"])
def test_matches_linalg(n, func):
    A = matrices(n)
    f, f_ref = getattr(small_matrix, func), getattr(jnp.linalg, func)
    assert jnp.allclose(f(A), f_ref(A))
    grad = jax.grad(lambda A: jnp.sum(jnp.sin(f(A))))(A)
    grad_ref = jax.grad(lambda A: jnp.sum(jnp.sin(f_ref(A))))(A)
    assert jnp.allclose(grad, grad_ref)


def test_det_gradient_of_singular_matrix():
    # the cofactors are finite even though the inverse is not
    A = jnp.diag(jnp.array([1., 2., 0.]))
    assert jnp.allclose(
        jax.grad(small_matrix.det)(A), jnp.diag(jnp.array([0., 0., 2.]))
    )


def test_not_square():
    with pytest.raises(AssertionError):
        small_matrix.det(jnp.zeros((2, 3)))


def test_matmul():
    from pancax.math import small_matrix
    import jax
    import jax.numpy as jnp
    key_1, key_2 = jax.random.split(jax.random.PRNGKey(0))
    for dtype in (jnp.float32, jnp.float64):
        A = jax.random.normal(key_1, (10, 3, 3), dtype=dtype)
        B = jax.random.normal(key_2, (10, 3, 3), dtype=dtype)
        AB = jax.vmap(small_matrix.matmul)(A, B)
        assert jnp.allclose(AB, A @ B, atol=1e-5)


def test_sum_over_nodes():
    from pancax.math import small_matrix
    import jax
    import jax.numpy as jnp
    keys = jax.random.split(jax.random.PRNGKey(0), 3)
    N = jax.random.normal(keys[0], (4, 8))
    dN = jax.random.normal(keys[1], (4, 8, 3))
    u = jax.random.normal(keys[2], (8, 2))
    assert jnp.allclose(small_matrix.sum_over_nodes(N, u), N @ u)
    assert jnp.allclose(
        small_matrix.sum_over_nodes(dN, u), jnp.einsum("qni,nj->qij", dN, u)
    )
