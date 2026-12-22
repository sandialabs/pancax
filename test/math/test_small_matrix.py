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
