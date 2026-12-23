from pancax.networks.fourier_features import FourierFeatures
import jax
import jax.numpy as jnp
import pytest


@pytest.mark.parametrize("mode", ["gaussian", "dyadic"])
@pytest.mark.parametrize("include_input", [True, False])
@pytest.mark.parametrize("encode_features", [None, 2, 3])
def test_out_features(mode, include_input, encode_features):
    layer = FourierFeatures(
        3, 4, jax.random.PRNGKey(0), mode=mode,
        include_input=include_input, encode_features=encode_features
    )
    assert layer(jnp.ones(3)).shape == (layer.out_features,)
    assert layer(jnp.ones((5, 3))).shape == (5, layer.out_features)
