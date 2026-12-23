from typing import Any, Callable, Optional
import equinox as eqx
import jax
import jax.flatten_util
import jax.numpy as jnp
import optax
from jax.scipy.linalg import solve_triangular


class OptimizerState(eqx.Module):
    opt_state: Any
    epoch: Any
    filter_spec: Any
    is_ensemble: bool


class AbstractOptimizer(eqx.Module):
    loss_function: Callable
    # opt: optax.GradientTransformation = eqx.field(static=True)
    opt: any
    has_aux: bool
    jit: bool
    ensemble_step: any
    single_step: any
    multi_step: any

    def __init__(
        self,
        loss_function: Any,
        opt: optax.GradientTransformation,
        *,
        has_aux: bool = False,
        jit: bool = True,
    ):
        self.loss_function = loss_function
        self.opt = opt
        self.has_aux = has_aux
        self.jit = jit

        if self.jit:
            self.ensemble_step = eqx.filter_jit(self._ensemble_step)
            self.single_step = eqx.filter_jit(self._single_step)
            self.multi_step = eqx.filter_jit(self._multi_step)
        else:
            self.ensemble_step = self._ensemble_step
            self.single_step = self._single_step
            self.multi_step = self._multi_step

    def init(
        self,
        params,
        filter_spec: Optional[Any] = None
    ):
        if filter_spec is None:
            filter_spec = params.freeze_physics_normalization_filter()

        is_ensemble = params.is_ensemble

        trainable_params = self._trainable_params(params, filter_spec)
        opt_state = self.opt.init(trainable_params)

        return OptimizerState(
            opt_state=opt_state,
            epoch=jnp.asarray(0),
            filter_spec=filter_spec,
            is_ensemble=is_ensemble,
        )

    def step(self, params, state: OptimizerState, *args):
        if state.is_ensemble:
            return self.ensemble_step(params, state, *args)
        else:
            return self.single_step(params, state, *args)

    def run(self, params, state: OptimizerState, n_steps: int, *args):
        """
        Take ``n_steps`` optimizer steps in a single compiled loop.

        Equivalent to calling ``step`` ``n_steps`` times, but without
        returning to Python in between, which is faster when steps are
        cheap. Each distinct ``n_steps`` triggers a new compilation.

        :param n_steps: number of steps to take, at least 1
        :return: params, state, and the ``step`` losses stacked along a new
            leading axis of length ``n_steps``
        """
        if n_steps < 1:
            raise ValueError(f"n_steps must be at least 1, got {n_steps}")
        return self.multi_step(params, state, n_steps, *args)

    @staticmethod
    def _trainable_params(params, filter_spec):
        return eqx.filter(
            eqx.filter(params, filter_spec),
            eqx.is_inexact_array,
        )

    def _multi_step(self, params, state: OptimizerState, n_steps, *args):
        step = self._ensemble_step if state.is_ensemble \
            else self._single_step
        dynamic, static = eqx.partition((params, state), eqx.is_array)

        def body(dynamic, _):
            params, state = eqx.combine(dynamic, static)
            params, state, loss = step(params, state, *args)
            return eqx.filter((params, state), eqx.is_array), loss

        dynamic, losses = jax.lax.scan(body, dynamic, None, length=n_steps)
        params, state = eqx.combine(dynamic, static)
        return params, state, losses

    def _single_step(self, params, state: OptimizerState, *args):
        filter_spec = state.filter_spec
        diff_params, static_params = eqx.partition(params, filter_spec)
        loss_and_grads = eqx.filter_value_and_grad(
            self.loss_function.filtered_loss,
            has_aux=True,
        )
        loss, grads = loss_and_grads(
            diff_params,
            static_params,
            *args,
        )
        grads = self._trainable_params(grads, filter_spec)
        trainable_params = self._trainable_params(params, filter_spec)

        updates, opt_state = self.opt.update(
            grads,
            state.opt_state,
            trainable_params,
        )

        params = eqx.apply_updates(params, updates)

        state = OptimizerState(
            opt_state=opt_state,
            epoch=state.epoch + 1,
            filter_spec=state.filter_spec,
            is_ensemble=state.is_ensemble,
        )

        return params, state, loss

    def _ensemble_step(self, params, state: OptimizerState, *args):
        filter_spec = state.filter_spec
        diff_params, static_params = eqx.partition(params, filter_spec)
        loss_and_grads = eqx.filter_vmap(
            eqx.filter_value_and_grad(
                self.loss_function.filtered_loss,
                has_aux=self.has_aux
            ),
            in_axes=(eqx.if_array(0), eqx.if_array(0), None)
        )
        loss, grads = loss_and_grads(diff_params, static_params, *args)

        grads = self._trainable_params(grads, filter_spec)
        trainable_params = self._trainable_params(params, filter_spec)

        updates, opt_state = self.opt.update(
            grads,
            state.opt_state,
            trainable_params,
        )

        params = eqx.apply_updates(params, updates)

        state = OptimizerState(
            opt_state=opt_state,
            epoch=state.epoch + 1,
            filter_spec=state.filter_spec,
            is_ensemble=state.is_ensemble,
        )

        return params, state, loss


class Adam(AbstractOptimizer):
    def __init__(
        self,
        loss_function: Callable,
        learning_rate: float,
        # TODO this option should probably be on the base class
        clip_gradients: Optional[bool] = False,
        decay_rate: Optional[float] = 0.99,
        has_aux: Optional[bool] = False,
        jit: Optional[bool] = True,
        transition_steps: Optional[int] = 500
    ) -> None:
        # TODO figure out how best to handle scheduler
        scheduler = optax.exponential_decay(
            init_value=learning_rate,
            transition_steps=transition_steps,
            decay_rate=decay_rate,
        )

        if clip_gradients:
            opt = optax.chain(
                optax.clip_by_global_norm(1.0),
                optax.scale_by_adam(),
                optax.scale_by_schedule(scheduler),
                optax.scale(-1.0),
            )
        else:
            opt = optax.chain(
                optax.scale_by_adam(),
                optax.scale_by_schedule(scheduler),
                optax.scale(-1.0),
            )

        # updating one long vector takes far less time on a GPU than updating
        # each weight and bias separately
        opt = optax.flatten(opt)

        super().__init__(
            loss_function,
            opt,
            has_aux=has_aux,
            jit=jit
        )


def lbfgs_direction(grad, dxs, dgs):
    """
    Product of the L-BFGS inverse Hessian with ``grad``, using the compact
    representation of Byrd, Nocedal and Schnabel (1994), eqn. 3.1.

    This matches the usual two-loop recursion, but needs a few matrix products
    rather than a sequential loop over the history, which is slow on GPUs.

    :param grad: gradient, shape (n,)
    :param dxs: parameter differences, oldest first, shape (m, n). Unused
        rows are zero and come first
    :param dgs: gradient differences, same layout as ``dxs``
    """
    dx_dg = dxs @ dgs.T
    curvature = jnp.diag(dx_dg)
    used = curvature > 0.
    # unit diagonal on unused rows, which keeps them out of the solves
    R = jnp.triu(dx_dg) + jnp.diag(jnp.where(used, 0., 1.))

    # initial inverse Hessian, or a first step of at most unit length
    dg_sq = jnp.dot(dgs[-1], dgs[-1])
    gamma = jnp.where(
        used[-1],
        curvature[-1] / jnp.where(used[-1], dg_sq, 1.),
        1. / jnp.maximum(jnp.linalg.norm(grad), 1.)
    )
    a = solve_triangular(R, dxs @ grad)
    dg_a = dgs.T @ a
    b = solve_triangular(
        R, curvature * a + gamma * (dgs @ (dg_a - grad)), trans=1
    )
    return gamma * (grad - dg_a) + dxs.T @ b


class LBFGSOptState(eqx.Module):
    """
    :param linesearch_state: optax line search state
    :param dxs: history of parameter differences, oldest first
    :param dgs: history of gradient differences, oldest first
    :param value: loss at the current parameters
    :param grad: gradient at the current parameters
    :param grad_norm_0: gradient norm at the first step
    :param done: whether the gradient tolerance is met or the line search can
        no longer make progress
    """
    linesearch_state: Any
    dxs: Any
    dgs: Any
    value: Any
    grad: Any
    grad_norm_0: Any
    done: Any


class LBFGS(AbstractOptimizer):
    r"""
    L-BFGS with a zoom line search satisfying the strong Wolfe conditions.

    Each ``step`` is one full iteration, including its line search, so the
    number of loss evaluations per step varies (it is usually one). The
    returned loss is evaluated at the updated parameters.

    The loss must be deterministic. The gradient found by the line search is
    reused by the next step, so call ``init`` again if the parameters or the
    extra arguments to ``step`` are changed between steps.

    ``state.opt_state.done`` is set once
    :math:`\|g\| \leq atol + rtol\|g_0\|` or when the line search can no longer
    move the parameters. It is only a flag, and stepping further is allowed.

    :param rtol: gradient tolerance relative to the first gradient
    :param atol: absolute gradient tolerance
    :param history_length: number of past steps used to approximate the
        inverse Hessian
    :param max_linesearch_steps: maximum loss evaluations per line search
    """
    atol: float
    history_length: int
    rtol: float

    def __init__(
        self,
        loss_function: Callable,
        has_aux: Optional[bool] = False,
        jit: Optional[bool] = True,
        rtol: Optional[float] = 1.0e-6,
        atol: Optional[float] = 1.0e-8,
        history_length: Optional[int] = 50,
        max_linesearch_steps: Optional[int] = 30
    ) -> None:
        opt = optax.scale_by_zoom_linesearch(
            max_linesearch_steps=max_linesearch_steps,
            initial_guess_strategy="one"
        )
        self.atol = atol
        self.history_length = history_length
        self.rtol = rtol
        super().__init__(
            loss_function,
            opt,
            has_aux=has_aux,
            jit=jit
        )

    def init(
        self,
        params,
        filter_spec: Optional[Any] = None
    ):
        if filter_spec is None:
            filter_spec = params.freeze_physics_normalization_filter()

        def init_member(trainable_params):
            # the first step fills in the values, since they need the loss
            x, _ = jax.flatten_util.ravel_pytree(trainable_params)
            history = jnp.zeros((self.history_length, x.size), x.dtype)
            return LBFGSOptState(
                linesearch_state=self.opt.init(x),
                dxs=history,
                dgs=history,
                value=jnp.zeros((), x.dtype),
                grad=jnp.zeros_like(x),
                grad_norm_0=jnp.zeros((), x.dtype),
                done=jnp.asarray(False)
            )

        if params.is_ensemble:
            init_member = jax.vmap(init_member)

        return OptimizerState(
            opt_state=init_member(self._trainable_params(params, filter_spec)),
            epoch=jnp.asarray(0),
            filter_spec=filter_spec,
            is_ensemble=params.is_ensemble,
        )

    def _member_step(self, params, opt_state, filter_spec, epoch, *args):
        """
        One iteration for a single model
        """
        x, unravel = jax.flatten_util.ravel_pytree(
            self._trainable_params(params, filter_spec)
        )

        def objective(x):
            diff_params, static_params = eqx.partition(
                eqx.combine(unravel(x), params), filter_spec
            )
            return self.loss_function.filtered_loss(
                diff_params, static_params, *args
            )

        def value_fn(x):
            return objective(x)[0]

        def first_evaluation(x):
            value, grad = jax.value_and_grad(value_fn)(x)
            return value, grad, jnp.linalg.norm(grad)

        # epoch is shared by an ensemble, so this stays a real branch in vmap
        value, grad, grad_norm_0 = jax.lax.cond(
            epoch == 0,
            first_evaluation,
            lambda _: (opt_state.value, opt_state.grad, opt_state.grad_norm_0),
            x
        )

        # start over from steepest descent if round-off spoiled the history
        dxs, dgs = opt_state.dxs, opt_state.dgs
        direction = lbfgs_direction(grad, dxs, dgs)
        # also false for NaNs
        is_descent = jnp.dot(direction, grad) > 0.
        dxs, dgs = jax.tree_util.tree_map(
            lambda h: jnp.where(is_descent, h, 0.), (dxs, dgs)
        )
        direction = jnp.where(
            is_descent, direction,
            grad / jnp.maximum(jnp.linalg.norm(grad), 1.)
        )

        dx, linesearch_state = self.opt.update(
            -direction, opt_state.linesearch_state, x,
            value=value, grad=grad, value_fn=value_fn
        )
        x = x + dx
        new_grad = linesearch_state.grad

        # only pairs with positive curvature keep the Hessian positive definite
        dg = new_grad - grad
        eps = jnp.finfo(x.dtype).eps
        keep = jnp.dot(dx, dg) > eps * jnp.dot(dg, dg)
        dxs, dgs = jax.tree_util.tree_map(
            lambda h, d: jnp.where(
                keep, jnp.concatenate((h[1:], d[None])), h
            ),
            (dxs, dgs), (dx, dg)
        )

        converged = \
            jnp.linalg.norm(new_grad) <= self.atol + self.rtol * grad_norm_0
        opt_state = LBFGSOptState(
            linesearch_state=linesearch_state,
            dxs=dxs,
            dgs=dgs,
            value=linesearch_state.value,
            grad=new_grad,
            grad_norm_0=grad_norm_0,
            done=converged | jnp.all(dx == 0.)
        )
        return unravel(x), opt_state, objective(x)

    def _update(self, step, params, state: OptimizerState):
        trainable_params, opt_state, loss = step(params, state.opt_state)
        state = OptimizerState(
            opt_state=opt_state,
            epoch=state.epoch + 1,
            filter_spec=state.filter_spec,
            is_ensemble=state.is_ensemble,
        )
        return eqx.combine(trainable_params, params), state, loss

    def _single_step(self, params, state: OptimizerState, *args):
        def step(params, opt_state):
            return self._member_step(
                params, opt_state, state.filter_spec, state.epoch, *args
            )

        return self._update(step, params, state)

    def _ensemble_step(self, params, state: OptimizerState, *args):
        @eqx.filter_vmap
        def step(params, opt_state):
            return self._member_step(
                params, opt_state, state.filter_spec, state.epoch, *args
            )

        return self._update(step, params, state)
