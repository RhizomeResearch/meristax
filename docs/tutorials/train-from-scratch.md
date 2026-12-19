# Train a model from scratch

Before adding a pretrained backbone, check that a tiny model can learn a known relationship. This CPU example fits one
weight and one bias using synthetic measurements. The model sees only the training inputs until evaluation.

## Select the parameters

`mode="full"` selects trainable parameters throughout a fresh model. Pass the selected partition into the optimizer. A
larger model may also have buffers or state that must remain outside gradient updates.

```python
import equinox as eqx
import jax
import jax.numpy as jnp

import meristax.training as mxt

model = eqx.nn.Linear(1, 1, key=jax.random.key(42))
plan = mxt.prepare_training(model, trainable=mxt.TrainableSpec(mode="full"))
mxt.validate_plan(plan)
assert plan.report.trainable_params == plan.report.total_params == 2

train_x = jnp.array([[-1.0], [-0.5], [0.5], [1.0]])
train_y = 0.5 - 2 * train_x
```

## Update only the selected leaves

Use the model on one row and vectorize over rows. The loss combines the trainable and frozen partitions inside the
compiled step. Pass the frozen tree as an argument so compiled code can reuse it across updates.

```python
def loss(params, frozen, x, y):
    predict = eqx.combine(params, frozen)
    residual = jax.vmap(predict)(x) - y
    return jnp.mean(residual**2)


@eqx.filter_jit
def step(params, frozen, x, y):
    grads = eqx.filter_grad(loss)(params, frozen, x, y)
    return eqx.apply_updates(params, jax.tree.map(lambda g: -0.25 * g, grads))


params = plan.trainable
for _ in range(16):
    params = step(params, plan.frozen, train_x, train_y)
```

## Check predictions on new inputs

The initial and trained models see the same held-out measurements. Check both the improvement and the expected slope. A
shape check alone would miss a training loop that discards its updates.

```python
test_x = jnp.array([[-0.75], [0.0], [0.75]])
test_y = 0.5 - 2 * test_x
before = loss(plan.trainable, plan.frozen, test_x, test_y)
after = loss(params, plan.frozen, test_x, test_y)
trained = plan.combine(params)

assert jnp.isfinite(after) and after < before
assert jnp.allclose(trained.weight, -2.0, atol=0.01)
assert jnp.allclose(jax.vmap(trained)(test_x), test_y, atol=0.01)
```

For grouped updates, use the same plan with [Auxinax](../how-to/training/with-auxinax.md) or
[Optax](../how-to/training/with-optax.md). To adapt a checkpoint, [install LoRA first](lora.md) and prepare a new plan
for the adapters.
