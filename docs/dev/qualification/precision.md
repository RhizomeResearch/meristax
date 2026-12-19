# precision qualification

These supplemental checks use the setup in the [guide](../../concepts/precision.md). Run live examples with the opt-in
test documented in [testing](../testing.md). Hardware, publication and external exporter procedures require separate
qualification.

## Fused Attention on GPU

```python docs-test:skip
@eqx.filter_jit
def predict(model, images):
    return jax.vmap(lambda x: model(x, inference=True))(images)


logits = predict(cudnn_model, images.astype(jnp.bfloat16))
```
