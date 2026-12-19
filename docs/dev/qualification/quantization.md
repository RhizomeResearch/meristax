# quantization qualification

These supplemental checks use the setup in the [guide](../../how-to/quantization.md). Run live examples with the opt-in
test documented in [testing](../testing.md). Hardware, publication and external exporter procedures require separate
qualification.

## Save, Load and Export

```python docs-test:network
from huggingface_hub import snapshot_download

dinov2 = meristax.from_pretrained("dinov2_vits14_reg", dynamic_img_size=True)
photos = np.random.default_rng(0).normal(size=(16, 3, 224, 224)).astype(np.float32)  # use real images
q_dinov2, report = mxq.quantize_ptq(dinov2, forward, [(photos[:8],), (photos[8:],)], weights=w4)

published = inspect_checkpoint(snapshot_download("RhizomeResearch/dinov2-vits14-reg"))
dinov2_config = published.model_config | {"dynamic_img_size": True}
save_model("dinov2-vits14-w4", q_dinov2, dinov2_config, provenance=report.to_provenance_dict())
half = from_pretrained("dinov2-vits14-w4", dtype=jnp.bfloat16)
tokens = predict(half, photos[:2].astype(jnp.bfloat16))
```
