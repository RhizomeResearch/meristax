# serialization qualification

These supplemental checks use the setup in the [guide](../../how-to/finetuning/serialization.md). Run live examples with
the opt-in test documented in [testing](../testing.md). Hardware, publication and external exporter procedures require
separate qualification.

## Share a bundle on the Hub

```python docs-test:skip
mxft.push_bundle_to_hub(
    "your-name/vit-lora", "delta", base_model="RhizomeResearch/dinov2-vits14-reg"
)
```
