# checkpoints qualification

These supplemental checks use the setup in the [guide](../../how-to/checkpoints.md). Run live examples with the opt-in
test documented in [testing](../testing.md). Hardware, publication and external exporter procedures require separate
qualification.

## Share a Model on the Hub

```python docs-test:skip
from meristax.serialization import push_to_hub

revision = push_to_hub("your-name/tiny-vit", model, config, card_metadata={"license": "mit"})
reloaded = meristax.from_pretrained("your-name/tiny-vit", revision=revision)
```
