"""LoRA plan with optional Auxinax grouped AdamW integration."""

import equinox as eqx
import jax.random as jr

import meristax.training as mxt

model = eqx.nn.MLP(4, 2, 8, 2, key=jr.PRNGKey(0))
lora_model = mxt.apply_lora(
    model,
    mxt.LoRAConfig(target=mxt.TargetSpec(predicate=mxt.is_linear), rank=2),
    key=jr.PRNGKey(1),
)
plan = mxt.prepare_training(
    lora_model,
    trainable=mxt.TrainableSpec(mode="peft", method_name="lora"),
)

try:
    import auxinax.training as axt
except ImportError:
    axt = None

if axt is None:
    print(plan.report)
else:
    optim = axt.adamw_from_plan(
        plan,
        total_steps=1_000,
        base_lr=2e-4,
        schedule="warmup_cosine",
        weight_decay=0.0,
        lora_b_lr_ratio=16.0,
    )
    opt_state = optim.init(plan.trainable)
    del opt_state
    print(optim.report.group_table())
