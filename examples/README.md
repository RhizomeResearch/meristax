# Offline examples

Run scripts from a source checkout with Meristax installed. The scripts use tiny inputs and initialize local models. The
[tutorials](../docs/tutorials/index.md) explain how to choose a model and interpret the outputs.

| Goal                        | Script                                                                                           | Additional packages               |
| --------------------------- | ------------------------------------------------------------------------------------------------ | --------------------------------- |
| Check vision features       | [Extract patch and class tokens](vision_feature_extraction.py)                                   | Base                              |
| Encode text                 | [Use token IDs and masks](language_encoder.py)                                                   | Base                              |
| Train query masks           | [Run a segmentation step](query_segmentation_training.py)                                        | Base                              |
| Fit a probe                 | [Linear](finetuning/linear_probe_vit.py) or [dense](finetuning/dense_probe_vit.py)               | Base                              |
| Insert adapters             | [Audio block](finetuning/adapter_ast.py) or [LoRA](finetuning/lora_auxinax.py)                   | Auxinax for LoRA optimizer groups |
| Configure optimizer groups  | [Layer-wise decay](finetuning/full_ft_llrd_optax.py)                                             | Optax                             |
| Interpolate weights         | [WiSE-FT](finetuning/wise_ft.py)                                                                 | Base                              |
| Select a checkpoint         | [Quantized classifier](finetuning/quantized_classifier.py)                                       | Auxinax                           |
| Compare recovery strategies | [Classifier](finetuning/quantized_recovery.py) or [retriever](finetuning/quantized_retrieval.py) | Auxinax                           |

```bash
python examples/vision_feature_extraction.py
python examples/finetuning/quantized_classifier.py results
```

Use a fresh output directory for the classifier. Its `comparison.json` records the size and quality constraints,
selection and held-out result. See the [experiment protocol](../docs/research/quantized-recovery.md) before applying the
same procedure to a trained checkpoint.
