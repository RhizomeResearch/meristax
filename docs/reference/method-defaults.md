# Method Defaults

Use this table to choose a starting configuration in `meristax.finetune`. For research comparisons, check the
[method fidelity notes](#method-fidelity-notes) and [full signatures](api/finetuning/index.md).

| Method                                           | Default                                                                                 |
| ------------------------------------------------ | --------------------------------------------------------------------------------------- |
| Linear head (`LinearHead`)                       | normal(0.02) weights (timm init), zero bias                                             |
| MLP head (`MLPHead`)                             | 2 layers, GELU, hidden dim equals input dim, no dropout                                 |
| Linear probe                                     | frozen backbone; new head normal(0.01) weights, zero bias (DINOv2/v3 linear eval)       |
| Full FT LLRD (`full_ft_llrd`)                    | decay 0.75, patch embedding frozen, multipliers in `plan.group_specs` for the optimizer |
| LoRA (`LoRAConfig`)                              | rank 8, alpha 16, `attention.qkv` and `attention.proj`, zero B, no dropout              |
| rsLoRA (`RsLoRAConfig`)                          | rank 32, alpha 16, scaling `alpha / sqrt(rank)`                                         |
| PiSSA (`PiSSAConfig`)                            | rank 16, top directions of a dense SVD, frozen residual                                 |
| LoRA+                                            | optional optimizer multiplier for B, disabled by default                                |
| LoRA-FA (`LoRAFAConfig`)                         | rank 8, frozen orthonormal A, zero B, corrected B gradient                              |
| EVA (`EVAInitializerConfig`)                     | required `rank_budget`, minimum 0 per layer, uncentered raw inputs                      |
| Static rank masks (`StaticRankMaskedLoRAConfig`) | rank 12, target rank 8, all 12 active initially, external schedule                      |
| AdaLoRA (`AdaLoRAConfig`)                        | rank 12, zero singular values, external rank-budget controller                          |
| DoRA (`DoRAConfig`)                              | rank 8, alpha 16, row norms as magnitudes, full norm gradient                           |
| VeRA (`VeRAConfig`)                              | rank 256, shared frozen bases, trainable input and output scales starting at 1 and 0    |
| RandLoRA (`RandLoRAConfig`)                      | four rank-one Gaussian bases, one zero-initialized scalar per basis                     |
| FourierFT (`FourierFTConfig`)                    | required `num_coefficients`, random frequencies, conjugate pairs, scale 1               |
| OFT / BOFT (`OrthogonalAdapterConfig`)           | dense input-side Cayley rotation, one factor, no block partition                        |
| BitFit (`BitFitConfig`)                          | bias leaves plus head, mask only                                                        |
| Adapter (`AdapterConfig`)                        | reduction factor 16, bottleneck 16–64, after the MLP, zero up projection                |
| AdaptFormer (`AdaptFormerConfig`)                | bottleneck 64, GELU, parallel MLP branch, zero up projection, trainable scale 1         |
| Parallel adapters (`ParallelAdapterConfig`)      | bottleneck 64, residual-sum side branch                                                 |
| AdapterFusion (`AdapterFusionConfig`)            | attention over named adapter banks, frozen task adapters, no dropout                    |
| Prompt tuning (`PromptConfig`)                   | 10 tokens, shallow, VPT xavier-uniform init on patch bases (normal std 0.02 otherwise)  |
| Soft prompts (`SoftPromptConfig`)                | 20 tokens at the input embeddings                                                       |
| Shallow VPT (`VPTShallowConfig`)                 | 50 prompt tokens at the input                                                           |
| Deep VPT (`VPTDeepConfig`)                       | 10 prompt tokens per layer                                                              |
| P-Tuning v2 (`PTuningV2Config`)                  | 10 independent prompt tokens per layer (`depth="all"`)                                  |
| Prefix tuning (`PrefixConfig`)                   | 16 prefix tokens, deep, projected key/value states                                      |
| Scale/shift (`ScaleShiftConfig`)                 | scale 1, shift 0                                                                        |
| IA3 (`IA3Config`)                                | output scales of 1 on `attention.k`, `attention.v` and `mlp.hidden`                     |
| Continued SSL                                    | LoRA r8/a16 plus the last block unfrozen                                                |
| L2-SP (`L2SPConfig`)                             | alpha 1e-3, beta 0, sum reduction, half-scaled paper objective                          |
| Feature distillation                             | MSE over 50/100 percent layers, normalized features, teacher gradient stopped           |
| Mixout                                           | p 0.1 anchored to pretrained weights                                                    |
| EWC                                              | diagonal Fisher penalty from supplied statistics, sum reduction                         |
| WiSE-FT (`interpolate_models`)                   | alpha 0.5, head kept from the base model by default                                     |
| Uniform soup (`uniform_soup`)                    | equal weights, head averaged by default                                                 |
| Task vectors (`task_vector`)                     | head excluded by default, scale 1 on apply                                              |
| TIES                                             | density 0.20 over the whole vector, sum sign election, disjoint mean merge              |
| DARE                                             | drop rate 0.90 with rescaling, per tensor                                               |
| Model breadcrumbs                                | drop bottom 5 percent and top 1 percent deltas                                          |
| Fisher merge                                     | diagonal Fisher-weighted averaging, each Fisher tree L2-normalized                      |
| RegMean                                          | ridge 1e-5, external input covariances, non-matrix leaves averaged                      |
| SAM/ASAM                                         | optimizer-side methods in [Auxinax](../how-to/finetuning/with-auxinax.md)               |

LoRA+ needs no model change. The optimizer can identify the `B` factors by their `lora_B` label prefix or
`lora.factor_B` tag. Set `lora_b_lr_ratio` in [Auxinax](../how-to/finetuning/with-auxinax.md#lora) to multiply their
learning rate. The default `None` leaves the ratio unchanged.

## Method fidelity notes

Match the target modules, initialization, scaling and gradient rule before comparing a run with a published result. The
links below pair the papers with code you can inspect. The [examples](../how-to/finetuning/peft-methods.md) use small
models so you can check the initial function and trainable parameter counts locally.

### Low-rank updates and initialization

- [LoRA](https://arxiv.org/abs/2106.09685) uses `alpha / rank` and zero `B`. Meristax targets the full fused QKV and
  output projections. For a Q,V-only comparison, select [projection segments](../how-to/finetuning/selectors.md). The
  uniform bound for `A` is `sqrt(6 / in_features)` here. Microsoft's
  [loralib](https://github.com/microsoft/LoRA/blob/main/loralib/layers.py) uses `1 / sqrt(in_features)`.
- [rsLoRA](https://arxiv.org/abs/2312.03732) changes the denominator to `sqrt(rank)`, as in
  [PEFT](https://github.com/huggingface/peft/blob/main/src/peft/tuners/lora/layer.py).
  [LoRA+](https://arxiv.org/abs/2402.12354) changes the optimizer's relative learning rates for `B` and `A`, as in the
  [LoRA+ optimizer](https://github.com/huggingface/peft/blob/main/src/peft/optimizers/loraplus.py).
- [QLoRA](https://arxiv.org/abs/2305.14314) combines several choices. A frozen `QArray` and a LoRA wrapper supply the
  model path. Match the [authors' recipe](https://github.com/artidoro/qlora) separately for NF4, double quantization,
  all-linear targeting and optimizer memory management. See
  [quantized adapters](../how-to/finetuning/lora.md#qlora-qdora-and-loftq).
- [PiSSA](https://arxiv.org/abs/2404.02948) splits the scaled principal singular values between the two factors, as in
  [PEFT's decomposition](https://github.com/huggingface/peft/blob/main/src/peft/utils/loftq_utils.py). All accepted
  `svd` settings use a dense economy SVD. `niter` is metadata. Meristax clips the rank before computing the scale and
  stores both factors in the weight dtype.
- [EVA](https://arxiv.org/html/2410.07170v5) redistributes ranks by explained variance. Meristax uses
  [PEFT's variance ratio](https://github.com/huggingface/peft/blob/main/src/peft/utils/incremental_pca.py), squared
  singular value divided by total layer variance. It uses a dense decomposition or
  [saved statistics](../how-to/finetuning/calibration-collectors.md#initialize-lora-with-eva). The
  [reference implementation](https://github.com/huggingface/peft/blob/main/src/peft/tuners/lora/eva.py) fits centered
  incremental PCA. Meristax defaults to uncentered raw inputs, no per-layer cap and a fixed `lora_alpha=16`. The paper
  rescales alpha when ranks change to keep alpha over rank constant.
- [LoRA-FA v3, Algorithm 1](https://arxiv.org/html/2308.03303v3) transforms the gradient of `B` by the inverse Gram
  matrix of `A` and divides by the square of the adapter scale. Meristax applies the correction in a custom backward
  rule. It uses orthonormal rows and a `1e-6` ridge. The paper draws Gaussian rows and the
  [PEFT optimizer](https://github.com/huggingface/peft/blob/main/src/peft/optimizers/lorafa.py) uses a `1e-8` ridge.
  Apply the gradient correction only once.
- [DoRA](https://arxiv.org/html/2402.09353v3) separates magnitude and direction. `norm_gradient="full"` differentiates
  the denominator as in Eq. 6. Use `"detached"` for the memory-saving gradient in Eq. 11 and
  [NVlabs' training implementation](https://github.com/NVlabs/DoRA/blob/main/commonsense_reasoning/peft/src/peft/tuners/dora.py).
- [AdaLoRA](https://arxiv.org/abs/2303.10512) allocates singular triplets across layers. The outer factors here start
  with standard deviation `0.001`, compared with `0.02` in
  [AdaLoRA's SVDLinear](https://github.com/QingruZhang/AdaLoRA/blob/main/loralib/loralib/adalora.py). Meristax supplies
  the triplets, orthogonality penalty and masks. Auxinax supplies the budget controller. A static LoRA rank mask on its
  own has no scoring or reallocation rule.

### Frozen bases, spectra and rotations

- [VeRA](https://arxiv.org/abs/2310.11454) trains two vectors over fixed projections. Meristax shares bases of matching
  shapes and starts the rank-space vector at `1`. The
  [PEFT default](https://github.com/huggingface/peft/blob/main/src/peft/tuners/vera/config.py) is `0.1`.
- [RandLoRA](https://arxiv.org/abs/2502.00987) uses learned diagonal factors and
  [enough bases to span the smaller dimension](https://github.com/huggingface/peft/blob/main/src/peft/tuners/randlora/layer.py).
  The Meristax variant learns one scalar per frozen matrix product. Its rank is bounded by `basis_count * rank`, at most
  four with the defaults.
- [FourierFT](https://arxiv.org/abs/2405.03003) uses a sparse two-dimensional spectrum and
  [the real part of an inverse 2-D FFT](https://github.com/huggingface/peft/blob/main/src/peft/tuners/fourierft/layer.py).
  Meristax learns real and imaginary coefficients for a flattened, row-major 1-D transform. The default conjugate
  pairing gives a real update. A shared seed alone cannot reproduce a 2-D frequency layout.
- [OFT](https://arxiv.org/abs/2306.07280) starts with an identity rotation on the input side. The default here uses a
  dense Cayley solve. Set `block_size` to limit the matrix size. Check the inverse approximation settings when comparing
  with [PEFT OFT](https://github.com/huggingface/peft/blob/main/src/peft/tuners/oft/layer.py).
  [BOFT](https://arxiv.org/abs/2311.06243) composes block rotations with permutations. The local `butterfly_cayley`
  option requires a block size that divides the adapted dimension. Match permutations and factor count as well as block
  size against [PEFT BOFT](https://github.com/huggingface/peft/blob/main/src/peft/tuners/boft/layer.py).

### Biases, feature scales and adapters

- [BitFit](https://arxiv.org/abs/2106.10199) selects biases and the task head. The
  [authors' code](https://github.com/benzakenelad/BitFit) targets language models. Meristax uses parameter tags and
  includes convolution biases by default.
- [IA3](https://arxiv.org/abs/2205.05638) scales keys, values and feed-forward features. Meristax scales each tagged
  module's output. When `mlp.hidden` selects `fc1` this precedes its nonlinearity.
  [PEFT](https://github.com/huggingface/peft/blob/main/src/peft/tuners/ia3/layer.py) can scale the input of the
  feed-forward output projection, after activation.
- [SSF](https://arxiv.org/abs/2210.08823) starts at exact identity here. Use `ScaleShiftConfig.paper_lian2022_vit()` for
  the
  [ViT insertion points and normal initialization](https://github.com/dongzelian/SSF/blob/main/models/vision_transformer.py)
  with standard deviation `0.02`.
- [Bottleneck adapters](https://arxiv.org/abs/1902.00751) default to a Kaiming down projection, zero up projection and a
  single insertion after the MLP. [Adapter-BERT](https://github.com/google-research/adapter-bert) uses small random
  weights and also inserts adapters after attention. Choose `placement="both"` for both sites.
- [Parallel adapters](https://arxiv.org/abs/2110.04366) here add a residual branch beside each selected block. The
  [authors' experiments](https://github.com/jxhe/unify-parameter-efficient-tuning) vary placement and scale.
  [AdaptFormer](https://arxiv.org/abs/2205.13535) places the branch beside the MLP. Use
  `AdaptFormerConfig.paper_chen2022()` for ReLU and fixed scale `0.1`. The
  [reference adapter](https://github.com/ShoufaChen/AdaptFormer/blob/main/models/adapter.py) also supports a learned
  scale.
- [AdapterFusion](https://arxiv.org/abs/2005.00247) combines frozen task adapters. Meristax starts with a zero query,
  random key and identity value, so the first attention weights are uniform. The
  [Adapters implementation](https://github.com/adapter-hub/adapters/blob/main/src/adapters/methods/modeling.py)
  initializes both query and key with random weights.

### Prompts and prefixes

- [Visual prompt tuning](https://arxiv.org/abs/2203.12119) uses the
  [VPT initialization](https://github.com/KMnP/vpt/blob/main/src/models/vit_prompt/vit.py) on patch models, extending
  the RGB fan-in to the actual input channel count. Match prompt count, depth and encoder mode separately.
- [Soft prompts](https://arxiv.org/abs/2104.08691) here copy token-embedding rows when available and otherwise use a
  normal draw. The [original code](https://github.com/google-research/prompt-tuning) offers several initializers.
- [P-Tuning v2](https://arxiv.org/abs/2110.07602) here inserts separate prompt tokens at each layer. The
  [authors' prefix encoder](https://github.com/THUDM/P-tuning-v2/blob/main/model/prefix_encoder.py) generates per-layer
  key/value states. The Meristax prompt route supports `reparameterizer="none"`.
- [Prefix tuning](https://arxiv.org/abs/2101.00190) prepends projected key/value states. Meristax uses a tanh projection
  by default on supported attentions. Compare prefix length, projection width and model placement against
  [PrefixTuning](https://github.com/XiangLi1999/PrefixTuning).
