"""Meristax checkpoints: a ``config.json`` beside named ``safetensors`` tensors.

A checkpoint is a directory, local or in a Hugging Face Hub repository::

    config.json                     format, architecture, model_config, provenance
    model.safetensors               or model.safetensors.index.json and shards
    state.safetensors               the model's eqx.nn.State, when has_state is true

Each tensor is named by :func:`meristax.core.paths.path_to_str` of its PyTree
path, and each state tensor by the path of its ``eqx.nn.StateIndex`` in the
model, so loading matches leaves by name, never by position.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from math import prod
from pathlib import Path
from types import NoneType
from typing import Any, cast, overload

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import numpy as np
from jax.typing import DTypeLike
from jaxtyping import PRNGKeyArray
from loguru import logger

from meristax import __version__, _hub
from meristax._checkpoint_limits import CheckpointLimits, limit_error, resolve_limits
from meristax._hub import HubSource, VerifyMode
from meristax._io import (
    atomic_directory,
    canonical_json,
    parse_document,
    parse_json_object,
    preview,
    read_verified,
    require_fields,
    require_replaceable,
    validate_sha256,
)
from meristax._safetensors import (
    DEFAULT_MAX_SHARD_BYTES,
    SafetensorsHeader,
    TensorEntry,
    _host_array,
    plan_shards,
    read_safetensors_header,
    read_tensors,
    require_storable_dtype,
    require_within_limits,
    tensor_bytes,
    write_safetensors,
)
from meristax.core._quantize import (
    has_peft_wrappers,
    has_quantized_nodes,
    is_fake_quantized,
    is_fixed_code_weight,
    is_qarray,
    iter_qarray_children,
    require_unpacked_qarray,
)
from meristax.core.factory import DEFAULT_SEED
from meristax.core.paths import (
    bind_state,
    is_state_index,
    named_arrays,
    require_state,
    state_arrays,
    state_index_paths,
    str_to_path,
    tensor_name,
)
from meristax.core.tags import Tagger, canonical_tags_for_path, resolve_tagger
from meristax.registry import get_model_cls, registered_key

__all__ = [
    "DEFAULT_MAX_SHARD_BYTES",
    "CheckpointInfo",
    "CheckpointLimits",
    "Placement",
    "VerifyMode",
    "from_pretrained",
    "from_pretrained_with_state",
    "inspect_checkpoint",
    "load_weights",
    "push_to_hub",
    "save_model",
]

type Placement = jax.Device | jax.sharding.Sharding

_FORMAT = "meristax.checkpoint"
_STATE_FORMAT = "meristax.state"
_FORMAT_VERSION = 1
_CONFIG = _hub.CHECKPOINT_CONFIG
_WEIGHTS_STEM = _hub.CHECKPOINT_TENSORS
_WEIGHTS = f"{_WEIGHTS_STEM}.safetensors"
_INDEX = _hub.CHECKPOINT_INDEX
_STATE = _hub.CHECKPOINT_STATE

# Every config.json field and the JSON types it may hold.
_CONFIG_FIELDS: dict[str, tuple[type, ...]] = {
    "format": (str,),
    "format_version": (int,),
    "architecture": (str, NoneType),
    "modality": (str, NoneType),
    "variant": (str, NoneType),
    "has_state": (bool,),
    "model_config": (dict,),
    "input_spec": (dict,),
    "provenance": (dict,),
    "meristax_version": (str,),
    "jax_version": (str,),
    "equinox_version": (str,),
}


@dataclass(frozen=True)
class CheckpointInfo:
    """What a checkpoint's ``config.json`` and ``safetensors`` headers record.

    ``total_weight_bytes`` is the on-disk size of its weight and state files.
    """

    path: Path
    architecture: str | None
    modality: str | None
    variant: str | None
    model_config: dict[str, Any]
    input_spec: dict[str, Any]
    provenance: dict[str, Any]
    has_state: bool
    model_signature: str
    meristax_version: str
    weight_files: tuple[str, ...]
    total_weight_bytes: int
    quantization: dict[str, Any] | None = None


def save_model(
    path: str | os.PathLike[str],
    model: eqx.Module,
    model_config: dict[str, Any],
    *,
    state: eqx.nn.State | None = None,
    variant: str | None = None,
    provenance: dict[str, Any] | None = None,
    input_spec: dict[str, Any] | None = None,
    max_shard_bytes: int = DEFAULT_MAX_SHARD_BYTES,
) -> Path:
    """Save *model* as a checkpoint directory at *path*, replacing it atomically.

    Every array leaf is stored in its own dtype under its path name. Static
    fields, computed tables and non-array leaves (functions, Python scalars
    such as ``eqx.nn.Dropout.p``) are configuration the constructor rebuilds
    and are not stored. Repeated saves of the same model and metadata are
    byte-identical.

    Args:
        path: The checkpoint directory to write. It must not exist, be empty,
            or hold only the files of an earlier checkpoint, which are
            replaced; other files are never deleted.
        model: The model to save.
        model_config: JSON constructor arguments that rebuild *model* from its
            registered architecture, used by :func:`from_pretrained`.
        state: The ``eqx.nn.State`` of a stateful model, required when *model*
            holds ``eqx.nn.StateIndex`` leaves. Pass ``state.substate(model)``
            when saving part of a larger stateful model.
        variant: The variant name the checkpoint holds, if any.
        provenance: JSON description of where the weights come from.
        input_spec: JSON description of the inputs the model expects.
        max_shard_bytes: Weights larger than this are split across
            ``model-0000i-of-0000N.safetensors`` shards with an index.

    Returns:
        *path* as a ``Path``.

    Raises:
        TypeError: If a model or state leaf has a dtype ``safetensors`` cannot
            store, such as a complex one.
        ValueError: If *path* holds other files, metadata is not JSON, two
            leaves share one array, a leaf is abstract (an
            ``eqx.filter_eval_shape`` template), or *state* is missing for, or
            does not match, *model*'s ``StateIndex`` leaves.
    """

    path = Path(path)
    require_replaceable(
        path, _hub.CHECKPOINT_FILE.fullmatch, artifact="Meristax checkpoint"
    )
    state_paths = state_index_paths(model)
    if state_paths and state is None:
        raise ValueError(
            "The model holds eqx.nn.StateIndex leaves; pass its state= so the "
            "checkpoint keeps it."
        )
    if state is not None and not state_paths:
        raise ValueError("The model holds no eqx.nn.StateIndex leaves; omit state=.")
    quantized = has_quantized_nodes(model)
    if quantized:
        _validate_quantized_model_for_save(model)
    tensors = named_arrays(model)
    state_tensors = None if state is None else state_arrays(state_paths, state)
    _require_concrete_unaliased(tensors | (state_tensors or {}))
    if quantized:
        wire_tensors, quant_config = _prepare_quantized_save(model, tensors)
    else:
        wire_tensors, quant_config = tensors, None
    _require_storable_dtypes(wire_tensors | (state_tensors or {}))
    key = registered_key(type(model))
    architecture, modality = key if key is not None else (None, None)
    config_payload: dict[str, Any] = {
        "format": _FORMAT,
        "format_version": _FORMAT_VERSION,
        "architecture": architecture,
        "modality": modality,
        "variant": variant,
        "has_state": state_tensors is not None,
        "model_config": model_config,
        "input_spec": input_spec or {},
        "provenance": provenance or {},
        "meristax_version": __version__,
        "jax_version": jax.__version__,
        "equinox_version": eqx.__version__,
    }
    if quant_config is not None:
        config_payload["quantization"] = quant_config
    config_bytes = canonical_json(config_payload, label="Checkpoint config")
    config_sha256 = hashlib.sha256(config_bytes).hexdigest()
    metadata = _weights_metadata(wire_tensors, config_sha256, architecture)
    shards = plan_shards(wire_tensors, max_shard_bytes)
    names = _hub.tensor_file_names(_WEIGHTS_STEM, len(shards))
    sharded = len(shards) > 1

    with atomic_directory(path) as staging:
        (staging / _CONFIG).write_bytes(config_bytes)
        for number, (name, shard) in enumerate(zip(names, shards, strict=True), 1):
            numbering = _shard_numbering(number, len(shards)) if sharded else {}
            write_safetensors(staging / name, shard, metadata | numbering)
        if sharded:
            index_payload = {
                "metadata": {"total_size": tensor_bytes(wire_tensors)},
                "weight_map": {
                    tensor: name
                    for name, shard in zip(names, shards, strict=True)
                    for tensor in shard
                },
            }
            (staging / _INDEX).write_bytes(
                canonical_json(index_payload, label="Weight index")
            )
        if state_tensors is not None:
            write_safetensors(
                staging / _STATE,
                state_tensors,
                _state_metadata(state_tensors, config_sha256),
            )
    logger.info(f"Saved checkpoint to {path}.")
    return path


@overload
def load_weights[M: eqx.Module](
    model: M,
    source: str | os.PathLike[str] | None = None,
    *,
    path: str | os.PathLike[str] | None = None,
    subfolder: str | None = None,
    revision: str | None = None,
    state: None = None,
    inference_mode: bool = True,
    dtype: DTypeLike | None = None,
    device: Placement | None = None,
    strict: bool = True,
    ignore_mismatched_head: bool = False,
    ignore_state: bool = False,
    verify: VerifyMode | None = None,
    expected_sha256: Mapping[str, str] | str | None = None,
    expected_model_config: dict[str, Any] | None = None,
    limits: CheckpointLimits | None = None,
) -> M: ...


@overload
def load_weights[M: eqx.Module](
    model: M,
    source: str | os.PathLike[str] | None = None,
    *,
    path: str | os.PathLike[str] | None = None,
    subfolder: str | None = None,
    revision: str | None = None,
    state: eqx.nn.State,
    inference_mode: bool = True,
    dtype: DTypeLike | None = None,
    device: Placement | None = None,
    strict: bool = True,
    ignore_mismatched_head: bool = False,
    ignore_state: bool = False,
    verify: VerifyMode | None = None,
    expected_sha256: Mapping[str, str] | str | None = None,
    expected_model_config: dict[str, Any] | None = None,
    limits: CheckpointLimits | None = None,
) -> tuple[M, eqx.nn.State]: ...


def load_weights[M: eqx.Module](
    model: M,
    source: str | os.PathLike[str] | None = None,
    *,
    path: str | os.PathLike[str] | None = None,
    subfolder: str | None = None,
    revision: str | None = None,
    state: eqx.nn.State | None = None,
    inference_mode: bool = True,
    dtype: DTypeLike | None = None,
    device: Placement | None = None,
    strict: bool = True,
    ignore_mismatched_head: bool = False,
    ignore_state: bool = False,
    verify: VerifyMode | None = None,
    expected_sha256: Mapping[str, str] | str | None = None,
    expected_model_config: dict[str, Any] | None = None,
    limits: CheckpointLimits | None = None,
) -> M | tuple[M, eqx.nn.State]:
    """Load a checkpoint's weights into *model* and return the loaded model.

    *model* is a template whose leaves are matched to stored tensors by
    name. It may be a built model or, to allocate nothing but the loaded
    weights, ``eqx.filter_eval_shape(ModelClass, ..., key=key)``. Tensors are
    streamed one at a time from each file to *device*.

    Args:
        model: The template to load into.
        source: A published variant (``"dinov2_vits14_reg"``), a Hub
            repository (``"org/name"``), or an existing local directory.
        path: A local checkpoint directory; never reaches the network. Pass
            exactly one of *source* and *path*.
        subfolder: The component directory of a multi-component checkpoint.
        revision: A Hub branch, tag or commit. Published variants default to
            the commit pinned for this release.
        state: The ``eqx.nn.State`` template of a stateful model, such as the
            one ``eqx.nn.make_with_state`` returns; the result then also holds
            the loaded state, bound to *model*'s ``StateIndex`` leaves.
        inference_mode: Return the model in inference mode (dropout off).
        dtype: Cast floating leaves to this dtype on *device*. Integer and
            boolean leaves keep their stored dtype. ``None`` keeps every
            stored dtype.
        device: Device or sharding to place every leaf on, else JAX's default.
        strict: Require the checkpoint and *model* to have exactly the same
            tensors. ``False`` skips tensors missing on either side, logging
            them; shapes of tensors on both sides must still match.
        ignore_mismatched_head: Keep *model*'s own values for head leaves
            (tagged ``"head"``) that the checkpoint lacks or stores with
            another shape, such as a classifier resized with
            ``num_classes=10``. Other mismatches still raise.
        ignore_state: Load the weights of a stateful checkpoint without its
            state.
        verify: How cached Hub files are re-checked on load: ``"strict"``
            hashes every byte loaded, ``"fast"`` trusts the size and mtime
            recorded when the file was verified, and ``"auto"`` (default) is
            ``"strict"`` up to 1 GiB of weights. ``None`` reads the
            ``MERISTAX_VERIFY`` environment variable. Downloads are always
            hashed in full; local files are checked against
            *expected_sha256* only.
        expected_sha256: Trusted SHA-256 of checkpoint files, keyed by file
            name; a string is that of ``model.safetensors``. Each named file
            is hashed as it is read.
        expected_model_config: Require the recorded ``model_config`` to equal
            this JSON object.
        limits: Resource limits checked before any tensor is allocated.

    Returns:
        The loaded model, or ``(model, state)`` when *state* is given.

    Raises:
        ValueError: If an option is invalid (checked before anything is
            downloaded), or the checkpoint is malformed, exceeds *limits*,
            fails a digest, or does not match *model* or *state*.
        TypeError: If *state* is not an ``eqx.nn.State`` (checked before
            anything is downloaded).
        FileNotFoundError: If a local checkpoint does not exist.
    """

    options = _LoadOptions.of(
        verify=verify,
        limits=limits,
        dtype=dtype,
        device=device,
        strict=strict,
        ignore_mismatched_head=ignore_mismatched_head,
        inference_mode=inference_mode,
    )
    expected_config = _canonical_model_config(expected_model_config)
    if state is not None:
        require_state(state)
    checkpoint = _open_source(
        _resolve(source, path=path, subfolder=subfolder, revision=revision),
        options,
        expected_sha256=expected_sha256,
    )
    _require_model_config(checkpoint, expected_config)
    loaded, loaded_state = _restore(
        checkpoint,
        model,
        state,
        options,
        initialize=None,
        ignore_state=ignore_state,
    )
    if state is None:
        return loaded
    assert loaded_state is not None
    return loaded, loaded_state


def from_pretrained(
    source: str | os.PathLike[str],
    *,
    subfolder: str | None = None,
    revision: str | None = None,
    inference_mode: bool = True,
    dtype: DTypeLike | None = None,
    device: Placement | None = None,
    strict: bool = True,
    ignore_mismatched_head: bool = False,
    key: PRNGKeyArray | None = None,
    verify: VerifyMode | None = None,
    limits: CheckpointLimits | None = None,
    **config_overrides: Any,
) -> eqx.Module:
    """Build the model a checkpoint describes and load its weights.

    The class comes from the registered ``architecture`` in ``config.json``
    and its arguments from ``model_config``, updated by *config_overrides*.
    The model is traced with ``eqx.filter_eval_shape``, so only the loaded
    weights are ever allocated.

    Args:
        source: A published variant, a Hub repository (``"org/name"``), or a
            local checkpoint directory.
        key: PRNG key of the constructor, which initializes the leaves the
            checkpoint does not provide. Defaults to ``PRNGKey(42)``.
        **config_overrides: Constructor arguments replacing recorded ones,
            such as ``num_classes=10`` with ``ignore_mismatched_head=True``.

    The other arguments are those of :func:`load_weights`.

    Raises:
        ValueError: If the checkpoint stores state (use
            :func:`from_pretrained_with_state`), records no registered
            architecture, or does not load (see :func:`load_weights`).
    """

    options = _LoadOptions.of(
        verify=verify,
        limits=limits,
        dtype=dtype,
        device=device,
        strict=strict,
        ignore_mismatched_head=ignore_mismatched_head,
        inference_mode=inference_mode,
    )
    model, _ = _from_pretrained(
        source,
        options,
        with_state=False,
        subfolder=subfolder,
        revision=revision,
        key=key,
        config_overrides=config_overrides,
    )
    return model


def from_pretrained_with_state(
    source: str | os.PathLike[str],
    *,
    subfolder: str | None = None,
    revision: str | None = None,
    inference_mode: bool = True,
    dtype: DTypeLike | None = None,
    device: Placement | None = None,
    strict: bool = True,
    ignore_mismatched_head: bool = False,
    key: PRNGKeyArray | None = None,
    verify: VerifyMode | None = None,
    limits: CheckpointLimits | None = None,
    **config_overrides: Any,
) -> tuple[eqx.Module, eqx.nn.State]:
    """Build a stateful model as :func:`from_pretrained` does, with its state.

    The model is traced through ``eqx.nn.make_with_state``, and the loaded
    state is bound to its ``StateIndex`` leaves.

    Raises:
        ValueError: If the checkpoint stores no state (use
            :func:`from_pretrained`), or as :func:`from_pretrained`.
    """

    options = _LoadOptions.of(
        verify=verify,
        limits=limits,
        dtype=dtype,
        device=device,
        strict=strict,
        ignore_mismatched_head=ignore_mismatched_head,
        inference_mode=inference_mode,
    )
    model, state = _from_pretrained(
        source,
        options,
        with_state=True,
        subfolder=subfolder,
        revision=revision,
        key=key,
        config_overrides=config_overrides,
    )
    assert state is not None
    return model, state


def inspect_checkpoint(
    path: str | os.PathLike[str],
    *,
    model: eqx.Module | None = None,
    state: eqx.nn.State | None = None,
    expected_model_config: dict[str, Any] | None = None,
    limits: CheckpointLimits | None = None,
) -> CheckpointInfo:
    """Validate a local checkpoint without reading its tensor payloads.

    ``config.json``, the weight index and every ``safetensors`` header are
    checked against each other and against *limits*. With *model* (and
    *state*), their tensors must match the checkpoint's exactly, as for a
    strict :func:`load_weights`.

    Raises:
        ValueError: If the checkpoint is malformed or does not match.
        TypeError: If *state* is not an ``eqx.nn.State``.
        FileNotFoundError: If *path* does not exist.
    """

    expected_config = _canonical_model_config(expected_model_config)
    if state is not None:
        if model is None:
            raise ValueError("Pass the model that state= belongs to as model=.")
        require_state(state)
    directory = _hub.local_source(Path(path))
    resolved_limits = resolve_limits(limits)
    checkpoint = _open(directory, str(directory), {}, resolved_limits)
    _require_model_config(checkpoint, expected_config)
    if model is not None:
        _check_architecture(checkpoint, model)
        _match_model_template(
            checkpoint,
            model,
            strict=True,
            ignore_mismatched_head=False,
            limits=resolved_limits,
        )
        if state is not None:
            _match_state(checkpoint, model, state)
    return CheckpointInfo(
        path=Path(path),
        architecture=checkpoint.config["architecture"],
        modality=checkpoint.config["modality"],
        variant=checkpoint.config["variant"],
        model_config=checkpoint.config["model_config"],
        input_spec=checkpoint.config["input_spec"],
        provenance=checkpoint.config["provenance"],
        has_state=checkpoint.config["has_state"],
        model_signature=_signature(checkpoint.tensors),
        meristax_version=checkpoint.config["meristax_version"],
        weight_files=tuple(checkpoint.headers),
        total_weight_bytes=_file_bytes(
            directory,
            [
                *checkpoint.headers,
                *([_STATE] if checkpoint.config["has_state"] else []),
            ],
        ),
        quantization=checkpoint.config.get("quantization"),
    )


def _file_bytes(directory: Path, names: Iterable[str]) -> int:
    """The on-disk size of the *names* files of *directory*.

    This is the ``total_weight_bytes`` of :class:`CheckpointInfo` and of the
    release manifest, which chooses the ``verify="auto"`` mode.
    """

    return sum((directory / name).stat().st_size for name in names)


def push_to_hub(
    repo_id: str,
    model: eqx.Module,
    model_config: dict[str, Any],
    *,
    state: eqx.nn.State | None = None,
    variant: str | None = None,
    provenance: dict[str, Any] | None = None,
    input_spec: dict[str, Any] | None = None,
    max_shard_bytes: int = DEFAULT_MAX_SHARD_BYTES,
    subfolder: str | None = None,
    private: bool | None = None,
    token: str | None = None,
    commit_message: str = "Upload Meristax checkpoint",
    card_metadata: dict[str, Any] | None = None,
) -> str:
    """Save *model* with :func:`save_model` and upload it in one Hub commit.

    The repository is created when missing. The checkpoint is staged in a
    temporary directory first; set ``TMPDIR`` to a disk-backed directory when
    the default one is in memory and the model is large.

    Args:
        repo_id: The Hub model repository, ``"org/name"``.
        model, model_config, state, variant, provenance, input_spec,
            max_shard_bytes: What :func:`save_model` writes.
        subfolder: Upload into this component directory of a
            multi-component repository instead of the root.
        private: Visibility of a repository this call creates; ``None``
            uses the Hub's default. An existing repository keeps its own.
        token: Hugging Face token; ``None`` uses the logged-in user or
            ``HF_TOKEN``.
        commit_message: The message of the upload commit.
        card_metadata: Front matter of the ``README.md`` a root upload writes
            (``license``, ``base_model``, ``pipeline_tag``, ``tags``, ...).
            The card always sets ``library_name: meristax`` and starts its
            tags with ``jax``, ``equinox``, ``meristax`` and the modality.

    Returns:
        The commit SHA, which pins this upload as ``revision=``.

    Raises:
        ValueError: If both *subfolder* and *card_metadata* are given, since
            a subfolder upload writes no card, or as :func:`save_model`.
    """

    _hub.require_root_card(subfolder, card_metadata=card_metadata)
    with tempfile.TemporaryDirectory(prefix="meristax-push-") as staging:
        directory = save_model(
            Path(staging) / "checkpoint",
            model,
            model_config,
            state=state,
            variant=variant,
            provenance=provenance,
            input_spec=input_spec,
            max_shard_bytes=max_shard_bytes,
        )
        files: dict[str, Path | bytes] = {
            file.name: file for file in directory.iterdir()
        }
        if subfolder is None:
            config = json.loads((directory / _CONFIG).read_bytes())
            files["README.md"] = _hub.render_model_card(
                repo_id, config, card_metadata
            ).encode()
        return _hub.push_artifact_to_hub(
            repo_id,
            files,
            kind="checkpoint",
            subfolder=subfolder,
            private=private,
            token=token,
            commit_message=commit_message,
        )


@dataclass(frozen=True)
class _Checkpoint:
    """A checkpoint whose config, index and headers have been validated.

    ``tensors`` holds the entries of every weight file, by tensor name.
    """

    directory: Path
    label: str
    config: dict[str, Any]
    headers: dict[str, SafetensorsHeader]
    tensors: dict[str, TensorEntry]
    state_header: SafetensorsHeader | None
    digests: Mapping[str, str]
    quant_manifest: Any | None = None

    def read(
        self,
        file: str,
        header: SafetensorsHeader,
        names: Collection[str],
        placement: _Placement,
    ) -> dict[str, jax.Array]:
        """Place the tensors *names* of *file*, hashing the file if its digest is trusted.

        Tensors are read one at a time through one handle, so the bytes hashed
        are the bytes placed. On CPU the placed arrays adopt the buffers read,
        so memory holds at most one tensor besides them; an accelerator may
        keep the host buffers of this file's pending transfers until the file
        is placed, which bounds them by the shard size.
        """

        loaded = read_tensors(
            self.directory / file,
            header,
            placement.put,
            label=f"{self.label}: {file}",
            names=names,
            expected_digest=self.digests.get(file, ""),
        )
        return jax.block_until_ready(loaded)


@dataclass(frozen=True)
class _Placement:
    """Where and at what floating dtype loaded leaves are placed."""

    dtype: DTypeLike | None
    device: Placement | None
    codecs: Mapping[str, _QuantChildCodec] = field(default_factory=dict)
    skip_dtype_cast: frozenset[str] = frozenset()

    @classmethod
    def of(cls, dtype: DTypeLike | None, device: Placement | None) -> _Placement:
        if dtype is not None and not jnp.issubdtype(dtype, jnp.floating):
            raise ValueError(
                f"dtype must be a floating dtype, got {dtype!r}; integer and "
                "boolean leaves always keep their stored dtype."
            )
        return cls(dtype, device)

    def with_quantization(
        self,
        codecs: Mapping[str, _QuantChildCodec],
        skip_dtype_cast: frozenset[str],
    ) -> _Placement:
        return _Placement(self.dtype, self.device, codecs, skip_dtype_cast)

    def put(self, name: str, array: np.ndarray | jax.Array) -> jax.Array:
        codec = self.codecs.get(name)
        if codec is not None and isinstance(array, np.ndarray):
            array = _decode_quant_host(name, array, codec)
        # Arrays read from files are owned by the loader alone, so the device
        # may keep them instead of copying.
        placed = jax.device_put(array, self.device, may_alias=True)
        if (
            self.dtype is not None
            and name not in self.skip_dtype_cast
            and jnp.issubdtype(placed.dtype, jnp.floating)
        ):
            placed = placed.astype(self.dtype)
        return placed


@dataclass(frozen=True)
class _LoadOptions:
    """The options of one load, checked before anything is resolved or fetched."""

    verify: VerifyMode
    limits: CheckpointLimits
    placement: _Placement
    strict: bool
    ignore_mismatched_head: bool
    inference_mode: bool

    @classmethod
    def of(
        cls,
        *,
        verify: VerifyMode | None,
        limits: CheckpointLimits | None,
        dtype: DTypeLike | None,
        device: Placement | None,
        strict: bool,
        ignore_mismatched_head: bool,
        inference_mode: bool,
    ) -> _LoadOptions:
        return cls(
            verify=_hub.resolve_verify_mode(verify),
            limits=resolve_limits(limits),
            placement=_Placement.of(dtype, device),
            strict=strict,
            ignore_mismatched_head=ignore_mismatched_head,
            inference_mode=inference_mode,
        )


def _resolve(
    source: str | os.PathLike[str] | None,
    *,
    path: str | os.PathLike[str] | None,
    subfolder: str | None,
    revision: str | None,
) -> Path | HubSource:
    if (source is None) == (path is None):
        raise ValueError(
            "Pass exactly one of source (a published variant, Hub repository or "
            "local path) and path= (a local checkpoint directory)."
        )
    if path is not None:
        return _hub.local_source(Path(path), subfolder=subfolder, revision=revision)
    assert source is not None
    return _hub.resolve_source(source, subfolder=subfolder, revision=revision)


def _open_source(
    resolved: Path | HubSource,
    options: _LoadOptions,
    *,
    expected_sha256: Mapping[str, str] | str | None,
) -> _Checkpoint:
    """Fetch and validate a checkpoint, choosing which files to hash as read."""

    expected = _expected_digests(expected_sha256)
    if isinstance(resolved, Path):
        checkpoint = _open(resolved, str(resolved), expected, options.limits)
    else:
        fetched = _hub.fetch_checkpoint(resolved, options.limits)
        weight_bytes = _file_bytes(
            fetched.directory,
            (name for name in fetched.digests if name.endswith(".safetensors")),
        )
        rehash = _hub.hashes_on_load(options.verify, weight_bytes)
        # JSON files are read whole, so checking them costs nothing. Tensor
        # files were checked against their cache record, or hashed in full if
        # this fetch downloaded or re-verified them.
        hashed = {
            name: digest
            for name, digest in fetched.digests.items()
            if not name.endswith(".safetensors")
            or (rehash and name not in fetched.hashed)
        }
        checkpoint = _open(
            fetched.directory,
            _hub.describe(resolved),
            hashed | expected,
            options.limits,
        )
    unknown = expected.keys() - {_CONFIG, _INDEX, _STATE, *checkpoint.headers}
    if unknown:
        raise ValueError(
            f"expected_sha256 names files {checkpoint.label} does not have: "
            f"{', '.join(sorted(unknown))}. Its weights are in "
            f"{', '.join(checkpoint.headers)}."
        )
    return checkpoint


def _expected_digests(
    expected_sha256: Mapping[str, str] | str | None,
) -> dict[str, str]:
    if expected_sha256 is None:
        return {}
    if isinstance(expected_sha256, str):
        expected_sha256 = {_WEIGHTS: expected_sha256}
    return {
        name: validate_sha256(digest, label=f"expected_sha256[{name!r}]")
        for name, digest in expected_sha256.items()
    }


def _open(
    directory: Path, label: str, digests: Mapping[str, str], limits: CheckpointLimits
) -> _Checkpoint:
    if directory.is_file():
        raise FileNotFoundError(
            f"{label} is a file. Meristax {__version__} reads the checkpoint "
            "directories save_model writes, and no longer reads the .tar.lz4 "
            "archives of earlier versions; load the published variant by name "
            "or save the model again with this version."
        )
    if not (directory / _CONFIG).is_file():
        raise FileNotFoundError(
            f"{label} is not a Meristax checkpoint directory: it has no {_CONFIG}."
        )
    config_bytes = read_verified(
        directory / _CONFIG,
        digests.get(_CONFIG),
        max_bytes=limits.max_metadata_bytes,
        label=f"{label}: {_CONFIG}",
    )
    config, quant_manifest = _parse_config(config_bytes, label=label)
    config_sha256 = hashlib.sha256(config_bytes).hexdigest()

    files, weight_map = _weight_files(directory, digests, limits, label)
    headers = {
        file: read_safetensors_header(
            directory / file, limits, label=f"{label}: {file}"
        )
        for file in files
    }
    tensors = _check_weight_headers(
        headers, weight_map, config, config_sha256, limits, label
    )
    if quant_manifest is not None:
        _validate_quantization_headers(quant_manifest, tensors, limits, label=label)

    state_path = directory / _STATE
    if config["has_state"] != state_path.is_file():
        raise ValueError(
            f"{label} has_state is {str(config['has_state']).lower()} in {_CONFIG}, "
            f"but {_STATE} is {'missing' if config['has_state'] else 'present'}."
        )
    state_header = None
    if config["has_state"]:
        state_header = read_safetensors_header(
            state_path, limits, label=f"{label}: {_STATE}"
        )
        _check_file_metadata(
            state_header,
            _state_metadata(state_header.tensors, config_sha256),
            label=f"{label}: {_STATE}",
        )
    return _Checkpoint(
        directory,
        label,
        config,
        headers,
        tensors,
        state_header,
        digests,
        quant_manifest,
    )


def _weight_files(
    directory: Path, digests: Mapping[str, str], limits: CheckpointLimits, label: str
) -> tuple[list[str], dict[str, str] | None]:
    """Return the weight files in shard order and, if sharded, the weight map."""

    single = (directory / _WEIGHTS).exists()
    sharded = (directory / _INDEX).exists()
    if single == sharded:
        raise ValueError(
            f"{label} must hold exactly one of {_WEIGHTS} and {_INDEX}; it holds "
            f"{'both' if single else 'neither'}."
        )
    if single:
        return [_WEIGHTS], None
    index_label = f"{label}: {_INDEX}"
    index = parse_json_object(
        read_verified(
            directory / _INDEX,
            digests.get(_INDEX),
            max_bytes=limits.max_metadata_bytes,
            label=index_label,
        ),
        label=index_label,
    )
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not all(
        isinstance(file, str) for file in weight_map.values()
    ):
        raise ValueError(f"{label}: {_INDEX} needs a weight_map of tensor to file.")
    count = len(set(weight_map.values()))
    if count > limits.max_shard_count:
        raise limit_error(
            f"{label} shard count", "max_shard_count", count, limits.max_shard_count
        )
    files = [_hub.shard_name(_WEIGHTS_STEM, index, count) for index in range(count)]
    if set(weight_map.values()) != set(files):
        raise ValueError(
            f"{label}: {_INDEX} must name shards {files[0]} to {files[-1]}, got "
            f"{preview(set(weight_map.values()))}."
        )
    return files, weight_map


def _check_weight_headers(
    headers: Mapping[str, SafetensorsHeader],
    weight_map: Mapping[str, str] | None,
    config: Mapping[str, Any],
    config_sha256: str,
    limits: CheckpointLimits,
    label: str,
) -> dict[str, TensorEntry]:
    """Check that the weight files belong together and to *config*.

    Returns:
        The entries of every weight file, by tensor name.
    """

    tensors: dict[str, TensorEntry] = {}
    for file, header in headers.items():
        duplicates = header.tensors.keys() & tensors.keys()
        if duplicates:
            raise ValueError(
                f"{label} stores {preview(duplicates)} in more than one file."
            )
        tensors |= header.tensors
        if weight_map is not None:
            listed = {name for name, target in weight_map.items() if target == file}
            if listed != header.tensors.keys():
                raise ValueError(f"{label}: {file} does not hold what {_INDEX} lists.")
    require_within_limits(tensors.values(), limits, label=label)
    expected = _weights_metadata(tensors, config_sha256, config["architecture"])
    for number, (file, header) in enumerate(headers.items(), 1):
        numbering = (
            _shard_numbering(number, len(headers)) if weight_map is not None else {}
        )
        _check_file_metadata(header, expected | numbering, label=f"{label}: {file}")
    return tensors


def _weights_metadata(
    tensors: Mapping[str, Any], config_sha256: str, architecture: str | None
) -> dict[str, str]:
    """The ``__metadata__`` of every weight file, before shard numbering."""

    return {
        "format": _FORMAT,
        "format_version": str(_FORMAT_VERSION),
        "model_signature": _signature(tensors),
        "config_sha256": config_sha256,
    } | ({"architecture": architecture} if architecture else {})


def _shard_numbering(number: int, count: int) -> dict[str, str]:
    """The ``__metadata__`` naming a file shard *number* (from 1) of *count*."""

    return {"shard_index": str(number), "shard_count": str(count)}


def _state_metadata(tensors: Mapping[str, Any], config_sha256: str) -> dict[str, str]:
    """The ``__metadata__`` of ``state.safetensors``."""

    return {
        "format": _STATE_FORMAT,
        "format_version": str(_FORMAT_VERSION),
        "state_signature": _signature(tensors),
        "config_sha256": config_sha256,
    }


def _check_file_metadata(
    header: SafetensorsHeader, expected: Mapping[str, str], *, label: str
) -> None:
    for name, value in expected.items():
        recorded = header.metadata.get(name)
        if recorded != value:
            reason = (
                "was saved with another config.json"
                if name == "config_sha256"
                else f"records {name} {recorded!r}, expected {value!r}"
            )
            raise ValueError(f"{label} {reason}; its files do not belong together.")


def _from_pretrained(
    source: str | os.PathLike[str],
    options: _LoadOptions,
    *,
    with_state: bool,
    subfolder: str | None,
    revision: str | None,
    key: PRNGKeyArray | None,
    config_overrides: Mapping[str, Any],
) -> tuple[eqx.Module, eqx.nn.State | None]:
    checkpoint = _open_source(
        _hub.resolve_source(source, subfolder=subfolder, revision=revision),
        options,
        expected_sha256=None,
    )
    config = checkpoint.config
    if config["has_state"] != with_state:
        use = "from_pretrained_with_state" if config["has_state"] else "from_pretrained"
        raise ValueError(
            f"{checkpoint.label} {'stores' if config['has_state'] else 'has no'} "
            f"eqx.nn.State; load it with meristax.{use}."
        )
    if config["architecture"] is None:
        raise ValueError(
            f"{checkpoint.label} records no registered architecture, so its model "
            "cannot be rebuilt from config.json. Build the model and load into it "
            "with meristax.serialization.load_weights, or register its class with "
            "meristax.registry.register_model before saving."
        )
    model_cls = get_model_cls(config["architecture"], config["modality"])
    make = partial(
        model_cls,
        **(config["model_config"] | dict(config_overrides)),
        key=jr.PRNGKey(DEFAULT_SEED) if key is None else key,
    )
    return _restore_built(checkpoint, make, options, with_state=with_state)


def _load_built_components(
    components: Sequence[tuple[Callable[[], eqx.Module], str]],
    *,
    revision: str | None,
    verify: VerifyMode | None,
    limits: CheckpointLimits | None,
    inference_mode: bool,
    dtype: DTypeLike | None,
    device: Placement | None,
    ignore_mismatched_head: bool,
) -> tuple[eqx.Module, ...]:
    """Load one or more published component checkpoints with cumulative limit checks.

    Every component's headers are opened and validated against cumulative
    ``CheckpointLimits`` (``max_shard_count``, ``max_tensor_count``, and
    ``max_total_array_bytes``) before any device array is allocated.
    """
    if not components:
        raise ValueError("components must contain at least one (make, variant) pair.")
    options = _LoadOptions.of(
        verify=verify,
        limits=limits,
        dtype=dtype,
        device=device,
        strict=True,
        ignore_mismatched_head=ignore_mismatched_head,
        inference_mode=inference_mode,
    )
    checkpoints = [
        _open_source(
            _hub.pinned_source(variant, revision), options, expected_sha256=None
        )
        for _, variant in components
    ]
    if len(checkpoints) > 1:
        total_shards = sum(len(checkpoint.headers) for checkpoint in checkpoints)
        if total_shards > options.limits.max_shard_count:
            raise limit_error(
                "Composite checkpoint",
                "max_shard_count",
                total_shards,
                options.limits.max_shard_count,
            )
        require_within_limits(
            [
                entry
                for checkpoint in checkpoints
                for entry in checkpoint.tensors.values()
            ],
            options.limits,
            label="Composite checkpoint",
        )
    return tuple(
        _restore_built(checkpoint, make, options, with_state=False)[0]
        for checkpoint, (make, _) in zip(checkpoints, components, strict=True)
    )


def _load_built[M: eqx.Module](
    make: Callable[[], M],
    variant: str,
    *,
    revision: str | None,
    verify: VerifyMode | None,
    limits: CheckpointLimits | None,
    inference_mode: bool,
    dtype: DTypeLike | None,
    device: Placement | None,
    ignore_mismatched_head: bool,
) -> M:
    """Load the published *variant* into the model *make* builds, tracing
    rather than running it.

    The weights always come from the manifest's pinned files (or the
    variant's repository at *revision*), never from a local path. Leaves the
    checkpoint does not provide are computed by running only the parts of
    *make* that produce them.
    """

    return cast(
        M,
        _load_built_components(
            ((make, variant),),
            revision=revision,
            verify=verify,
            limits=limits,
            inference_mode=inference_mode,
            dtype=dtype,
            device=device,
            ignore_mismatched_head=ignore_mismatched_head,
        )[0],
    )


def _restore_built(
    checkpoint: _Checkpoint,
    make: Callable[[], Any],
    options: _LoadOptions,
    *,
    with_state: bool,
) -> tuple[Any, eqx.nn.State | None]:
    build = eqx.nn.make_with_state(make) if with_state else make
    template = eqx.filter_eval_shape(build)
    model, state = template if with_state else (template, None)
    return _restore(
        checkpoint,
        model,
        state,
        options,
        initialize=(lambda: build()[0]) if with_state else build,
        ignore_state=False,
    )


def _restore(
    checkpoint: _Checkpoint,
    template: Any,
    state: eqx.nn.State | None,
    options: _LoadOptions,
    *,
    initialize: Callable[[], Any] | None,
    ignore_state: bool,
) -> tuple[Any, eqx.nn.State | None]:
    """Load *checkpoint* into *template* and, when given, *state*.

    Both are matched against the checkpoint before any tensor is read.
    """

    if checkpoint.config["has_state"] and state is None and not ignore_state:
        raise ValueError(
            f"{checkpoint.label} stores eqx.nn.State; pass state= (the template "
            "eqx.nn.make_with_state returns) or ignore_state=True."
        )
    _check_architecture(checkpoint, template)
    state_paths = None if state is None else _match_state(checkpoint, template, state)
    template, expected, codecs, names_to_load, names_to_keep = _match_model_template(
        checkpoint,
        template,
        strict=options.strict,
        ignore_mismatched_head=options.ignore_mismatched_head,
        limits=options.limits,
    )

    kept_qarray_names = _qarray_leaf_names(template)
    load_placement = (
        options.placement.with_quantization(codecs, kept_qarray_names)
        if codecs or kept_qarray_names
        else options.placement
    )
    keep_placement = (
        options.placement.with_quantization({}, kept_qarray_names)
        if kept_qarray_names
        else options.placement
    )
    values: dict[str, jax.Array] = {}
    for file, header in checkpoint.headers.items():
        names = header.tensors.keys() & names_to_load
        if names:
            values |= checkpoint.read(file, header, names, load_placement)
    values |= _kept_values(expected, names_to_keep, initialize, keep_placement)
    model = jtu.tree_map_with_path(
        lambda key_path, leaf: values.get(tensor_name(key_path), leaf),
        template,
        is_leaf=is_state_index,
    )
    if options.placement.dtype is not None and kept_qarray_names:
        import lignax

        model = lignax.with_compute_dtype(model, options.placement.dtype)
    model = eqx.nn.inference_mode(model, options.inference_mode)
    if state is None or state_paths is None:
        return model, None
    return model, _restore_state(checkpoint, state_paths, state, options.placement)


def _restore_state(
    checkpoint: _Checkpoint,
    paths: Mapping[Any, tuple[Any, ...]],
    state: eqx.nn.State,
    placement: _Placement,
) -> eqx.nn.State:
    """Return a new *state* loaded from the checkpoint, given the key path of
    each ``StateIndex`` by marker (see :func:`_match_state`)."""

    assert checkpoint.state_header is not None
    loaded = checkpoint.read(
        _STATE,
        checkpoint.state_header,
        checkpoint.state_header.tensors.keys(),
        placement,
    )
    return bind_state(paths, state, loaded)


def _match_state(
    checkpoint: _Checkpoint, model: Any, state: eqx.nn.State
) -> dict[Any, tuple[Any, ...]]:
    """Check *state* against the checkpoint's state exactly.

    Returns:
        The key path of each of *model*'s ``StateIndex`` leaves, by marker.
    """

    if checkpoint.state_header is None:
        raise ValueError(f"{checkpoint.label} stores no eqx.nn.State; omit state=.")
    paths = state_index_paths(model)
    _match(
        checkpoint,
        state_arrays(paths, state),
        checkpoint.state_header.tensors,
        strict=True,
        ignore_mismatched_head=False,
        tagger=None,
        what="state",
    )
    return paths


def _match(
    checkpoint: _Checkpoint,
    expected: Mapping[str, Any],
    stored: Mapping[str, TensorEntry],
    *,
    strict: bool,
    ignore_mismatched_head: bool,
    tagger: Tagger | None,
    what: str = "model",
    exact_dtype_names: Collection[str] = (),
    logical_parents: Mapping[str, tuple[str, tuple[Any, ...]]] | None = None,
    forced_mismatches: Collection[str] = (),
) -> tuple[list[str], list[str]]:
    """Match template leaves to stored tensors by name.

    Returns:
        The names to load, and the names whose template values are kept.

    Raises:
        ValueError: Listing every mismatch the options do not allow.
    """

    exact_set = frozenset(exact_dtype_names)
    forced_set = frozenset(forced_mismatches)
    parents = logical_parents or {}
    missing = sorted(expected.keys() - stored.keys())
    unexpected = sorted(stored.keys() - expected.keys())
    mismatched = sorted(
        name
        for name in expected.keys() & stored.keys()
        if name in forced_set
        or not _fits(stored[name], expected[name], exact_dtype=(name in exact_set))
    )
    tag = tagger or canonical_tags_for_path

    def is_head(name: str) -> bool:
        if name in parents:
            parent_path, parent_leaves = parents[name]
            parent_tuple = str_to_path(parent_path)
            if any(
                "head" in tag(parent_tuple, candidate) for candidate in parent_leaves
            ):
                return True
        leaf = expected.get(name)
        if leaf is None:
            entry = stored[name]
            leaf = jax.ShapeDtypeStruct(entry.shape, entry.dtype)
        return "head" in tag(str_to_path(name), leaf)

    def allowed(name: str, *, skippable: bool) -> bool:
        return (ignore_mismatched_head and is_head(name)) or (skippable and not strict)

    problems = {
        f"missing from {checkpoint.label}": [
            name for name in missing if not allowed(name, skippable=True)
        ],
        f"in {checkpoint.label} but not in the {what}": [
            name for name in unexpected if not allowed(name, skippable=True)
        ],
        "stored with another shape or dtype": [
            f"{name} (stored {list(stored[name].shape)} {stored[name].dtype}, "
            f"{what} {list(expected[name].shape)} {jnp.dtype(expected[name].dtype)})"
            for name in mismatched
            if not allowed(name, skippable=False)
        ],
    }
    problems = {kind: names for kind, names in problems.items() if names}
    if problems:
        hints = []
        if any(is_head(name) for name in (*missing, *unexpected, *mismatched)):
            hints.append("pass ignore_mismatched_head=True to keep a resized head")
        if strict and (missing or unexpected):
            hints.append("strict=False skips missing and unexpected tensors")
        raise ValueError(
            f"Checkpoint does not match the {what}: "
            + "; ".join(
                f"{len(names)} {kind}: {preview(names)}"
                for kind, names in problems.items()
            )
            + (f". Hint: {', or '.join(hints)}." if hints else ".")
        )
    kept = [*missing, *mismatched]
    skipped = [*kept, *unexpected]
    if skipped:
        logger.warning(
            f"Skipped {len(skipped)} {what} tensors of {checkpoint.label}; the "
            f"{what} keeps its own values for {preview(kept) or 'none'}, and ignores "
            f"{preview(unexpected) or 'none'}."
        )
    load = sorted(expected.keys() & stored.keys() - set(mismatched))
    return load, kept


def _kept_values(
    expected: Mapping[str, Any],
    names: list[str],
    initialize: Callable[[], Any] | None,
    placement: _Placement,
) -> dict[str, jax.Array]:
    """Place the template's own values of *names*, initializing abstract ones."""

    values = {name: expected[name] for name in names if eqx.is_array(expected[name])}
    abstract = [name for name in names if name not in values]
    if abstract:
        if initialize is None:
            raise ValueError(
                f"The checkpoint has no usable tensor for {preview(abstract)}, and "
                "the model is an abstract template with no values to keep. Load "
                "into a model built with arrays, or use meristax.from_pretrained, "
                "which initializes them."
            )
        values |= _initialize_only(initialize, abstract)
    return {name: placement.put(name, value) for name, value in values.items()}


def _initialize_only(
    initialize: Callable[[], Any], names: list[str]
) -> dict[str, jax.Array]:
    """Run *initialize* under ``jit`` keeping only *names*, so XLA computes no other leaf."""

    @eqx.filter_jit
    def build() -> dict[str, jax.Array]:
        arrays = named_arrays(initialize())
        return {name: arrays[name] for name in names}

    return build()


def _check_architecture(checkpoint: _Checkpoint, model: Any) -> None:
    key = registered_key(type(model))
    recorded = (checkpoint.config["architecture"], checkpoint.config["modality"])
    if recorded != (key if key is not None else (None, None)):
        holds = recorded[0] or "an unregistered model class"
        actual = key[0] if key is not None else f"unregistered {type(model).__name__}"
        raise ValueError(f"{checkpoint.label} holds {holds}, not {actual}.")


def _canonical_model_config(expected: dict[str, Any] | None) -> dict[str, Any] | None:
    """Return *expected* as JSON records it, so tuples compare equal to lists.

    Raises:
        ValueError: If *expected* is not a JSON object.
    """

    if expected is None:
        return None
    return json.loads(canonical_json(expected, label="expected_model_config"))


def _require_model_config(
    checkpoint: _Checkpoint, expected: dict[str, Any] | None
) -> None:
    """Raise naming the top-level keys where the recorded config differs from
    *expected*, a :func:`_canonical_model_config`."""

    if expected is None:
        return
    recorded = checkpoint.config["model_config"]
    differing = sorted(
        key
        for key in recorded.keys() | expected.keys()
        if key not in recorded
        or key not in expected
        or canonical_json(recorded[key], label="model_config")
        != canonical_json(expected[key], label="model_config")
    )
    if differing:
        raise ValueError(
            f"{checkpoint.label} model_config does not match "
            f"expected_model_config at {', '.join(differing)}."
        )


def _require_concrete_unaliased(arrays: Mapping[str, Any]) -> None:
    """Check that each named array is concrete (not abstract) and unaliased."""

    owners: dict[int, str] = {}
    for name, array in arrays.items():
        if isinstance(array, jax.ShapeDtypeStruct):
            raise ValueError(
                f"Leaf {name!r} has a shape but no values: the model is an abstract "
                "template, such as eqx.filter_eval_shape returns. Build the model or "
                "load its weights before saving it."
            )
        if id(array) in owners:
            raise ValueError(
                f"Leaves {owners[id(array)]!r} and {name!r} are the same array, which "
                "would load as two independent copies; store it in one leaf."
            )
        owners[id(array)] = name


def _require_storable_dtypes(arrays: Mapping[str, Any]) -> None:
    """Check that every wire tensor has a dtype ``safetensors`` can store."""

    for name, array in arrays.items():
        require_storable_dtype(array.dtype, label=f"Leaf {name!r}")


def _fits(entry: TensorEntry, leaf: Any, *, exact_dtype: bool = False) -> bool:
    """Whether a stored tensor can fill *leaf*: same shape, and same dtype
    unless both are floating and *exact_dtype* is false."""

    dtype = jnp.dtype(leaf.dtype)
    return entry.shape == tuple(leaf.shape) and (
        entry.dtype == dtype
        or (
            not exact_dtype
            and jnp.issubdtype(entry.dtype, jnp.floating)
            and jnp.issubdtype(dtype, jnp.floating)
        )
    )


def _signature(tensors: Mapping[str, Any]) -> str:
    """Hash the names and shapes of *tensors*, but not their dtypes, so a model
    saved in ``bfloat16`` keeps the signature of its ``float32`` original."""

    payload = json.dumps(
        sorted((name, list(leaf.shape)) for name, leaf in tensors.items()),
        separators=(",", ":"),
    )
    return f"sha256:{hashlib.sha256(payload.encode()).hexdigest()}"


def _parse_config(
    data: bytes | bytearray, *, label: str
) -> tuple[dict[str, Any], Any | None]:
    config = parse_document(
        data,
        format=_FORMAT,
        version=_FORMAT_VERSION,
        fields=_CONFIG_FIELDS,
        optional_fields=("quantization",),
        artifact="Meristax checkpoint",
        label=f"{label}: {_CONFIG}",
    )
    for name, types in _CONFIG_FIELDS.items():
        value = config[name]
        # bool is an int subclass; has_state alone must be a bool.
        if not isinstance(value, types) or (type(value) is bool) != (types == (bool,)):
            raise ValueError(f"{label}: {_CONFIG} field {name!r} has the wrong type.")
    if "quantization" in config:
        manifest = _validate_quantization_config(
            config["quantization"], label=f"{label}: {_CONFIG}"
        )
        return config, manifest
    return config, None


@dataclass(frozen=True)
class _QuantChildCodec:
    """Host codec descriptor for one physical ``QArray`` child tensor."""

    kind: str
    fmt: Any
    pad_last: int = 0


@dataclass(frozen=True)
class _PackedValuesProxy:
    """Host-streamed writer proxy packing sub-byte ``QArray.values`` on demand."""

    array: Any
    fmt: Any
    shape: tuple[int, ...]
    dtype: np.dtype[Any] = field(default_factory=lambda: np.dtype(np.uint8))

    def to_host_array(self) -> np.ndarray:
        import lignax.packing

        raw = _host_array(self.array)
        packed, did_pack, _ = lignax.packing.pack_values_host(raw, self.fmt)
        if not did_pack:
            raise ValueError(
                f"Expected sub-byte packing for format {self.fmt.name!r}, got unpacked array."
            )
        return packed


@dataclass(frozen=True)
class _WidenedZeroPointProxy:
    """Host-streamed writer proxy widening sub-byte ``QArray.zero_point`` to int8/uint8."""

    array: Any
    shape: tuple[int, ...]
    dtype: np.dtype[Any]

    def to_host_array(self) -> np.ndarray:
        raw = _host_array(self.array)
        widened = raw.astype(self.dtype)
        return widened if widened.ndim == 0 else np.ascontiguousarray(widened)


def _zero_point_wire_dtype(fmt: Any) -> np.dtype[Any]:
    import lignax

    if fmt.bits <= 4:
        if not isinstance(fmt, lignax.IntFormat):
            raise ValueError(
                f"Sub-byte zero_point requires IntFormat, got {fmt.name!r}."
            )
        return np.dtype(np.int8 if fmt.signed else np.uint8)
    return np.dtype(jnp.dtype(fmt.native_dtype))


def _aligned_cast(array: np.ndarray, target_dtype: np.dtype[Any]) -> np.ndarray:
    casted = np.asarray(array, dtype=target_dtype)
    orig_shape = casted.shape
    if casted.ndim > 0:
        casted = np.ascontiguousarray(casted)
    nbytes = casted.nbytes
    if nbytes == 0:
        return casted
    padded = np.empty(nbytes + 64, dtype=np.uint8)
    start = -padded.ctypes.data % 64
    window = padded[start : start + nbytes]
    window[:] = casted.view(np.uint8).reshape(-1)
    return window.view(target_dtype).reshape(orig_shape)


def _decode_quant_host(
    name: str, array: np.ndarray, codec: _QuantChildCodec
) -> np.ndarray:
    if codec.kind == "passthrough":
        return array
    import lignax.packing

    if codec.kind == "packed_values":
        return lignax.packing.unpack_values_host(
            packed_values=array,
            fmt=codec.fmt,
            pad_last=codec.pad_last,
            align_bytes=64,
        )
    if codec.kind == "widened_zero_point":
        qmin = int(codec.fmt.qmin)
        qmax = int(codec.fmt.qmax)
        if array.size > 0 and bool(np.any((array < qmin) | (array > qmax))):
            raise ValueError(
                f"Quantized zero_point {name!r} contains values outside "
                f"[{qmin}, {qmax}] for format {codec.fmt.name!r}."
            )
        return _aligned_cast(array, np.dtype(jnp.dtype(codec.fmt.native_dtype)))
    if codec.kind == "validated_codes":
        lignax.packing.validate_codes_host(array, codec.fmt)
        return array
    raise ValueError(f"Unknown quantization host codec {codec.kind!r} for {name!r}.")


def _reject_training_weights(tree: Any, *, context: str) -> None:
    for key_path, leaf in jtu.tree_leaves_with_path(
        tree, is_leaf=lambda x: is_fake_quantized(x) or is_fixed_code_weight(x)
    ):
        if is_fixed_code_weight(leaf):
            raise ValueError(
                f"Call meristax.quantize.freeze_codes(model) before {context}."
            )
        if is_fake_quantized(leaf):
            loc = f" at {tensor_name(key_path)!r}" if key_path else ""
            raise ValueError(
                f"FakeQuantized node{loc} is not supported when {context}; "
                "call lignax.convert(model) first."
            )


def _validate_quantized_model_for_save(model: Any) -> None:
    import lignax
    import lignax.paths

    _reject_training_weights(model, context="saving a checkpoint")
    require_unpacked_qarray(model)
    if has_peft_wrappers(model):
        raise ValueError(
            "Cannot save a quantized model holding PEFT wrappers via save_model; "
            "strip wrappers (e.g. meristax.finetune.strip_lora) before save_model "
            "and save the adapter with meristax.finetune.save_delta."
        )
    for key_path, lignax_path, leaf, _ancestors in lignax.paths.iter_tree_leaves(model):
        if isinstance(leaf, lignax.QArray):
            meristax_path = tensor_name(key_path)
            if meristax_path != lignax_path:
                raise ValueError(
                    f"Key-path mismatch between Meristax ({meristax_path!r}) and "
                    f"Lignax ({lignax_path!r}); cannot save quantized checkpoint."
                )
            if leaf.encoding.format.bits <= 4 and len(leaf.logical_shape) == 0:
                raise ValueError(
                    f"Cannot save 0D sub-byte QArray at {meristax_path!r} "
                    f"({leaf.encoding.format.name!r})."
                )


def _prepare_quantized_save(
    model: Any, tensors: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    import lignax

    manifest = lignax.extract_manifest(model)
    if not manifest.entries:
        raise ValueError("Quantized model produced an empty PlanManifest.")
    wire_tensors: dict[str, Any] = dict(tensors)
    for path, entry in manifest.entries.items():
        fmt = entry.encoding.format
        if fmt.bits <= 4:
            packed_layout = entry.encoding.layout(
                entry.logical_shape, entry.compute_dtype, packed=True, path=path
            )
            val_name = f"{path}.values"
            wire_tensors[val_name] = _PackedValuesProxy(
                array=tensors[val_name],
                fmt=fmt,
                shape=tuple(packed_layout.values.shape),
            )
            if packed_layout.zero_point is not None:
                zp_name = f"{path}.zero_point"
                wire_tensors[zp_name] = _WidenedZeroPointProxy(
                    array=tensors[zp_name],
                    shape=tuple(tensors[zp_name].shape),
                    dtype=_zero_point_wire_dtype(fmt),
                )
    quant_config = {
        "schema_version": 1,
        "weights": manifest.to_dict(),
        "fingerprint": manifest.fingerprint(),
    }
    return wire_tensors, quant_config


def _validate_quantization_config(payload: Any, *, label: str) -> Any:
    import lignax

    if not isinstance(payload, dict):
        raise ValueError(
            f"{label} field 'quantization' must be a JSON object, got {type(payload).__name__}."
        )
    require_fields(
        payload,
        ("schema_version", "weights", "fingerprint"),
        label=f"{label} quantization",
    )
    schema_version = payload["schema_version"]
    if type(schema_version) is not int or schema_version != 1:
        raise ValueError(
            f"{label} quantization uses unsupported schema_version {schema_version!r}."
        )
    fingerprint = payload["fingerprint"]
    if type(fingerprint) is not str:
        raise ValueError(f"{label} quantization fingerprint must be a string.")
    weights = payload["weights"]
    if not isinstance(weights, dict):
        raise ValueError(f"{label} quantization weights must be a JSON object.")
    manifest = lignax.PlanManifest.from_dict(weights)
    if not manifest.entries:
        raise ValueError(f"{label} quantization manifest has no entries.")
    expected_fp = manifest.fingerprint()
    if fingerprint != expected_fp:
        raise ValueError(
            f"{label} quantization fingerprint mismatch: recorded {fingerprint!r}, "
            f"computed {expected_fp!r}."
        )
    return manifest


def _entry_child_specs(
    path: str, entry: Any, *, label: str
) -> tuple[
    dict[str, jax.ShapeDtypeStruct],
    dict[str, tuple[tuple[int, ...], np.dtype[Any]]],
    dict[str, _QuantChildCodec],
]:
    fmt = entry.encoding.format
    if fmt.bits <= 4 and len(entry.logical_shape) == 0:
        raise ValueError(
            f"{label}: quantized entry {path!r} is 0D with sub-byte format "
            f"{fmt.name!r}, which cannot be stored packed."
        )
    unpacked = entry.encoding.layout(
        entry.logical_shape, entry.compute_dtype, packed=False, path=path
    )
    packed = entry.encoding.layout(
        entry.logical_shape,
        entry.compute_dtype,
        packed=(fmt.bits <= 4),
        path=path,
    )
    unpacked_children: dict[str, jax.ShapeDtypeStruct] = {
        f"{path}.values": unpacked.values,
        f"{path}.scale": unpacked.scale,
    }
    wire_children: dict[str, tuple[tuple[int, ...], np.dtype[Any]]] = {
        f"{path}.values": (tuple(packed.values.shape), np.dtype(packed.values.dtype)),
        f"{path}.scale": (tuple(unpacked.scale.shape), np.dtype(unpacked.scale.dtype)),
    }
    codecs: dict[str, _QuantChildCodec] = {
        f"{path}.values": (
            _QuantChildCodec("packed_values", fmt, pad_last=packed.pad_last)
            if fmt.bits <= 4
            else _QuantChildCodec("validated_codes", fmt)
        ),
        f"{path}.scale": _QuantChildCodec("passthrough", fmt),
    }
    if unpacked.zero_point is not None:
        zp_name = f"{path}.zero_point"
        unpacked_children[zp_name] = unpacked.zero_point
        wire_children[zp_name] = (
            tuple(unpacked.zero_point.shape),
            _zero_point_wire_dtype(fmt),
        )
        codecs[zp_name] = (
            _QuantChildCodec("widened_zero_point", fmt)
            if fmt.bits <= 4
            else _QuantChildCodec("validated_codes", fmt)
        )
    if unpacked.global_scale is not None:
        gs_name = f"{path}.global_scale"
        unpacked_children[gs_name] = unpacked.global_scale
        wire_children[gs_name] = (
            tuple(unpacked.global_scale.shape),
            np.dtype(unpacked.global_scale.dtype),
        )
        codecs[gs_name] = _QuantChildCodec("passthrough", fmt)
    return unpacked_children, wire_children, codecs


def _require_unpacked_within_limits(
    tensors: Mapping[str, Any], limits: CheckpointLimits, *, label: str
) -> None:
    if len(tensors) > limits.max_tensor_count:
        raise limit_error(
            label, "max_tensor_count", len(tensors), limits.max_tensor_count
        )
    total_bytes = 0
    for name, leaf in tensors.items():
        where = f"{label} tensor {name!r}"
        shape = tuple(int(dim) for dim in leaf.shape)
        if len(shape) > limits.max_tensor_rank:
            raise limit_error(
                where, "max_tensor_rank", len(shape), limits.max_tensor_rank
            )
        if max(shape, default=0) > limits.max_tensor_dimension:
            raise limit_error(
                where,
                "max_tensor_dimension",
                max(shape),
                limits.max_tensor_dimension,
            )
        nbytes = prod(shape) * np.dtype(leaf.dtype).itemsize
        if nbytes > limits.max_tensor_bytes:
            raise limit_error(
                where, "max_tensor_bytes", nbytes, limits.max_tensor_bytes
            )
        total_bytes += nbytes
    if total_bytes > limits.max_total_array_bytes:
        raise limit_error(
            label,
            "max_total_array_bytes",
            total_bytes,
            limits.max_total_array_bytes,
        )


def _validate_quantization_headers(
    manifest: Any,
    tensors: Mapping[str, TensorEntry],
    limits: CheckpointLimits,
    *,
    label: str,
) -> None:
    if not manifest.entries:
        raise ValueError(f"{label}: quantization manifest has no entries.")
    manifest_paths = set(manifest.entries.keys())
    allowed_children: set[str] = set()
    unpacked_entries: dict[str, Any] = dict(tensors)

    for path, entry in manifest.entries.items():
        if path in tensors:
            raise ValueError(
                f"{label}: stray bare tensor header {path!r} collides with quantized "
                "manifest entry."
            )
        unpacked_children, wire_children, _ = _entry_child_specs(
            path, entry, label=label
        )
        for child_name, (wire_shape, wire_dtype) in wire_children.items():
            stored = tensors.get(child_name)
            if stored is None:
                raise ValueError(
                    f"{label}: missing quantized tensor header {child_name!r} "
                    f"required by manifest entry {path!r}."
                )
            if stored.shape != wire_shape or stored.dtype != wire_dtype:
                raise ValueError(
                    f"{label}: quantized tensor header {child_name!r} has "
                    f"shape {list(stored.shape)} dtype {stored.dtype}, expected "
                    f"packed wire shape {list(wire_shape)} dtype {wire_dtype}."
                )
            allowed_children.add(child_name)
            unpacked_entries[child_name] = unpacked_children[child_name]

    stray: list[str] = []
    for name in tensors:
        if name in allowed_children:
            continue
        idx = name.rfind(".")
        while idx != -1:
            if name[:idx] in manifest_paths:
                stray.append(name)
                break
            idx = name.rfind(".", 0, idx)
    if stray:
        raise ValueError(
            f"{label}: stray tensor headers under quantized manifest paths: "
            f"{preview(stray)}."
        )
    _require_unpacked_within_limits(unpacked_entries, limits, label=label)


def _is_state_or_qarray(node: Any) -> bool:
    return is_state_index(node) or is_qarray(node)


def _match_model_template(
    checkpoint: _Checkpoint,
    template: Any,
    *,
    strict: bool,
    ignore_mismatched_head: bool,
    limits: CheckpointLimits,
) -> tuple[
    Any,
    dict[str, Any],
    dict[str, _QuantChildCodec],
    list[str],
    list[str],
]:
    """Prepare *template* for *checkpoint*, check unpacked limits, and match tensor headers."""

    tagger = resolve_tagger(template)
    (
        prepared,
        active_manifest,
        logical_parents,
        forced_mismatches,
    ) = _prepare_quantized_template(
        checkpoint,
        template,
        ignore_mismatched_head=ignore_mismatched_head,
        tagger=tagger,
    )
    expected = named_arrays(prepared)
    if active_manifest is not None or has_quantized_nodes(prepared):
        _require_unpacked_within_limits(expected, limits, label=checkpoint.label)
    wire_expected, exact_dtype_names, codecs = _wire_expected(
        expected, active_manifest, prepared
    )
    names_to_load, names_to_keep = _match(
        checkpoint,
        wire_expected,
        checkpoint.tensors,
        strict=strict,
        ignore_mismatched_head=ignore_mismatched_head,
        tagger=tagger,
        exact_dtype_names=exact_dtype_names,
        logical_parents=logical_parents,
        forced_mismatches=forced_mismatches,
    )
    return prepared, expected, codecs, names_to_load, names_to_keep


def _qarray_leaf_names(tree: Any) -> frozenset[str]:
    if not has_quantized_nodes(tree):
        return frozenset()
    names: set[str] = set()
    for key_path, leaf in jtu.tree_leaves_with_path(tree, is_leaf=_is_state_or_qarray):
        if is_qarray(leaf):
            base = tensor_name(key_path)
            for child_name, _ in iter_qarray_children(leaf):
                names.add(f"{base}.{child_name}")
    return frozenset(names)


def _register_qarray_logical_parents(
    tree: Any,
    logical_parents: dict[str, tuple[str, tuple[Any, ...]]],
) -> None:
    if not has_quantized_nodes(tree):
        return
    for key_path, leaf in jtu.tree_leaves_with_path(tree, is_leaf=_is_state_or_qarray):
        if is_qarray(leaf):
            base = tensor_name(key_path)
            sds = jax.ShapeDtypeStruct(
                leaf.logical_shape, jnp.dtype(leaf.compute_dtype)
            )
            for child_name, _ in iter_qarray_children(leaf):
                logical_parents.setdefault(f"{base}.{child_name}", (base, (sds,)))


def _prepare_quantized_template(
    checkpoint: _Checkpoint,
    template: Any,
    *,
    ignore_mismatched_head: bool,
    tagger: Tagger | None,
) -> tuple[Any, Any | None, dict[str, tuple[str, tuple[Any, ...]]], frozenset[str]]:
    if has_quantized_nodes(template):
        _reject_training_weights(template, context="loading a checkpoint")
        require_unpacked_qarray(template)
    manifest = checkpoint.quant_manifest
    if manifest is None:
        logical_parents: dict[str, tuple[str, tuple[Any, ...]]] = {}
        _register_qarray_logical_parents(template, logical_parents)
        return template, None, logical_parents, frozenset()

    import lignax

    tag = tagger or canonical_tags_for_path
    template_leaves: dict[str, Any] = {}
    for key_path, leaf in jtu.tree_leaves_with_path(
        template, is_leaf=_is_state_or_qarray
    ):
        if (
            is_qarray(leaf)
            or eqx.is_array(leaf)
            or isinstance(leaf, jax.ShapeDtypeStruct)
        ):
            name = tensor_name(key_path)
            if name in template_leaves:
                raise ValueError(f"Two leaves share the tensor name {name!r}.")
            template_leaves[name] = leaf

    def _logical_candidates(entry: Any, template_leaf: Any) -> tuple[Any, ...]:
        entry_sds = jax.ShapeDtypeStruct(
            entry.logical_shape, jnp.dtype(entry.compute_dtype)
        )
        if template_leaf is None:
            return (entry_sds,)
        if is_qarray(template_leaf):
            tmpl_sds = jax.ShapeDtypeStruct(
                template_leaf.logical_shape, jnp.dtype(template_leaf.compute_dtype)
            )
            return (entry_sds, tmpl_sds)
        return (entry_sds, template_leaf)

    logical_parents = {}
    entry_wire_children: dict[str, tuple[str, ...]] = {}
    for path, entry in manifest.entries.items():
        candidates = _logical_candidates(entry, template_leaves.get(path))
        _, wire_children, _ = _entry_child_specs(path, entry, label=checkpoint.label)
        child_names = tuple(wire_children)
        entry_wire_children[path] = child_names
        for child_name in child_names:
            logical_parents[child_name] = (path, candidates)

    def _is_entry_head(path: str, template_leaf: Any, entry: Any) -> bool:
        path_tuple = str_to_path(path)
        return any(
            "head" in tag(path_tuple, candidate)
            for candidate in _logical_candidates(entry, template_leaf)
        )

    active_entries: dict[str, Any] = {}
    replacements: dict[str, Any] = {}
    pruned_head_children: set[str] = set()

    def _mark_pruned(path: str, leaf: Any) -> None:
        pruned_head_children.update(entry_wire_children[path])
        if is_qarray(leaf):
            for child_name, _ in iter_qarray_children(leaf):
                pruned_head_children.add(f"{path}.{child_name}")

    for path, entry in manifest.entries.items():
        if path not in template_leaves:
            continue
        leaf = template_leaves[path]
        if is_qarray(leaf):
            if (leaf.encoding, leaf.logical_shape) != (
                entry.encoding,
                entry.logical_shape,
            ):
                if ignore_mismatched_head and _is_entry_head(path, leaf, entry):
                    _mark_pruned(path, leaf)
                    continue
                raise ValueError(
                    f"Quantized template leaf {path!r} has shape {list(leaf.logical_shape)} "
                    f"and encoding {leaf.encoding}, expected shape "
                    f"{list(entry.logical_shape)} and encoding {entry.encoding}."
                )
            active_entries[path] = entry
            if leaf.compute_dtype != entry.compute_dtype:
                replacements[path] = replace(leaf, compute_dtype=entry.compute_dtype)
            continue

        if not jnp.issubdtype(jnp.dtype(leaf.dtype), jnp.floating):
            if ignore_mismatched_head and _is_entry_head(path, leaf, entry):
                _mark_pruned(path, leaf)
                continue
            raise ValueError(
                f"Template leaf {path!r} has non-floating dtype {leaf.dtype}, "
                "which cannot receive a quantized weight."
            )
        if tuple(leaf.shape) != entry.logical_shape:
            head = _is_entry_head(path, leaf, entry)
            if ignore_mismatched_head and head:
                _mark_pruned(path, leaf)
                continue
            hint = (
                " Hint: pass ignore_mismatched_head=True to keep a resized head."
                if head
                else ""
            )
            raise ValueError(
                f"Checkpoint does not match the model: quantized weight {path!r} "
                f"has logical shape {list(entry.logical_shape)}, model has "
                f"{list(leaf.shape)}.{hint}"
            )
        unpacked = entry.encoding.layout(
            entry.logical_shape, entry.compute_dtype, packed=False, path=path
        )
        active_entries[path] = entry
        replacements[path] = lignax.QArray(
            values=unpacked.values,
            scale=unpacked.scale,
            zero_point=unpacked.zero_point,
            global_scale=unpacked.global_scale,
            encoding=entry.encoding,
            compute_dtype=entry.compute_dtype,
            packed=False,
            pad_last=0,
        )

    if replacements:
        template = jtu.tree_map_with_path(
            lambda key_path, leaf: replacements.get(tensor_name(key_path), leaf),
            template,
            is_leaf=_is_state_or_qarray,
        )

    _register_qarray_logical_parents(template, logical_parents)

    active_manifest = (
        lignax.PlanManifest(
            entries=active_entries,
            schema_version=manifest.schema_version,
            lignax_version=manifest.lignax_version,
        )
        if active_entries
        else None
    )
    return template, active_manifest, logical_parents, frozenset(pruned_head_children)


def _wire_expected(
    expected: Mapping[str, Any],
    active_manifest: Any | None,
    template: Any,
) -> tuple[dict[str, Any], frozenset[str], dict[str, _QuantChildCodec]]:
    wire_expected: dict[str, Any] = dict(expected)
    codecs: dict[str, _QuantChildCodec] = {}
    exact_names = set(_qarray_leaf_names(template))
    if active_manifest is not None:
        for path, entry in active_manifest.entries.items():
            _, wire_children, entry_codecs = _entry_child_specs(
                path, entry, label="Quantized template"
            )
            for child_name, (wire_shape, wire_dtype) in wire_children.items():
                wire_expected[child_name] = jax.ShapeDtypeStruct(wire_shape, wire_dtype)
                exact_names.add(child_name)
            codecs |= entry_codecs
    return wire_expected, frozenset(exact_names), codecs
