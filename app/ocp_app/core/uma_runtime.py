"""Reaction/material routing with a consistent energy basis within each run.

Heavy libraries and gated weights are loaded only when a calculator is needed.
Changing a task changes the energy convention; references must use this same
calculator identity. No implicit fallback to an older model/task is allowed.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache, wraps
from importlib import metadata
import gc
import inspect
import platform
from threading import RLock

DEFAULT_MODEL_NAME = "uma-s-1p2p1"
DEFAULT_TASK_NAME = "oc25"
FAIRCHEM_PACKAGE_SPEC = "fairchem-core==2.23.0"
INFERENCE_SETTINGS = "default"
SUPPORTED_SURFACE_TASKS = ("oc25", "oc22", "oc20")


def inference_config(model_name):
    """Pin the former execution path for the historical UMA 1.1 benchmark.

    fairchem-core 2.13 used an unmerged, uncompiled Euler-Wigner path.
    In 2.23, the named ``default`` enables merging/compilation and the
    quaternion path, so selecting the old weights alone is insufficient.
    Other model selections retain their current inference settings.
    """
    if model_name == "uma-s-1p1":
        return {
            "tf32": False,
            "activation_checkpointing": True,
            "merge_mole": False,
            "compile": False,
            "external_graph_gen": False,
            "internal_graph_gen_version": 2,
            "use_quaternion_wigner": False,
            "base_precision_dtype": "float32",
            "execution_mode": "general",
        }
    return INFERENCE_SETTINGS


def _load_inference_settings_type():
    from fairchem.core.units.mlip_unit.api.inference import InferenceSettings
    return InferenceSettings


def _selected_inference_config(model_name, inference_settings=None):
    """Allow an explicit modern preset without changing historical defaults."""
    if inference_settings is None:
        return inference_config(model_name)
    if model_name == "uma-s-1p1":
        raise ValueError("UMA 1.1 benchmark inference settings are fixed; overrides are not permitted.")
    if not isinstance(inference_settings, str) or inference_settings not in {"default", "batch"}:
        raise ValueError("Select inference_settings='default' or 'batch'.")
    return inference_settings


def _prediction_settings(model_name, inference_settings=None):
    config = _selected_inference_config(model_name, inference_settings)
    if isinstance(config, str):
        return config
    settings_type = _load_inference_settings_type()
    # Older fairchem versions do not expose the newer Wigner/precision flags.
    # Select supported fields before construction; never retry a failed load.
    supported = _supported_keywords(settings_type, config)
    return settings_type(**supported)


def _supported_keywords(function, values):
    parameters = inspect.signature(function).parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return dict(values)
    return {key: value for key, value in values.items()
            if key in parameters and parameters[key].kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)}


def _applied_inference_config(model_name, inference_settings=None):
    config = _selected_inference_config(model_name, inference_settings)
    if isinstance(config, str):
        return config
    return _supported_keywords(_load_inference_settings_type(), config)


@dataclass(frozen=True)
class ModelProfile:
    key: str
    label: str
    model: str
    task: str


MODEL_PROFILES = {
    "benchmark_oc20": ModelProfile("benchmark_oc20", "Legacy benchmark · UMA 1.1 / OC20", "uma-s-1p1", "oc20"),
    "uma12_oc20": ModelProfile("uma12_oc20", "UMA 1.2 / OC20", DEFAULT_MODEL_NAME, "oc20"),
    "oxide_oc22": ModelProfile("oxide_oc22", "Oxides · UMA 1.2 / OC22", DEFAULT_MODEL_NAME, "oc22"),
    "interface_oc25": ModelProfile("interface_oc25", "UMA 1.2 / OC25", DEFAULT_MODEL_NAME, "oc25"),
}
MODEL_PROFILE_OPTIONS = ("auto", *MODEL_PROFILES)
INTERFACE_CONDITIONS = ("dry", "explicit_interface", "dispersion")
_active_profile = ContextVar("sage_model_profile", default=None)
_active_device = ContextVar("sage_model_device", default="auto")
_runtime_lock = RLock()
_loaded_predictor_key = None


def resolve_model_profile(reaction, material, requested="auto", *, interface_condition="auto"):
    """Coverage-based defaults; an override is explicit, never a silent fallback.

    UMA 1.2 is common to all automatic profiles. OC20 covers dry metals;
    OC22 covers dry oxide H/O/OH/OOH. OC25 is provisional for oxide carbon
    chemistry, explicit water/ions, and dispersion-sensitive adsorbates.
    VOC defaults to dispersion; other modes default to dry small adsorbates.
    """
    reaction = str(reaction).upper().replace("₂", "2")
    if reaction not in {"HER", "CO2RR", "OER", "VOC", "CAPTURE"}:
        raise ValueError(f"Unknown reaction mode: {reaction!r}")
    if material not in {"metal", "oxide"}:
        raise ValueError(f"Unknown material type: {material!r}")
    if interface_condition == "auto":
        interface_condition = "dispersion" if reaction == "VOC" else "explicit_interface" if reaction == "CAPTURE" else "dry"
    if interface_condition not in INTERFACE_CONDITIONS:
        raise ValueError(f"Unknown interface condition: {interface_condition!r}")
    if isinstance(requested, ModelProfile):
        requested = requested.key
    if requested == "auto":
        if interface_condition in {"explicit_interface", "dispersion"}:
            requested = "interface_oc25"
        elif material == "oxide" and reaction in {"HER", "OER"}:
            requested = "oxide_oc22"
        elif material == "oxide":
            requested = "interface_oc25"
        else:
            requested = "uma12_oc20"
    try:
        return MODEL_PROFILES[requested]
    except (KeyError, TypeError) as error:
        raise ValueError(f"Unknown model profile: {requested!r}") from error


def model_identity_matches_profile(identity, profile):
    """A relaxed candidate can only be reused under its recorded model/task."""
    if isinstance(profile, str):
        profile = MODEL_PROFILES[profile]
    return (isinstance(identity, dict) and identity.get("model") == profile.model
            and identity.get("task") == profile.task)


def current_model_profile():
    # Explicit-calc capture/CLI retain their OC25 default; reaction entrypoints
    # always establish a scope before invoking any shared relaxation helpers.
    return _active_profile.get() or MODEL_PROFILES["interface_oc25"]


@contextmanager
def model_scope(profile, device="auto"):
    if isinstance(profile, str):
        if profile not in MODEL_PROFILES:
            raise ValueError(f"Unknown model profile: {profile!r}")
        profile = MODEL_PROFILES[profile]
    validate_uma_selection(profile.model, profile.task)
    # ASE calculators contain mutable atoms/results. Serialize a complete run
    # so sessions cannot mutate a shared calculator or evict active GPU weights.
    with _runtime_lock:
        profile_token = _active_profile.set(profile)
        device_token = _active_device.set(device)
        try:
            yield profile
        finally:
            _active_device.reset(device_token)
            _active_profile.reset(profile_token)


def reaction_model(reaction, material):
    """Public wrappers accept model_profile='auto' without altering old calls."""
    def decorate(function):
        @wraps(function)
        def run(*args, model_profile="auto", interface_condition="auto", **kwargs):
            profile = resolve_model_profile(
                reaction, material, model_profile, interface_condition=interface_condition)
            with model_scope(profile):
                return function(*args, **kwargs)
        return run
    return decorate


def serialized_calculation(function):
    """Also protect explicit-calculator capture runs from checkpoint eviction."""
    @wraps(function)
    def run(*args, **kwargs):
        with _runtime_lock:
            return function(*args, **kwargs)
    return run


class ScopedCalculator:
    """Stable, lazy ASE calculator handle shared by CHE and relaxation helpers."""
    def __getattr__(self, name):
        profile = current_model_profile()
        calculator = get_uma_calculator(profile.model, profile.task, _active_device.get())
        attribute = getattr(calculator, name)
        if not callable(attribute):
            return attribute
        @wraps(attribute)
        def locked(*args, **kwargs):
            with _runtime_lock:
                return attribute(*args, **kwargs)
        return locked


scoped_calculator = ScopedCalculator()


def _version(package):
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def environment_info():
    return {
        "python": platform.python_version(),
        "fairchem_core": _version("fairchem-core"),
        "torch": _version("torch"),
        "ase": _version("ase"),
        "default_model": DEFAULT_MODEL_NAME,
        "default_task": DEFAULT_TASK_NAME,
    }


def validate_uma_selection(model_name, task_name):
    if task_name not in SUPPORTED_SURFACE_TASKS:
        raise ValueError(f"Unsupported surface task: {task_name!r}")
    if task_name in {"oc22", "oc25"} and "1p2" not in model_name:
        raise ValueError("oc22 and oc25 require a UMA 1.2 model. Legacy 1.1 is not compatible.")


def _load_libraries():
    try:
        import torch
        from fairchem.core import FAIRChemCalculator, pretrained_mlip
    except ImportError as error:
        raise RuntimeError(
            "Could not import the SAGE calculation dependencies. "
            "Restart in a supported calculation environment using the SAGE launcher. "
            f"Cause: {error}"
        ) from error
    return torch, FAIRChemCalculator, pretrained_mlip


def registered_models():
    _, _, pretrained_mlip = _load_libraries()
    return tuple(getattr(pretrained_mlip, "available_models", ()))


def _resolve_device(torch, device):
    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"Unsupported device: {device!r}")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but the current PyTorch installation cannot access a GPU.")
    return ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device


@lru_cache(maxsize=1)
def _predictor(model_name, device, inference_settings=None):
    torch, _, pretrained_mlip = _load_libraries()
    available = tuple(getattr(pretrained_mlip, "available_models", ()))
    if available and model_name not in available:
        version = _version("fairchem-core") or "unknown"
        raise RuntimeError(
            f"The installed fairchem-core {version} does not register {model_name}. "
            "To reproduce earlier results in this environment, select "
            "the Legacy benchmark · UMA 1.1 / OC20 profile."
        )
    try:
        kwargs = {"inference_settings": _prediction_settings(model_name, inference_settings), "device": device}
        seed_kwarg = _supported_keywords(pretrained_mlip.get_predict_unit, {"seed": 0})
        if seed_kwarg:
            kwargs.update(seed_kwarg)
        else:
            # fairchem-core 2.13 has no seed keyword; retain the former torch seed.
            torch.manual_seed(0)
        return pretrained_mlip.get_predict_unit(model_name, **kwargs)
    except TypeError as error:
        raise RuntimeError(
            f"A fairchem API compatibility error occurred while loading {model_name}. "
            f"fairchem-core={_version('fairchem-core') or 'unknown'}. Cause: {error}"
        ) from error
    except Exception as error:
        authentication_error = type(error).__name__ in {
            "GatedRepoError", "RepositoryNotFoundError", "HfHubHTTPError", "HTTPError"}
        guidance = (" Check your access to facebook/UMA on Hugging Face and your login status."
                    if authentication_error else "")
        raise RuntimeError(
            f"Could not load the {model_name} weights ({type(error).__name__}). "
            f"Cause: {error}.{guidance}"
        ) from error


@lru_cache(maxsize=3)
def _calculator(model_name, task_name, device, inference_settings=None):
    _, calculator_type, pretrained_mlip = _load_libraries()
    predictor = _predictor(model_name, device, inference_settings)
    tasks = getattr(predictor, "dataset_to_tasks", None)
    if tasks is not None and task_name not in tasks:
        raise RuntimeError(f"The {model_name} weights do not support the {task_name} task.")
    calculator = calculator_type(predictor, task_name=task_name)
    calculator.sage_cache_identity = {
        "model": model_name,
        "task": task_name,
        "energy_kind": "electronic",
        "fairchem_core": _version("fairchem-core"),
        "torch": _version("torch"),
        "inference_settings": _applied_inference_config(model_name, inference_settings),
        "seed": 0,
        "seed_argument_supported": bool(_supported_keywords(
            pretrained_mlip.get_predict_unit, {"seed": 0})),
        "device": device,
    }
    return calculator


def get_uma_calculator(model_name=DEFAULT_MODEL_NAME, task_name=DEFAULT_TASK_NAME, device="auto", *,
                       inference_settings=None):
    """Return a calculator for one model/task and an optional inference preset.

    Omitted settings retain the existing model-specific path. Modern Capture
    callers can request ``batch`` for heterogeneous compositions; the preset
    is part of every cache key. The UMA 1.1 benchmark keeps its pinned profile.
    """
    global _loaded_predictor_key
    validate_uma_selection(model_name, task_name)
    selected = _selected_inference_config(model_name, inference_settings)
    # Canonicalize the omitted modern default with an explicit named preset.
    # The immutable legacy configuration is always represented by None.
    mode = selected if isinstance(selected, str) else None
    torch, _, _ = _load_libraries()
    device = _resolve_device(torch, device)
    with _runtime_lock:
        key = (model_name, device, mode)
        if _loaded_predictor_key != key:
            # Keep one checkpoint resident, which matters on the 8-GiB server.
            clear_uma_cache()
            gc.collect()
            empty_cache = getattr(torch.cuda, "empty_cache", None)
            if callable(empty_cache):
                empty_cache()
        calculator = _calculator(model_name, task_name, device, mode)
        _loaded_predictor_key = key
        return calculator


def clear_uma_cache():
    global _loaded_predictor_key
    with _runtime_lock:
        _calculator.cache_clear()
        _predictor.cache_clear()
        _loaded_predictor_key = None


def resident_predictor_for_mof(expected_sha, device, inference_mode):
    """Borrow a compatible resident model, or refuse a second GPU load."""
    from pathlib import Path
    import hashlib
    with _runtime_lock:
        key = _loaded_predictor_key
        cached_count = _predictor.cache_info().currsize
        if key is None and cached_count == 0:
            return None
        if key is None or cached_count != 1:
            raise RuntimeError("Inconsistent resident UMA cache; refusing another model load.")
        if key[1:] != (device, inference_mode):
            raise RuntimeError("Resident UMA device/profile differs from MOF; refusing a second model load.")
        # The key and cache are checked under the same runtime lock. This is a cache hit.
        predictor = _predictor(*key)
        path = getattr(predictor, "_inference_model_path", None)
        if path is None or not Path(path).is_file():
            raise RuntimeError("Resident UMA checkpoint identity is unavailable.")
        with Path(path).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected_sha:
            raise RuntimeError("Resident UMA checkpoint differs from prepared MOF checkpoint.")
        contract = {"tf32": False, "activation_checkpointing": True, "merge_mole": False,
                    "compile": False, "external_graph_gen": False, "internal_graph_gen_version": 2}
        actual = getattr(predictor, "inference_settings", None)
        if actual is None or any(getattr(actual, k, None) != v for k, v in contract.items()):
            raise RuntimeError("Resident UMA no longer meets the unmerged FP32 MOF contract.")
        return predictor

