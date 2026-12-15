"""Splat Refine model registry, pure-math geometry/trajectory helpers, PLY validation, and CUDA sequential pipeline."""

from __future__ import annotations

import array
import gc
import importlib
import math
import os
import re
import struct
import sys
import types
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

SH_C0 = 0.28209479177387814

VALID_REFINE_MODES = frozenset(
    {"repair_artifacts", "water_reflective", "fill_angles", "sky_outpaint"}
)
VALID_REFINE_STRENGTHS = frozenset({"conservative", "balanced", "aggressive"})
VALID_COORDINATE_SPACES = frozenset({"parent-ply-v1"})
VALID_SURFACE_KINDS = frozenset({"water", "glass"})

DEFAULT_MAX_SPLAT_FILE_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB
MAX_PLY_HEADER_BYTES = 64 * 1024  # 64 KiB
MAX_PLY_VERTICES = 50_000_000
PLY_VALIDATE_CHUNK_VERTICES = 65_536

DIFIX_REF_HF_REVISION = "d4830559772a5795c9d136302c5b197d6418d3fb"

_PLY_FLOAT32_TYPES: dict[str, tuple[str, int, bool]] = {
    "float": ("f", 4, True),
    "float32": ("f", 4, True),
}
_SH_REST_COUNT_TO_DEGREE: dict[int, int] = {0: 0, 9: 1, 24: 2, 45: 3}
_F_REST_NAME_RE = re.compile(r"^f_rest_(0|[1-9][0-9]*)$")

REQUIRED_3DGS_PROPERTIES = frozenset(
    {
        "x",
        "y",
        "z",
        "f_dc_0",
        "f_dc_1",
        "f_dc_2",
        "opacity",
        "scale_0",
        "scale_1",
        "scale_2",
        "rot_0",
        "rot_1",
        "rot_2",
        "rot_3",
    }
)

# Canonical refine model descriptors. Workers only advertise models that are enabled/installed.
REFINE_MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "difix_ref": {
        "id": "difix_ref",
        "modes": ["repair_artifacts", "water_reflective", "fill_angles", "sky_outpaint"],
        "license": "non-commercial",
        "requiresReferenceFrames": True,
        "requiresReconstruction": True,
    },
    "genfusion": {
        "id": "genfusion",
        "modes": ["repair_artifacts", "water_reflective", "fill_angles"],
        "license": "commercial",
        "requiresReferenceFrames": True,
        "requiresReconstruction": True,
    },
    "mock": {
        "id": "mock",
        "modes": ["repair_artifacts", "water_reflective", "fill_angles", "sky_outpaint"],
        "license": "commercial",
        "requiresReferenceFrames": False,
        "requiresReconstruction": False,
    },
}


def get_refine_model_descriptor(model_id: str) -> dict[str, Any] | None:
    desc = REFINE_MODEL_REGISTRY.get(model_id)
    if desc is None:
        return None
    return {
        "id": desc["id"],
        "modes": list(desc["modes"]),
        "license": desc["license"],
        "requiresReferenceFrames": bool(desc["requiresReferenceFrames"]),
        "requiresReconstruction": bool(desc["requiresReconstruction"]),
    }


def descriptors_for_models(model_ids: Sequence[str]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for mid in model_ids:
        if mid in seen:
            continue
        desc = get_refine_model_descriptor(mid)
        if desc is not None:
            seen.add(mid)
            result.append(desc)
    return result


def parse_env_refine_models() -> list[str]:
    """Read operator opt-in refine models from environment variables."""
    models: list[str] = []
    raw = (os.environ.get("SPLAT_REFINE_MODELS") or "").strip()
    if raw:
        for item in raw.split(","):
            name = item.strip()
            if name in REFINE_MODEL_REGISTRY and name != "mock" and name not in models:
                models.append(name)
    if (os.environ.get("SPLAT_ENABLE_DIFIX_REF") or "").strip().lower() in ("1", "true", "yes"):
        if "difix_ref" not in models:
            models.append("difix_ref")
    if (os.environ.get("SPLAT_ENABLE_GENFUSION") or "").strip().lower() in ("1", "true", "yes"):
        if "genfusion" not in models:
            models.append("genfusion")
    return models


def resolve_difix_ref_revision(explicit: str | None = None) -> str:
    """Resolve pinned Hugging Face commit revision for `nvidia/difix_ref`."""
    raw = explicit if explicit is not None else os.environ.get("SPLAT_DIFIX_REF_REVISION")
    cleaned = (raw or "").strip()
    return cleaned or DIFIX_REF_HF_REVISION


_DIFIX_PIPELINE_CLASS_CACHE: dict[tuple[Any, Any], type[Any]] = {}


def _import_difix_runtime_components() -> dict[str, Any]:
    """Import and verify every runtime component required by `nvidia/difix_ref` (`DifixPipeline`)."""
    import diffusers
    import peft
    import torch
    import transformers

    diffusion_pipeline_cls = getattr(diffusers, "DiffusionPipeline", None)
    if not (
        isinstance(diffusion_pipeline_cls, type)
        and callable(getattr(diffusion_pipeline_cls, "from_pretrained", None))
    ):
        raise ImportError("diffusers.DiffusionPipeline with from_pretrained is required for DifixPipeline")

    ddpm_scheduler_cls = getattr(diffusers, "DDPMScheduler", None)
    if ddpm_scheduler_cls is None:
        try:
            sched_mod = importlib.import_module("diffusers.schedulers")
            ddpm_scheduler_cls = getattr(sched_mod, "DDPMScheduler", None)
        except ImportError:
            ddpm_scheduler_cls = None
    if not isinstance(ddpm_scheduler_cls, type):
        raise ImportError("diffusers.DDPMScheduler is required for nvidia/difix_ref")

    vae_image_processor_cls = getattr(diffusers, "VaeImageProcessor", None)
    if vae_image_processor_cls is None:
        try:
            ip_mod = importlib.import_module("diffusers.image_processor")
            vae_image_processor_cls = getattr(ip_mod, "VaeImageProcessor", None)
        except ImportError:
            vae_image_processor_cls = None
    if not isinstance(vae_image_processor_cls, type):
        raise ImportError("diffusers.image_processor.VaeImageProcessor is required for DifixPipeline")

    clip_text_model = getattr(transformers, "CLIPTextModel", None)
    clip_tokenizer = getattr(transformers, "CLIPTokenizer", None)
    if not (isinstance(clip_text_model, type) and isinstance(clip_tokenizer, type)):
        raise ImportError("transformers.CLIPTextModel and CLIPTokenizer are required for DifixPipeline")

    if not hasattr(peft, "LoraConfig"):
        raise ImportError("peft.LoraConfig is required by nvidia/difix_ref custom VAE")

    import einops

    if not hasattr(einops, "rearrange"):
        raise ImportError("einops.rearrange is required by nvidia/difix_ref custom UNet")

    # Bridge diffusers 0.29..0.43+ layout/mixin renames for nvidia/difix_ref custom UNet & VAE (authored on 0.25.1).
    try:
        importlib.import_module("diffusers.models.unet_2d_blocks")
    except ImportError as exc:
        try:
            sys.modules["diffusers.models.unet_2d_blocks"] = importlib.import_module(
                "diffusers.models.unets.unet_2d_blocks"
            )
        except ImportError:
            raise ImportError(
                "diffusers.models.unet_2d_blocks (or diffusers.models.unets.unet_2d_blocks) is required by nvidia/difix_ref custom UNet"
            ) from exc

    try:
        importlib.import_module("diffusers.models.unet_2d_condition")
    except ImportError:
        try:
            sys.modules["diffusers.models.unet_2d_condition"] = importlib.import_module(
                "diffusers.models.unets.unet_2d_condition"
            )
        except ImportError:
            pass

    try:
        loaders_mod = importlib.import_module("diffusers.loaders")
        if not hasattr(loaders_mod, "FromOriginalVAEMixin"):
            mixin_bases = tuple(
                c
                for c in (
                    getattr(loaders_mod, "FromOriginalModelMixin", None),
                    getattr(loaders_mod, "PeftAdapterMixin", None),
                )
                if isinstance(c, type)
            ) or (object,)
            setattr(loaders_mod, "FromOriginalVAEMixin", type("FromOriginalVAEMixin", mixin_bases, {}))
    except ImportError:
        pass

    try:
        emb_mod = importlib.import_module("diffusers.models.embeddings")
        if not hasattr(emb_mod, "PositionNet"):
            fallback_pos = getattr(emb_mod, "GLIGENTextBoundingboxProjection", None) or type("PositionNet", (), {})
            setattr(emb_mod, "PositionNet", fallback_pos)
    except ImportError:
        pass

    pipeline_output_cls: Any = None
    try:
        out_mod = importlib.import_module("diffusers.pipelines.stable_diffusion.pipeline_output")
        pipeline_output_cls = getattr(out_mod, "StableDiffusionPipelineOutput", None)
    except ImportError:
        pipeline_output_cls = None

    return {
        "torch": torch,
        "DiffusionPipeline": diffusion_pipeline_cls,
        "DDPMScheduler": ddpm_scheduler_cls,
        "VaeImageProcessor": vae_image_processor_cls,
        "CLIPTextModel": clip_text_model,
        "CLIPTokenizer": clip_tokenizer,
        "StableDiffusionPipelineOutput": pipeline_output_cls,
    }


def _build_builtin_difix_pipeline_class() -> type[Any]:
    """Construct a real, self-contained `DifixPipeline` subclass of `diffusers.DiffusionPipeline`.

    Matches `nvidia/difix_ref` (`model_index.json` `_class_name: "DifixPipeline"`) and
    `nv-tlabs/Difix3D` (`src/pipeline_difix.py`): single-step SD-Turbo denoising with
    reference-image batch concatenation and custom VAE encoder->decoder skip activations.
    """
    comps = _import_difix_runtime_components()
    base_cls = comps["DiffusionPipeline"]
    vae_img_proc_cls = comps["VaeImageProcessor"]
    pipeline_output_cls = comps["StableDiffusionPipelineOutput"]

    cache_key = (base_cls, vae_img_proc_cls)
    cached = _DIFIX_PIPELINE_CLASS_CACHE.get(cache_key)
    if cached is not None:
        return cached

    class DifixPipeline(base_cls):  # type: ignore[misc,valid-type]
        """Self-contained NVIDIA Difix3D+ (`nvidia/difix_ref`) single-step reference-conditioned pipeline."""

        model_cpu_offload_seq = "text_encoder->unet->vae"
        _optional_components = ["safety_checker", "feature_extractor", "image_encoder"]
        _exclude_from_cpu_offload = ["safety_checker"]

        def __init__(
            self,
            vae: Any,
            text_encoder: Any,
            tokenizer: Any,
            unet: Any,
            scheduler: Any,
            safety_checker: Any = None,
            feature_extractor: Any = None,
            image_encoder: Any = None,
            requires_safety_checker: bool = False,
        ) -> None:
            super().__init__()
            if hasattr(self, "register_modules"):
                self.register_modules(
                    vae=vae,
                    text_encoder=text_encoder,
                    tokenizer=tokenizer,
                    unet=unet,
                    scheduler=scheduler,
                    safety_checker=safety_checker,
                    feature_extractor=feature_extractor,
                    image_encoder=image_encoder,
                )
            else:
                self.vae = vae
                self.text_encoder = text_encoder
                self.tokenizer = tokenizer
                self.unet = unet
                self.scheduler = scheduler
                self.safety_checker = safety_checker
                self.feature_extractor = feature_extractor
                self.image_encoder = image_encoder

            block_out = getattr(getattr(self.vae, "config", None), "block_out_channels", (128, 256, 512, 512))
            self.vae_scale_factor = 2 ** (len(block_out) - 1)
            self.image_processor = vae_img_proc_cls(vae_scale_factor=self.vae_scale_factor)
            if hasattr(self, "register_to_config"):
                self.register_to_config(requires_safety_checker=requires_safety_checker)

        def enable_vae_slicing(self) -> None:
            if hasattr(self.vae, "enable_slicing"):
                self.vae.enable_slicing()

        def enable_vae_tiling(self) -> None:
            if hasattr(self.vae, "enable_tiling"):
                self.vae.enable_tiling()

        def __call__(
            self,
            prompt: str | Sequence[str] = "remove degradation",
            image: Any = None,
            ref_image: Any = None,
            num_inference_steps: int = 1,
            timesteps: Sequence[int] | None = None,
            guidance_scale: float = 0.0,
            generator: Any = None,
            output_type: str = "pil",
            return_dict: bool = True,
            **kwargs: Any,
        ) -> Any:
            import torch

            if image is None:
                raise ValueError("DifixPipeline requires `image` input")
            prompts = [prompt] if isinstance(prompt, str) else list(prompt)

            device = getattr(self, "_execution_device", None)
            if device is None:
                device = getattr(self.unet, "device", None)
            if device is None and hasattr(self.unet, "parameters"):
                try:
                    device = next(self.unet.parameters()).device
                except StopIteration:
                    device = "cpu"
            if device is None:
                device = "cpu"

            unet_dtype = getattr(self.unet, "dtype", None)
            if unet_dtype is None:
                unet_dtype = getattr(torch, "float32", None)
            vae_dtype = getattr(self.vae, "dtype", unet_dtype)

            with torch.inference_mode():
                max_len = int(getattr(self.tokenizer, "model_max_length", 77))
                text_inputs = self.tokenizer(
                    prompts,
                    padding="max_length",
                    max_length=max_len,
                    truncation=True,
                    return_tensors="pt",
                )
                input_ids = text_inputs.input_ids
                if hasattr(input_ids, "to"):
                    input_ids = input_ids.to(device)
                prompt_embeds = self.text_encoder(input_ids)[0]
                if hasattr(prompt_embeds, "to"):
                    prompt_embeds = prompt_embeds.to(device=device, dtype=unet_dtype)

                img_t = self.image_processor.preprocess(image)
                if hasattr(img_t, "to"):
                    img_t = img_t.to(device=device, dtype=vae_dtype)
                target_batch = int(img_t.shape[0])

                if ref_image is not None:
                    ref_t = self.image_processor.preprocess(ref_image)
                    if hasattr(ref_t, "to"):
                        ref_t = ref_t.to(device=device, dtype=vae_dtype)
                    enc_in = torch.cat([img_t, ref_t], dim=0)
                else:
                    enc_in = img_t

                enc_out = self.vae.encode(enc_in)
                if hasattr(enc_out, "latent_dist"):
                    latents = enc_out.latent_dist.sample(generator)
                elif hasattr(enc_out, "latents"):
                    latents = enc_out.latents
                else:
                    latents = enc_out

                scaling_factor = float(getattr(getattr(self.vae, "config", None), "scaling_factor", 0.18215))
                latents = latents * scaling_factor
                if hasattr(latents, "to"):
                    latents = latents.to(device=device, dtype=unet_dtype)

                if ref_image is not None:
                    prompt_embeds = torch.cat([prompt_embeds, prompt_embeds], dim=0)

                if timesteps is not None:
                    ts_list = [int(t) for t in timesteps]
                    try:
                        self.scheduler.set_timesteps(timesteps=ts_list, device=device)
                    except TypeError:
                        self.scheduler.set_timesteps(len(ts_list), device=device)
                        self.scheduler.timesteps = torch.tensor(ts_list, device=device)
                else:
                    self.scheduler.set_timesteps(int(num_inference_steps), device=device)

                for t in self.scheduler.timesteps:
                    latent_model_input = self.scheduler.scale_model_input(latents, t)
                    noise_pred = self.unet(
                        latent_model_input,
                        t,
                        encoder_hidden_states=prompt_embeds,
                        return_dict=False,
                    )[0]
                    latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

                if ref_image is not None:
                    latents = latents[:target_batch]

                vae_enc = getattr(self.vae, "encoder", None)
                vae_dec = getattr(self.vae, "decoder", None)
                if vae_enc is not None and vae_dec is not None and hasattr(vae_enc, "current_down_blocks"):
                    down_blocks = vae_enc.current_down_blocks
                    if ref_image is not None and isinstance(down_blocks, (list, tuple)):
                        vae_dec.incoming_skip_acts = [b[:target_batch] for b in down_blocks]
                    else:
                        vae_dec.incoming_skip_acts = down_blocks

                if output_type == "latent":
                    decoded = latents
                else:
                    decode_in = latents / scaling_factor
                    if hasattr(decode_in, "to"):
                        decode_in = decode_in.to(dtype=vae_dtype)
                    decoded = self.vae.decode(decode_in, return_dict=False)[0]
                    if ref_image is not None and getattr(decoded, "shape", [target_batch])[0] > target_batch:
                        decoded = decoded[:target_batch]
                    if hasattr(decoded, "to") and hasattr(torch, "float32"):
                        decoded = decoded.to(dtype=torch.float32)
                    do_denorm = [True] * int(getattr(decoded, "shape", [target_batch])[0])
                    decoded = self.image_processor.postprocess(
                        decoded, output_type=output_type, do_denormalize=do_denorm
                    )

            if hasattr(self, "maybe_free_model_hooks"):
                self.maybe_free_model_hooks()
            if not return_dict:
                return (decoded, None)
            if pipeline_output_cls is not None:
                return pipeline_output_cls(images=decoded, nsfw_content_detected=None)
            return types.SimpleNamespace(images=decoded, nsfw_content_detected=None)

    DifixPipeline.__name__ = "DifixPipeline"
    DifixPipeline.__qualname__ = "DifixPipeline"
    _DIFIX_PIPELINE_CLASS_CACHE[cache_key] = DifixPipeline
    return DifixPipeline


def get_difix_pipeline_class() -> type[Any]:
    """Return the concrete `DifixPipeline` class for `nvidia/difix_ref`.

    Uses NVIDIA's installed `pipeline_difix.DifixPipeline` if present; otherwise constructs
    the built-in self-contained `DifixPipeline(DiffusionPipeline)` adapter after verifying
    all required `torch`/`diffusers`/`transformers`/`peft` components.
    """
    for mod_name in ("pipeline_difix", "difix.pipeline_difix"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        cls = getattr(mod, "DifixPipeline", None)
        if isinstance(cls, type) and callable(getattr(cls, "from_pretrained", None)):
            return cls
    return _build_builtin_difix_pipeline_class()


def is_cuda_enhancer_installed(model_id: str) -> bool:
    """Return True if an implemented adapter and its full runtime CUDA dependencies are available."""
    if model_id not in ENHANCER_REGISTRY:
        return False
    if model_id == "difix_ref":
        try:
            import gsplat
            import torch

            if not (hasattr(gsplat, "rasterization") and torch.cuda.is_available()):
                return False
            # Verify all required diffusers/transformers/peft components AND real DifixPipeline class.
            _import_difix_runtime_components()
            pipeline_cls = get_difix_pipeline_class()
            if not (
                isinstance(pipeline_cls, type)
                and pipeline_cls.__name__ == "DifixPipeline"
                and callable(getattr(pipeline_cls, "from_pretrained", None))
                and callable(getattr(pipeline_cls, "__call__", None))
            ):
                return False
            # Verify the DifixPipeline class can actually be instantiated with real __module__-bearing stubs
            # (real diffusers register_modules inspects component.__module__ / type(component).__module__).
            class _ProbeConfig:
                def __init__(self, **kw: Any) -> None:
                    self.__dict__.update(kw)

            class _ProbeComponent:
                __module__ = "splat_compute_worker.refine"

                def __init__(self, **cfg: Any) -> None:
                    self.config = _ProbeConfig(**cfg)

            dummy_vae = _ProbeComponent(block_out_channels=(128, 256, 512, 512))
            dummy_sched = _ProbeComponent(steps_offset=1, clip_sample=False)
            dummy_unet = _ProbeComponent(sample_size=64)
            probe = pipeline_cls(
                vae=dummy_vae,
                text_encoder=_ProbeComponent(),
                tokenizer=_ProbeComponent(),
                unet=dummy_unet,
                scheduler=dummy_sched,
                safety_checker=None,
                feature_extractor=None,
                image_encoder=None,
                requires_safety_checker=False,
            )
            return callable(probe)
        except Exception:
            return False
    if model_id == "genfusion":
        try:
            import genfusion  # noqa: F401
            import gsplat
            import torch

            return bool(
                hasattr(genfusion, "load_enhancer")
                and hasattr(gsplat, "rasterization")
                and torch.cuda.is_available()
            )
        except Exception:
            return False
    return False


# ---------------------------------------------------------------------------
# Bounded Binary PLY Header & Record Validation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlyElementSpec:
    name: str
    count: int
    properties: tuple[tuple[str, str, int, bool], ...]  # (name, struct_char, size, is_float)
    stride: int


@dataclass(frozen=True)
class PlyHeaderInfo:
    header_bytes: int
    vertex_count: int
    vertex_stride: int
    vertex_properties: tuple[tuple[str, str, int, bool], ...]
    elements: tuple[PlyElementSpec, ...]
    sh_degree: int


def parse_ply_header(
    path: Path,
    *,
    max_header_bytes: int = MAX_PLY_HEADER_BYTES,
    max_vertices: int = MAX_PLY_VERTICES,
) -> PlyHeaderInfo:
    """Parse and validate a bounded binary little-endian 3DGS PLY header."""
    with path.open("rb") as handle:
        head = handle.read(max_header_bytes + 1)

    end_token = b"end_header\n"
    crlf_token = b"end_header\r\n"
    idx_lf = head.find(end_token)
    idx_crlf = head.find(crlf_token)
    if idx_lf != -1 and (idx_crlf == -1 or idx_lf < idx_crlf):
        header_end = idx_lf + len(end_token)
    elif idx_crlf != -1:
        header_end = idx_crlf + len(crlf_token)
    else:
        raise ValueError(
            f"PLY header missing 'end_header' within {max_header_bytes} bytes"
        )

    if header_end > max_header_bytes:
        raise ValueError(f"PLY header exceeds maximum size of {max_header_bytes} bytes")

    try:
        header_text = head[:header_end].decode("ascii")
    except UnicodeDecodeError as exc:
        raise ValueError("PLY header must be valid ASCII") from exc

    lines = [ln.strip() for ln in header_text.splitlines() if ln.strip()]
    if not lines or lines[0] != "ply":
        raise ValueError("Invalid PLY header: missing 'ply' magic line")

    fmt_seen: str | None = None
    elements: list[PlyElementSpec] = []
    cur_name: str | None = None
    cur_count = 0
    cur_props: list[tuple[str, str, int, bool]] = []
    cur_prop_names: set[str] = set()

    def _flush_element() -> None:
        nonlocal cur_name, cur_count, cur_props, cur_prop_names
        if cur_name is not None:
            stride = sum(p[2] for p in cur_props)
            elements.append(PlyElementSpec(cur_name, cur_count, tuple(cur_props), stride))
            cur_name = None
            cur_count = 0
            cur_props = []
            cur_prop_names = set()

    for line in lines[1:]:
        if line == "end_header":
            break
        if line.startswith("comment ") or line == "comment" or line.startswith("obj_info "):
            continue
        tokens = line.split()
        if not tokens:
            continue
        kw = tokens[0]
        if kw == "format":
            if fmt_seen is not None:
                raise ValueError("Duplicate format line in PLY header")
            if len(tokens) != 3 or tokens[1] != "binary_little_endian" or tokens[2] != "1.0":
                raise ValueError(
                    f"Unsupported PLY format {line!r}; expected 'format binary_little_endian 1.0'"
                )
            fmt_seen = line
        elif kw == "element":
            _flush_element()
            if len(tokens) != 3:
                raise ValueError(f"Malformed PLY element line: {line!r}")
            ename = tokens[1]
            if ename != "vertex":
                raise ValueError(
                    f"Unsupported PLY element {ename!r}; only a single 'element vertex' is supported"
                )
            if elements:
                raise ValueError("Multiple PLY elements are not supported; expected single 'element vertex'")
            try:
                ecount = int(tokens[2])
            except ValueError as exc:
                raise ValueError(f"Invalid PLY element count in {line!r}") from exc
            if ecount < 0:
                raise ValueError(f"Negative PLY element count in {line!r}")
            cur_name = ename
            cur_count = ecount
            cur_props = []
            cur_prop_names = set()
        elif kw == "property":
            if cur_name is None:
                raise ValueError(f"PLY property declared before element: {line!r}")
            if len(tokens) >= 2 and tokens[1] == "list":
                raise ValueError(
                    f"List properties are not supported in binary 3DGS PLY ({line!r})"
                )
            if len(tokens) != 3:
                raise ValueError(f"Malformed PLY property line: {line!r}")
            ptype, pname = tokens[1], tokens[2]
            if pname in cur_prop_names:
                raise ValueError(f"Duplicate PLY property name {pname!r} in element {cur_name!r}")
            spec = _PLY_FLOAT32_TYPES.get(ptype)
            if spec is None:
                raise ValueError(
                    f"Unsupported PLY vertex property type {ptype!r} for {pname!r}; only float/float32 is supported"
                )
            cur_prop_names.add(pname)
            cur_props.append((pname, spec[0], spec[1], spec[2]))
        else:
            raise ValueError(f"Unsupported PLY header directive: {line!r}")

    _flush_element()

    if fmt_seen is None:
        raise ValueError("PLY header missing format declaration")

    if len(elements) != 1 or elements[0].name != "vertex":
        raise ValueError("PLY header must contain exactly one 'element vertex'")

    vertex_elem = elements[0]
    if vertex_elem.count <= 0:
        raise ValueError("PLY vertex count must be > 0")
    if vertex_elem.count > max_vertices:
        raise ValueError(f"PLY vertex count {vertex_elem.count} exceeds limit {max_vertices}")

    prop_map = {p[0]: p for p in vertex_elem.properties}
    missing = sorted(REQUIRED_3DGS_PROPERTIES - set(prop_map.keys()))
    if missing:
        raise ValueError(f"PLY missing required 3DGS vertex properties: {', '.join(missing)}")

    rest_names = [name for name in prop_map if name.startswith("f_rest_")]
    rest_indices: list[int] = []
    for name in rest_names:
        m = _F_REST_NAME_RE.match(name)
        if m is None:
            raise ValueError(f"Malformed SH rest property name {name!r}; expected canonical f_rest_<index>")
        rest_indices.append(int(m.group(1)))

    rest_count = len(rest_indices)
    if rest_count not in _SH_REST_COUNT_TO_DEGREE:
        raise ValueError(
            f"Unsupported f_rest_* count {rest_count}; expected one of {sorted(_SH_REST_COUNT_TO_DEGREE)}"
        )
    if rest_count > 0 and set(rest_indices) != set(range(rest_count)):
        raise ValueError(
            f"Non-contiguous f_rest_* indices; expected exact range 0..{rest_count - 1}"
        )
    sh_degree = _SH_REST_COUNT_TO_DEGREE[rest_count]

    return PlyHeaderInfo(
        header_bytes=header_end,
        vertex_count=vertex_elem.count,
        vertex_stride=vertex_elem.stride,
        vertex_properties=vertex_elem.properties,
        elements=tuple(elements),
        sh_degree=sh_degree,
    )


def _check_float32_buffer_finite(buf: bytes) -> bool:
    """Verify every little-endian float32 value in `buf` is finite (fast NumPy or stdlib array)."""
    try:
        import numpy as np

        return bool(np.isfinite(np.frombuffer(buf, dtype="<f4")).all())
    except ImportError:
        floats = array.array("f")
        floats.frombytes(buf)
        if sys.byteorder != "little":
            floats.byteswap()
        return all(map(math.isfinite, floats))


def validate_splat_ply_file(
    path: Path,
    *,
    max_header_bytes: int = MAX_PLY_HEADER_BYTES,
    max_vertices: int = MAX_PLY_VERTICES,
    chunk_vertices: int = PLY_VALIDATE_CHUNK_VERTICES,
) -> PlyHeaderInfo:
    """Validate binary little-endian float32 3DGS PLY header, exact size, and 100% of vertex floats."""
    info = parse_ply_header(
        path, max_header_bytes=max_header_bytes, max_vertices=max_vertices
    )
    actual_size = path.stat().st_size
    expected_size = info.header_bytes + info.vertex_count * info.vertex_stride
    if actual_size != expected_size:
        raise ValueError(
            f"PLY byte size mismatch: expected {expected_size} bytes from header, got {actual_size}"
        )

    n = info.vertex_count
    stride = info.vertex_stride
    batch_rows = max(1, int(chunk_vertices))

    with path.open("rb") as handle:
        handle.seek(info.header_bytes)
        remaining = n
        while remaining > 0:
            take = min(batch_rows, remaining)
            expected_chunk = take * stride
            buf = handle.read(expected_chunk)
            if len(buf) != expected_chunk:
                raise ValueError("Unexpected EOF while reading PLY vertex records")
            if not _check_float32_buffer_finite(buf):
                raise ValueError("PLY contains non-finite (NaN/Inf) splat attribute")
            remaining -= take

    return info


def tag_ply_copy(src_path: Path, dst_path: Path, comments: Sequence[str]) -> PlyHeaderInfo:
    """Copy a binary 3DGS PLY while inserting ASCII comment lines into the header."""
    info = parse_ply_header(src_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(dst_path.suffix + ".tmp")

    with src_path.open("rb") as src:
        raw_header = src.read(info.header_bytes).decode("ascii")
        lines = raw_header.splitlines()
        out_lines: list[str] = []
        inserted = False
        for line in lines:
            out_lines.append(line)
            if not inserted and line.startswith("format "):
                for c in comments:
                    sanitized = " ".join(str(c).splitlines()).strip()
                    if sanitized:
                        out_lines.append(f"comment {sanitized}")
                inserted = True
        new_header = ("\n".join(out_lines) + "\n").encode("ascii")

        with tmp_path.open("wb") as dst:
            dst.write(new_header)
            while True:
                chunk = src.read(1024 * 1024)
                if not chunk:
                    break
                dst.write(chunk)

    tmp_path.replace(dst_path)
    return parse_ply_header(dst_path)


# ---------------------------------------------------------------------------
# Pure-Math Geometry: Quaternions, SLERP, OpenCV Rigid Poses, Finite OBBs
# ---------------------------------------------------------------------------


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _mat3_det(r: Sequence[Sequence[float]]) -> float:
    return (
        r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0])
    )


def _mat3_transpose(r: Sequence[Sequence[float]]) -> list[list[float]]:
    return [[r[j][i] for j in range(3)] for i in range(3)]


def _mat3_mul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> list[list[float]]:
    return [
        [sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)]
        for i in range(3)
    ]


def _mat3_vec(r: Sequence[Sequence[float]], v: Sequence[float]) -> list[float]:
    return [sum(r[i][j] * v[j] for j in range(3)) for i in range(3)]


def normalize_quat_xyzw(q: Sequence[float]) -> tuple[float, float, float, float]:
    n = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    if not math.isfinite(n) or n <= 1e-12:
        raise ValueError("Quaternion has zero or non-finite norm")
    return (q[0] / n, q[1] / n, q[2] / n, q[3] / n)


def quat_xyzw_to_matrix(q: Sequence[float]) -> list[list[float]]:
    """Convert unit quaternion (x, y, z, w) to 3x3 rotation matrix."""
    x, y, z, w = normalize_quat_xyzw(q)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ]


def matrix_to_quat_xyzw(r: Sequence[Sequence[float]]) -> tuple[float, float, float, float]:
    """Convert a 3x3 proper rotation matrix to unit quaternion (x, y, z, w) via Shepperd's method."""
    m00, m01, m02 = r[0][0], r[0][1], r[0][2]
    m10, m11, m12 = r[1][0], r[1][1], r[1][2]
    m20, m21, m22 = r[2][0], r[2][1], r[2][2]
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m21 - m12) / s
        y = (m02 - m20) / s
        z = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(max(1e-12, 1.0 + m00 - m11 - m22)) * 2.0
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(max(1e-12, 1.0 + m11 - m00 - m22)) * 2.0
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = math.sqrt(max(1e-12, 1.0 + m22 - m00 - m11)) * 2.0
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s
    return normalize_quat_xyzw((x, y, z, w))


def quat_slerp_xyzw(
    q0: Sequence[float], q1: Sequence[float], t: float
) -> tuple[float, float, float, float]:
    """Shortest-arc spherical linear interpolation between two (x, y, z, w) quaternions."""
    a = normalize_quat_xyzw(q0)
    b = normalize_quat_xyzw(q1)
    dot = _dot(a, b)
    if dot < 0.0:
        b = (-b[0], -b[1], -b[2], -b[3])
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9995:
        res = tuple(a[i] + t * (b[i] - a[i]) for i in range(4))
        return normalize_quat_xyzw(res)
    theta_0 = math.acos(dot)
    sin_theta_0 = math.sin(theta_0)
    theta = theta_0 * t
    s0 = math.sin(theta_0 - theta) / sin_theta_0
    s1 = math.sin(theta) / sin_theta_0
    return normalize_quat_xyzw(tuple(s0 * a[i] + s1 * b[i] for i in range(4)))


def validate_rigid_w2c_matrix(
    raw: Any, *, ortho_tol: float = 1e-3, bottom_tol: float = 1e-5
) -> list[list[float]]:
    """Validate a row-major 4x4 rigid OpenCV worldToCamera matrix (nested 4x4 or flat 16)."""
    if not isinstance(raw, (list, tuple)):
        raise ValueError("worldToCamera must be a 4x4 list or 16-element flat list")
    if len(raw) == 16 and not isinstance(raw[0], (list, tuple)):
        rows_raw = [raw[i * 4 : (i + 1) * 4] for i in range(4)]
    elif len(raw) == 4 and all(isinstance(r, (list, tuple)) and len(r) == 4 for r in raw):
        rows_raw = list(raw)
    else:
        raise ValueError("worldToCamera must have shape 4x4 (or 16 flat floats)")

    mat: list[list[float]] = []
    for row in rows_raw:
        parsed_row: list[float] = []
        for val in row:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError("worldToCamera elements must be finite numbers")
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError("worldToCamera elements must be finite numbers")
            parsed_row.append(fval)
        mat.append(parsed_row)

    # Bottom row must be [0, 0, 0, 1].
    expected_bottom = (0.0, 0.0, 0.0, 1.0)
    for j in range(4):
        if abs(mat[3][j] - expected_bottom[j]) > bottom_tol:
            raise ValueError(f"worldToCamera bottom row must be [0, 0, 0, 1], got {mat[3]}")

    r = [mat[i][:3] for i in range(3)]
    rtr = _mat3_mul(_mat3_transpose(r), r)
    for i in range(3):
        for j in range(3):
            target = 1.0 if i == j else 0.0
            if abs(rtr[i][j] - target) > ortho_tol:
                raise ValueError("worldToCamera upper-left 3x3 rotation is not orthonormal")

    det = _mat3_det(r)
    if abs(det - 1.0) > ortho_tol:
        raise ValueError(
            f"worldToCamera upper-left 3x3 must be a proper rotation (det=+1), got det={det:.6f}"
        )

    return mat


def camera_center_from_w2c(w2c: Sequence[Sequence[float]]) -> tuple[float, float, float]:
    """Return camera world position C = -R^T t from OpenCV worldToCamera matrix."""
    r = [w2c[i][:3] for i in range(3)]
    t = [w2c[0][3], w2c[1][3], w2c[2][3]]
    rt = _mat3_transpose(r)
    neg_c = _mat3_vec(rt, t)
    return (-neg_c[0], -neg_c[1], -neg_c[2])


def w2c_from_rotation_and_center(
    r: Sequence[Sequence[float]], center: Sequence[float]
) -> list[list[float]]:
    """Build rigid 4x4 OpenCV worldToCamera matrix from rotation R and world center C."""
    rc = _mat3_vec(r, center)
    return [
        [r[0][0], r[0][1], r[0][2], -rc[0]],
        [r[1][0], r[1][1], r[1][2], -rc[1]],
        [r[2][0], r[2][1], r[2][2], -rc[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _vec_dist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _look_at_opencv_w2c(
    eye: Sequence[float], target: Sequence[float], world_up: Sequence[float] = (0.0, -1.0, 0.0)
) -> list[list[float]]:
    """Build an OpenCV worldToCamera matrix (+Z forward, +X right, +Y down) looking from eye to target."""
    fwd = [target[i] - eye[i] for i in range(3)]
    fn = math.sqrt(sum(c * c for c in fwd))
    if fn <= 1e-8:
        return [
            [1.0, 0.0, 0.0, -eye[0]],
            [0.0, 1.0, 0.0, -eye[1]],
            [0.0, 0.0, 1.0, -eye[2]],
            [0.0, 0.0, 0.0, 1.0],
        ]
    z_axis = [c / fn for c in fwd]

    def _cross(u: Sequence[float], v: Sequence[float]) -> list[float]:
        return [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ]

    # OpenCV camera down is +Y, so right = cross(down, fwd) = cross(-up, fwd) = cross(fwd, up)
    up_vec = list(world_up)
    x_axis = _cross(z_axis, up_vec)
    xn = math.sqrt(sum(c * c for c in x_axis))
    if xn <= 1e-6:
        fallback_up = [1.0, 0.0, 0.0] if abs(z_axis[0]) < 0.9 else [0.0, 0.0, 1.0]
        x_axis = _cross(z_axis, fallback_up)
        xn = math.sqrt(sum(c * c for c in x_axis))
    x_axis = [c / xn for c in x_axis]
    y_axis = _cross(z_axis, x_axis)
    yn = math.sqrt(sum(c * c for c in y_axis))
    y_axis = [c / yn for c in y_axis]
    # Ensure right-handed orthonormal R whose rows are x_axis, y_axis, z_axis.
    r = [x_axis, y_axis, z_axis]
    if _mat3_det(r) < 0:
        y_axis = [-c for c in y_axis]
        r = [x_axis, y_axis, z_axis]
    return w2c_from_rotation_and_center(r, eye)


def find_nearest_camera_index(
    target_w2c: Sequence[Sequence[float]],
    source_cameras: Sequence[dict[str, Any]],
) -> int:
    """Find index of nearest source camera by center distance with forward-direction tie-break."""
    if not source_cameras:
        raise ValueError("source_cameras must be non-empty")
    tc = camera_center_from_w2c(target_w2c)
    t_fwd = target_w2c[2][:3]

    best_idx = 0
    best_score = float("inf")
    for idx, cam in enumerate(source_cameras):
        sc = camera_center_from_w2c(cam["worldToCamera"])
        dist = _vec_dist(tc, sc)
        s_fwd = cam["worldToCamera"][2][:3]
        cos_ang = min(1.0, max(-1.0, _dot(t_fwd, s_fwd)))
        # Center distance dominates; angular divergence breaks ties smoothly.
        score = dist + 0.05 * (1.0 - cos_ang)
        if score < best_score:
            best_score = score
            best_idx = idx
    return best_idx


def build_fill_angles_trajectories(
    source_cameras: Sequence[dict[str, Any]],
    target_cameras: Sequence[dict[str, Any]],
    rounds: Sequence[float] = (1.0 / 3.0, 2.0 / 3.0, 1.0),
) -> list[list[dict[str, Any]]]:
    """Build progressive 2-3 round arcs (33% -> 66% -> 100%) via linear center interp + SLERP.

    Returns a list of rounds, where each round contains candidate camera dicts with:
      id, roundIndex, fraction, worldToCamera, width, height, fx, fy, cx, cy,
      nearestRefIndex, targetId.
    """
    if not source_cameras:
        raise ValueError("fill_angles trajectories require at least one solved source camera")
    if not target_cameras:
        raise ValueError("fill_angles trajectories require targetCameras")

    pairs: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
    for tgt in target_cameras:
        ref_idx = find_nearest_camera_index(tgt["worldToCamera"], source_cameras)
        pairs.append((ref_idx, source_cameras[ref_idx], tgt))

    round_lists: list[list[dict[str, Any]]] = []
    for r_idx, frac in enumerate(rounds):
        frac_clamped = min(1.0, max(0.0, float(frac)))
        round_cams: list[dict[str, Any]] = []
        for ref_idx, src, tgt in pairs:
            c_src = camera_center_from_w2c(src["worldToCamera"])
            c_tgt = camera_center_from_w2c(tgt["worldToCamera"])
            c_interp = tuple(
                (1.0 - frac_clamped) * c_src[i] + frac_clamped * c_tgt[i] for i in range(3)
            )
            q_src = matrix_to_quat_xyzw([src["worldToCamera"][i][:3] for i in range(3)])
            q_tgt = matrix_to_quat_xyzw([tgt["worldToCamera"][i][:3] for i in range(3)])
            q_interp = quat_slerp_xyzw(q_src, q_tgt, frac_clamped)
            r_interp = quat_xyzw_to_matrix(q_interp)
            w2c = w2c_from_rotation_and_center(r_interp, c_interp)
            round_cams.append(
                {
                    "id": f"{tgt['id']}_r{r_idx + 1}",
                    "targetId": tgt["id"],
                    "roundIndex": r_idx,
                    "fraction": frac_clamped,
                    "worldToCamera": w2c,
                    "width": int(tgt["width"]),
                    "height": int(tgt["height"]),
                    "fx": float(tgt["fx"]),
                    "fy": float(tgt["fy"]),
                    "cx": float(tgt["cx"]),
                    "cy": float(tgt["cy"]),
                    "nearestRefIndex": ref_idx,
                }
            )
        round_lists.append(round_cams)
    return round_lists


def build_repair_candidate_cameras(
    source_cameras: Sequence[dict[str, Any]],
    *,
    surface_constraints: Sequence[dict[str, Any]] = (),
    max_candidates: int = 24,
) -> list[dict[str, Any]]:
    """Build perturbed/interpolated candidate views for repair_artifacts / water_reflective / sky_outpaint."""
    if not source_cameras:
        return []

    candidates: list[dict[str, Any]] = []
    n = len(source_cameras)

    # 1. Surface-constraint grazing & overhead views aimed at tagged water/glass OBBs.
    for c_idx, constraint in enumerate(surface_constraints):
        if len(candidates) >= max_candidates:
            break
        center = constraint["center"]
        hx, hz = constraint["halfExtentsXZ"]
        radius = max(1.0, math.sqrt(hx * hx + hz * hz))
        r_obb = quat_xyzw_to_matrix(constraint["rotationXYZW"])
        # Local Y is surface normal; X/Z span footprint.
        normal = [r_obb[0][1], r_obb[1][1], r_obb[2][1]]
        u_axis = [r_obb[0][0], r_obb[1][0], r_obb[2][0]]

        # Pick nearest real camera to inherit intrinsics and reference conditioning.
        best_ref = min(
            range(n),
            key=lambda i: _vec_dist(camera_center_from_w2c(source_cameras[i]["worldToCamera"]), center),
        )
        ref_cam = source_cameras[best_ref]
        ref_center = camera_center_from_w2c(ref_cam["worldToCamera"])
        # Orient normal toward the side the real camera sits on.
        to_ref = [ref_center[i] - center[i] for i in range(3)]
        side = 1.0 if _dot(to_ref, normal) >= 0.0 else -1.0
        n_dir = [side * c for c in normal]

        for k, (elev, horiz) in enumerate(((0.45, 1.15), (0.95, 0.65), (0.35, -1.15))):
            if len(candidates) >= max_candidates:
                break
            eye = [
                center[i] + n_dir[i] * (radius * elev) + u_axis[i] * (radius * horiz)
                for i in range(3)
            ]
            w2c = _look_at_opencv_w2c(eye, center, world_up=n_dir)
            nearest = find_nearest_camera_index(w2c, source_cameras)
            candidates.append(
                {
                    "id": f"surface_{c_idx}_{k}",
                    "roundIndex": 0,
                    "fraction": 1.0,
                    "worldToCamera": w2c,
                    "width": int(ref_cam["width"]),
                    "height": int(ref_cam["height"]),
                    "fx": float(ref_cam["fx"]),
                    "fy": float(ref_cam["fy"]),
                    "cx": float(ref_cam["cx"]),
                    "cy": float(ref_cam["cy"]),
                    "nearestRefIndex": nearest,
                }
            )

    # 2. Interpolated midpoint views between strided camera pairs across the capture.
    remaining = max(0, max_candidates - len(candidates))
    if remaining > 0 and n >= 2:
        stride = max(1, (n - 1) // remaining)
        for i in range(0, n - 1, stride):
            if len(candidates) >= max_candidates:
                break
            a = source_cameras[i]
            b = source_cameras[min(n - 1, i + 1)]
            ca = camera_center_from_w2c(a["worldToCamera"])
            cb = camera_center_from_w2c(b["worldToCamera"])
            c_mid = tuple(0.5 * (ca[j] + cb[j]) for j in range(3))
            qa = matrix_to_quat_xyzw([a["worldToCamera"][j][:3] for j in range(3)])
            qb = matrix_to_quat_xyzw([b["worldToCamera"][j][:3] for j in range(3)])
            r_mid = quat_xyzw_to_matrix(quat_slerp_xyzw(qa, qb, 0.5))
            w2c = w2c_from_rotation_and_center(r_mid, c_mid)
            candidates.append(
                {
                    "id": f"interp_{i:04d}",
                    "roundIndex": 0,
                    "fraction": 0.5,
                    "worldToCamera": w2c,
                    "width": int(a["width"]),
                    "height": int(a["height"]),
                    "fx": float(a["fx"]),
                    "fy": float(a["fy"]),
                    "cx": float(a["cx"]),
                    "cy": float(a["cy"]),
                    "nearestRefIndex": i,
                }
            )
    elif remaining > 0 and n == 1:
        a = source_cameras[0]
        candidates.append(
            {
                "id": "interp_0000",
                "roundIndex": 0,
                "fraction": 0.0,
                "worldToCamera": [list(row) for row in a["worldToCamera"]],
                "width": int(a["width"]),
                "height": int(a["height"]),
                "fx": float(a["fx"]),
                "fy": float(a["fy"]),
                "cx": float(a["cx"]),
                "cy": float(a["cy"]),
                "nearestRefIndex": 0,
            }
        )

    return candidates


def point_in_surface_obb(
    point: Sequence[float],
    constraint: dict[str, Any],
    meters_per_source_unit: float,
) -> tuple[bool, float]:
    """Return (inside_obb_band, signed_local_y_distance_in_source_units) for a 3D point.

    Constraint local axes:
      - X, Z: finite surface footprint bounded by [-hx, +hx] x [-hz, +hz] (in source units)
      - Y: surface normal bounded by ±(thicknessMeters / metersPerSourceUnit)
    """
    if meters_per_source_unit <= 0.0 or not math.isfinite(meters_per_source_unit):
        raise ValueError("metersPerSourceUnit must be a finite positive float")
    center = constraint["center"]
    r_obb = quat_xyzw_to_matrix(constraint["rotationXYZW"])
    rt = _mat3_transpose(r_obb)
    rel = [point[i] - center[i] for i in range(3)]
    local = _mat3_vec(rt, rel)
    hx, hz = float(constraint["halfExtentsXZ"][0]), float(constraint["halfExtentsXZ"][1])
    half_thick = float(constraint["thicknessMeters"]) / float(meters_per_source_unit)
    inside = (
        abs(local[0]) <= hx
        and abs(local[2]) <= hz
        and abs(local[1]) <= half_thick
    )
    return inside, local[1]


def mask_points_in_surface_obb(
    points: Sequence[Sequence[float]],
    constraint: dict[str, Any],
    meters_per_source_unit: float,
) -> tuple[list[bool], list[float]]:
    """Evaluate finite-footprint OBB membership and signed plane distance for a sequence of points."""
    mask: list[bool] = []
    signed_y: list[float] = []
    for pt in points:
        inside, dist_y = point_in_surface_obb(pt, constraint, meters_per_source_unit)
        mask.append(inside)
        signed_y.append(dist_y)
    return mask, signed_y


def compute_alpha_void_fraction(
    alpha_values: Sequence[float], *, alpha_threshold: float = 0.5
) -> float:
    """Detect missing geometry strictly from accumulated alpha < threshold (never black RGB)."""
    if not alpha_values:
        return 0.0
    void_count = sum(1 for a in alpha_values if float(a) < alpha_threshold)
    return void_count / len(alpha_values)


def split_holdout_indices(num_frames: int, holdout_stride: int = 8) -> tuple[list[int], list[int]]:
    """Deterministically split frame indices into (train_indices, holdout_indices)."""
    if num_frames <= 0:
        return [], []
    if num_frames < holdout_stride:
        return list(range(num_frames)), []
    holdout = [i for i in range(num_frames) if i % holdout_stride == 0]
    train = [i for i in range(num_frames) if i % holdout_stride != 0]
    if not train:
        return list(range(num_frames)), []
    return train, holdout


def should_use_real_view(
    global_step_index: int,
    anchor_real_view_weight: float,
    *,
    has_enhanced_views: bool = True,
) -> bool:
    """Continuous deterministic Bresenham schedule across rounds.

    Ensures even short rounds (e.g. 50 steps at anchorRealViewWeight=0.7) spend the exact
    configured fraction of steps on enhanced frames instead of starving them.
    """
    if not has_enhanced_views:
        return True
    w = min(1.0, max(0.0, float(anchor_real_view_weight)))
    if w <= 0.0:
        return False
    if w >= 1.0:
        return True
    k = max(0, int(global_step_index))
    return math.floor((k + 1) * w + 1e-12) > math.floor(k * w + 1e-12)


def select_distill_view_step(
    global_step_index: int,
    real_step_idx: int,
    enhanced_step_idx: int,
    *,
    num_real_views: int,
    num_enhanced_views: int,
    anchor_real_view_weight: float,
) -> tuple[bool, int, int, int]:
    """Select (use_real, view_index, next_real_step_idx, next_enhanced_step_idx) with independent counters.

    Using independent `real_step_idx` and `enhanced_step_idx` counters guarantees uniform coverage
    across all enhanced target views regardless of GCD between the Bresenham schedule period and
    the number of target pins (e.g. 5 target pins at anchorRealViewWeight=0.7 over 500 steps hit
    every pin exactly 30 times).
    """
    use_real = should_use_real_view(
        global_step_index,
        anchor_real_view_weight,
        has_enhanced_views=(num_enhanced_views > 0),
    )
    if use_real:
        view_idx = real_step_idx % max(1, int(num_real_views))
        return True, view_idx, real_step_idx + 1, enhanced_step_idx
    view_idx = enhanced_step_idx % max(1, int(num_enhanced_views))
    return False, view_idx, real_step_idx, enhanced_step_idx + 1


# ---------------------------------------------------------------------------
# Pluggable Refine Enhancer Interface & Registry
# ---------------------------------------------------------------------------


class RefineEnhancer(ABC):
    """Pluggable single-view/reference-conditioned enhancer seam for CUDA refine."""

    model_id: str = ""
    license: str = "commercial"

    @abstractmethod
    def load(self, device: str = "cuda", dtype: str = "bfloat16") -> None:
        """Load enhancer weights onto GPU for Phase B."""

    @abstractmethod
    def enhance_view(
        self,
        rendered_image: Any,
        reference_image: Any | None = None,
        alpha_map: Any | None = None,
        *,
        mode: str = "repair_artifacts",
        strength: str = "balanced",
        prompt: str | None = None,
    ) -> Any:
        """Enhance one rendered candidate view (PIL Image -> PIL Image)."""

    @abstractmethod
    def unload(self) -> None:
        """Unload weights and free GPU VRAM before Phase C."""


class DifixRefEnhancer(RefineEnhancer):
    """Opt-in NVIDIA Difix3D+ (`nvidia/difix_ref`, non-commercial) bf16 enhancer."""

    model_id = "difix_ref"
    license = "non-commercial"
    repo_id = "nvidia/difix_ref"
    hf_revision = DIFIX_REF_HF_REVISION

    def __init__(self, repo_id: str | None = None, hf_revision: str | None = None) -> None:
        self.repo_id = repo_id or self.repo_id
        self.hf_revision = resolve_difix_ref_revision(hf_revision)
        self._pipe: Any = None
        self._device: str = "cuda"

    def load(
        self,
        device: str = "cuda",
        dtype: str = "bfloat16",
        *,
        low_vram: bool = False,
    ) -> None:
        import torch

        pipeline_cls = get_difix_pipeline_class()
        torch_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float16
        self._device = device
        self._pipe = pipeline_cls.from_pretrained(
            self.repo_id,
            revision=self.hf_revision,
            trust_remote_code=True,
            torch_dtype=torch_dtype,
        )
        self._pipe.to(device)
        if low_vram:
            for attr in ("enable_attention_slicing", "enable_vae_slicing", "enable_vae_tiling"):
                fn = getattr(self._pipe, attr, None)
                if callable(fn):
                    try:
                        fn()
                    except Exception:
                        pass
        if hasattr(self._pipe, "set_progress_bar_config"):
            self._pipe.set_progress_bar_config(disable=True)

    def enhance_view(
        self,
        rendered_image: Any,
        reference_image: Any | None = None,
        alpha_map: Any | None = None,
        *,
        mode: str = "repair_artifacts",
        strength: str = "balanced",
        prompt: str | None = None,
    ) -> Any:
        if self._pipe is None:
            raise RuntimeError("DifixRefEnhancer.load() must be called before enhance_view()")
        import torch

        default_prompts = {
            "repair_artifacts": "remove degradation and floating artifacts, preserve scene details",
            "water_reflective": "remove water surface floaters and reconstruct coherent reflections",
            "fill_angles": "remove degradation and complete missing regions consistently with reference view",
            "sky_outpaint": "clean sky horizon and remove floating sky artifacts",
        }
        text_prompt = prompt or default_prompts.get(mode, default_prompts["repair_artifacts"])
        timestep_map = {"conservative": 150, "balanced": 199, "aggressive": 249}
        timestep = timestep_map.get(strength, 199)

        call_kwargs: dict[str, Any] = {
            "prompt": text_prompt,
            "image": rendered_image,
            "num_inference_steps": 1,
            "timesteps": [timestep],
            "guidance_scale": 0.0,
        }
        if reference_image is not None:
            call_kwargs["ref_image"] = reference_image

        with torch.inference_mode():
            out = self._pipe(**call_kwargs)
        images = getattr(out, "images", out)
        return images[0] if isinstance(images, (list, tuple)) else images

    def unload(self) -> None:
        pipe = self._pipe
        self._pipe = None
        if pipe is not None:
            try:
                pipe.to("cpu")
            except Exception:
                pass
            del pipe
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


class GenFusionEnhancer(RefineEnhancer):
    """Commercial/MIT enhancer registry seam (e.g. GenFusion)."""

    model_id = "genfusion"
    license = "commercial"

    def __init__(self) -> None:
        self._model: Any = None

    def load(self, device: str = "cuda", dtype: str = "bfloat16") -> None:
        try:
            import genfusion  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Enhancer 'genfusion' is not installed on this worker. "
                "Install the MIT GenFusion weights/package or select an installed model."
            ) from exc
        self._model = genfusion.load_enhancer(device=device, dtype=dtype)

    def enhance_view(
        self,
        rendered_image: Any,
        reference_image: Any | None = None,
        alpha_map: Any | None = None,
        *,
        mode: str = "repair_artifacts",
        strength: str = "balanced",
        prompt: str | None = None,
    ) -> Any:
        if self._model is None:
            raise RuntimeError("GenFusionEnhancer.load() must be called before enhance_view()")
        return self._model.enhance(
            rendered_image,
            reference_image=reference_image,
            alpha_map=alpha_map,
            mode=mode,
            strength=strength,
        )

    def unload(self) -> None:
        model = self._model
        self._model = None
        if model is not None:
            del model
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


ENHANCER_REGISTRY: dict[str, type[RefineEnhancer]] = {
    "difix_ref": DifixRefEnhancer,
    "genfusion": GenFusionEnhancer,
}


def create_enhancer(model_id: str) -> RefineEnhancer:
    cls = ENHANCER_REGISTRY.get(model_id)
    if cls is None:
        raise ValueError(f"No CUDA refine enhancer registered for model {model_id!r}")
    return cls()


# ---------------------------------------------------------------------------
# Sequential Phase Orchestrator (24 GB L4 VRAM-Safe, Testable Without GPU)
# ---------------------------------------------------------------------------


def clear_cuda_cache() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def reset_cuda_peak_memory_stats() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def get_cuda_vram_stats() -> dict[str, int]:
    """Return current & peak CUDA memory_allocated() / memory_reserved() bytes."""
    try:
        import torch

        if torch.cuda.is_available():
            return {
                "allocatedBytes": int(torch.cuda.memory_allocated()),
                "peakAllocatedBytes": int(torch.cuda.max_memory_allocated()),
                "reservedBytes": int(torch.cuda.memory_reserved()),
            }
    except Exception:
        pass
    return {"allocatedBytes": 0, "peakAllocatedBytes": 0, "reservedBytes": 0}


def is_oom_error(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    if "outofmemory" in name:
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


def run_with_oom_resolution_backoff(
    fn: Callable[[int], Any],
    *,
    initial_resolution: int,
    min_resolution: int = 512,
    on_backoff: Callable[[int, int], None] | None = None,
    fallback_fn: Callable[[int], Any] | None = None,
    on_fallback: Callable[[int], None] | None = None,
    clear_cache: Callable[[], None] = clear_cuda_cache,
) -> tuple[Any, int]:
    """Run a GPU step, halving working resolution down to `min_resolution` on OOM,
    then optionally attempting a smaller-active-region / chunked-camera fallback before failing cleanly.

    CRITICAL: Exits the `try/except` block completely (clearing the exception & traceback) BEFORE
    calling `clear_cache()` and BEFORE retrying or calling `fallback_fn`, so Python exception frames
    never keep local GPU tensors from the failed attempt alive across retries.
    """
    res = max(min_resolution, int(initial_resolution))
    while True:
        oom_hit = False
        oom_msg = ""
        try:
            return fn(res), res
        except Exception as exc:
            if not is_oom_error(exc):
                raise
            oom_hit = True
            oom_msg = str(exc)
            exc.__traceback__ = None
            del exc

        # Exception block has exited: active frame references are gone; now reclaim VRAM/objects.
        if oom_hit:
            clear_cache()
            next_res = max(min_resolution, res // 2)
            if next_res < res:
                if on_backoff is not None:
                    on_backoff(res, next_res)
                res = next_res
                continue

            if fallback_fn is None:
                raise RuntimeError(
                    f"CUDA out of memory even at minimum resolution {res}px; "
                    f"aborting cleanly without truncating parent splats ({oom_msg})"
                )

            if on_fallback is not None:
                on_fallback(res)

            fb_oom_hit = False
            fb_oom_msg = ""
            try:
                return fallback_fn(res), res
            except Exception as fb_exc:
                if not is_oom_error(fb_exc):
                    raise
                fb_oom_hit = True
                fb_oom_msg = str(fb_exc)
                fb_exc.__traceback__ = None
                del fb_exc

            if fb_oom_hit:
                clear_cache()
                raise RuntimeError(
                    f"CUDA out of memory even at minimum resolution {res}px and "
                    "smaller-active-region/chunked-camera fallback; "
                    f"aborting cleanly without truncating parent splats ({fb_oom_msg})"
                )


def reconcile_matched_holdout_eval(
    *,
    baseline_psnr: float | None,
    baseline_config: tuple[int, bool],
    eval_post: Callable[[int, bool], tuple[float | None, tuple[int, bool]]],
    eval_baseline_at: Callable[[int, bool], tuple[float | None, tuple[int, bool]]],
    on_reeval_baseline: Callable[[tuple[int, bool], tuple[int, bool]], None] | None = None,
) -> tuple[float | None, float | None, tuple[int, bool]]:
    """Run post-refine holdout evaluation and guarantee apples-to-apples baseline comparison.

    If OOM backoff changed evaluation resolution or chunked-camera subset during training or
    post-refine evaluation, re-evaluates baseline at the exact post-refine `(resolution, chunked)`
    config (and if baseline itself backs off further, re-evaluates post-refine at that final config)
    so `refined_psnr - baseline_psnr` always compares identical resolution and camera subset.
    """
    refined_psnr, post_cfg = eval_post(baseline_config[0], baseline_config[1])
    if refined_psnr is None or baseline_psnr is None:
        return baseline_psnr, refined_psnr, post_cfg

    matched_base_cfg = baseline_config
    for _ in range(3):
        if post_cfg == matched_base_cfg:
            return baseline_psnr, refined_psnr, post_cfg
        if on_reeval_baseline is not None:
            on_reeval_baseline(matched_base_cfg, post_cfg)
        baseline_psnr, matched_base_cfg = eval_baseline_at(post_cfg[0], post_cfg[1])
        if baseline_psnr is None:
            return None, refined_psnr, post_cfg
        if matched_base_cfg == post_cfg:
            return baseline_psnr, refined_psnr, post_cfg
        refined_psnr, post_cfg = eval_post(matched_base_cfg[0], matched_base_cfg[1])
        if refined_psnr is None:
            return baseline_psnr, None, post_cfg

    # Suppress mismatched delta rather than returning apples-to-oranges PSNR metrics.
    if matched_base_cfg != post_cfg:
        return None, None, post_cfg
    return baseline_psnr, refined_psnr, post_cfg


def execute_sequential_refine_rounds(
    *,
    rounds_candidates: Sequence[Sequence[dict[str, Any]]],
    render_phase: Callable[[int, Sequence[dict[str, Any]]], list[dict[str, Any]]],
    enhance_phase: Callable[[int, list[dict[str, Any]]], list[dict[str, Any]]],
    distill_phase: Callable[[int, list[dict[str, Any]]], dict[str, Any]],
    clear_cache: Callable[[], None] = clear_cuda_cache,
    is_cancelled: Callable[[], bool] | None = None,
) -> list[dict[str, Any]]:
    """Execute strict sequential Phase A (Render) -> free -> Phase B (Enhance) -> free -> Phase C (Distill).

    Ensures zero GPU co-residency between the rasterizer/optimizer and the diffusion enhancer.
    """
    round_summaries: list[dict[str, Any]] = []
    for round_idx, candidates in enumerate(rounds_candidates):
        if is_cancelled is not None and is_cancelled():
            break

        # Phase A: Render candidate views + alpha maps to disk, then release VRAM cache.
        rendered_records = render_phase(round_idx, candidates)
        clear_cache()
        if is_cancelled is not None and is_cancelled():
            break

        # Phase B: Load enhancer independently, enhance to disk, unload & release VRAM cache.
        enhanced_records = enhance_phase(round_idx, rendered_records)
        clear_cache()
        if is_cancelled is not None and is_cancelled():
            break

        # Phase C: Anchored gsplat distillation + OBB regularization + preview emission.
        summary = distill_phase(round_idx, enhanced_records)
        clear_cache()
        round_summaries.append(summary)

    return round_summaries


# ---------------------------------------------------------------------------
# Direct PLY <-> gsplat Parameter Tensor I/O (Preserves Exact World Space & SH)
# ---------------------------------------------------------------------------


def load_ply_to_gsplat_params(
    ply_path: Path, *, device: str = "cpu"
) -> tuple[dict[str, Any], int]:
    """Load binary little-endian 3DGS PLY directly into torch tensors without touching world space."""
    import numpy as np
    import torch

    info = validate_splat_ply_file(ply_path)
    dtype_fields: list[tuple[str, str]] = []
    np_map = {
        "b": "<i1",
        "B": "<u1",
        "h": "<i2",
        "H": "<u2",
        "i": "<i4",
        "I": "<u4",
        "f": "<f4",
        "d": "<f8",
    }
    for pname, schar, _, _ in info.vertex_properties:
        dtype_fields.append((pname, np_map[schar]))
    v_dtype = np.dtype(dtype_fields)

    vertex_offset = info.header_bytes
    for elem in info.elements:
        if elem.name == "vertex":
            break
        vertex_offset += elem.count * elem.stride

    with ply_path.open("rb") as handle:
        handle.seek(vertex_offset)
        raw = np.fromfile(handle, dtype=v_dtype, count=info.vertex_count)

    n = info.vertex_count
    means = np.stack([raw["x"], raw["y"], raw["z"]], axis=1).astype(np.float32)
    scales = np.stack([raw["scale_0"], raw["scale_1"], raw["scale_2"]], axis=1).astype(np.float32)
    quats = np.stack([raw["rot_0"], raw["rot_1"], raw["rot_2"], raw["rot_3"]], axis=1).astype(np.float32)
    opacities = raw["opacity"].astype(np.float32).reshape(n)
    sh0 = np.stack([raw["f_dc_0"], raw["f_dc_1"], raw["f_dc_2"]], axis=1).astype(np.float32).reshape(n, 1, 3)

    sh_rest_cols = [name for name, _, _, _ in info.vertex_properties if name.startswith("f_rest_")]
    expected_rest = 3 * ((info.sh_degree + 1) ** 2 - 1)
    if expected_rest > 0 and len(sh_rest_cols) >= expected_rest:
        rest_sorted = sorted(sh_rest_cols, key=lambda s: int(s.split("_")[-1]))[:expected_rest]
        rest_flat = np.stack([raw[c] for c in rest_sorted], axis=1).astype(np.float32)
        # Standard 3DGS PLY stores f_rest in channel-major order (3, K) -> transpose to (N, K, 3).
        k_rest = expected_rest // 3
        sh_n = rest_flat.reshape(n, 3, k_rest).transpose(0, 2, 1).copy()
    else:
        sh_n = np.zeros((n, 0, 3), dtype=np.float32)

    params = {
        "means": torch.tensor(means, dtype=torch.float32, device=device),
        "scales": torch.tensor(scales, dtype=torch.float32, device=device),
        "quats": torch.tensor(quats, dtype=torch.float32, device=device),
        "opacities": torch.tensor(opacities, dtype=torch.float32, device=device),
        "sh0": torch.tensor(sh0, dtype=torch.float32, device=device),
        "shN": torch.tensor(sh_n, dtype=torch.float32, device=device),
    }
    return params, info.sh_degree


def save_gsplat_params_to_ply(
    output_path: Path,
    params: dict[str, Any],
    sh_degree: int,
) -> int:
    """Write full-quality binary little-endian 3DGS PLY in exact parent world space & SH degree."""
    import numpy as np

    def _to_np(t: Any) -> np.ndarray:
        if hasattr(t, "detach"):
            t = t.detach().cpu().numpy()
        return np.asarray(t, dtype=np.float32)

    means = _to_np(params["means"])
    scales = _to_np(params["scales"])
    quats = _to_np(params["quats"])
    opacities = _to_np(params["opacities"]).reshape(-1)
    sh0 = _to_np(params["sh0"]).reshape(-1, 3)
    sh_n = _to_np(params["shN"])

    n = means.shape[0]
    q_norm = np.linalg.norm(quats, axis=1, keepdims=True)
    quats = quats / np.clip(q_norm, 1e-8, None)

    expected_k = (sh_degree + 1) ** 2 - 1
    if expected_k > 0 and sh_n.ndim == 3 and sh_n.shape[1] >= expected_k:
        # (N, K, 3) -> channel-major (N, 3, K) -> (N, 3*K) matching standard 3DGS PLY layout.
        rest_flat = sh_n[:, :expected_k, :].transpose(0, 2, 1).reshape(n, 3 * expected_k)
        rest_count = 3 * expected_k
    else:
        rest_flat = np.zeros((n, 0), dtype=np.float32)
        rest_count = 0

    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {n}",
        "property float x",
        "property float y",
        "property float z",
        "property float f_dc_0",
        "property float f_dc_1",
        "property float f_dc_2",
    ]
    for i in range(rest_count):
        header_lines.append(f"property float f_rest_{i}")
    header_lines.extend(
        [
            "property float opacity",
            "property float scale_0",
            "property float scale_1",
            "property float scale_2",
            "property float rot_0",
            "property float rot_1",
            "property float rot_2",
            "property float rot_3",
            "end_header",
        ]
    )
    header_bytes = ("\n".join(header_lines) + "\n").encode("ascii")

    total_cols = 14 + rest_count
    packed = np.empty((n, total_cols), dtype="<f4")
    packed[:, 0:3] = means
    packed[:, 3:6] = sh0
    col = 6
    if rest_count > 0:
        packed[:, col : col + rest_count] = rest_flat
        col += rest_count
    packed[:, col] = opacities
    packed[:, col + 1 : col + 4] = scales
    packed[:, col + 4 : col + 8] = quats

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with tmp_path.open("wb") as handle:
        handle.write(header_bytes)
        handle.write(packed.tobytes())
    tmp_path.replace(output_path)
    return int(n)


# ---------------------------------------------------------------------------
# Surface Plane Regularization Loss (PyTorch)
# ---------------------------------------------------------------------------


def compute_surface_obb_plane_loss(
    means: Any,
    opacities: Any,
    surface_constraints: Sequence[dict[str, Any]],
    meters_per_source_unit: float | None,
) -> Any:
    """Compute finite-footprint OBB planar regularization loss inside ±thicknessMeters band."""
    import torch

    if not surface_constraints or not meters_per_source_unit:
        return means.new_zeros(())

    total_loss = means.new_zeros(())
    matched_constraints = 0
    alpha = torch.sigmoid(opacities).detach()

    for constraint in surface_constraints:
        center = torch.tensor(constraint["center"], dtype=means.dtype, device=means.device)
        r_obb = torch.tensor(
            quat_xyzw_to_matrix(constraint["rotationXYZW"]),
            dtype=means.dtype,
            device=means.device,
        )
        hx = float(constraint["halfExtentsXZ"][0])
        hz = float(constraint["halfExtentsXZ"][1])
        half_thick = float(constraint["thicknessMeters"]) / float(meters_per_source_unit)

        # local = (means - center) @ R_obb  (since R_obb^T @ v == v^T @ R_obb for row vectors)
        local = (means - center[None, :]) @ r_obb
        in_obb = (
            (local[:, 0].abs() <= hx)
            & (local[:, 2].abs() <= hz)
            & (local[:, 1].abs() <= half_thick)
            & (alpha >= 0.05)
        )
        if torch.any(in_obb):
            dist_y = local[in_obb, 1]
            weights = alpha[in_obb]
            total_loss = total_loss + ((dist_y * dist_y) * weights).mean()
            matched_constraints += 1

    if matched_constraints == 0:
        return means.new_zeros(())
    return total_loss / float(matched_constraints)
