"""
VOID pipeline assembly and inference utilities.

Handles loading CogVideoX-Fun components from local model files and
running Pass 1 (base inpainting) and Pass 2 (warped-noise refinement) inference.
"""

import os
import json
import sys
import torch
import numpy as np
import torch.nn.functional as F
from pathlib import Path
from typing import Optional, Tuple

from safetensors.torch import load_file

# Ensure videox_fun is importable from this package
_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
if _PKG_DIR not in sys.path:
    sys.path.insert(0, _PKG_DIR)

from videox_fun.models import AutoencoderKLCogVideoX, CogVideoXTransformer3DModel
from videox_fun.pipeline import CogVideoXFunInpaintPipeline
from videox_fun.utils.fp8_optimization import convert_weight_dtype_wrapper
from transformers import T5EncoderModel, T5Tokenizer, T5Config
from diffusers import CogVideoXDDIMScheduler

CONFIGS_DIR = os.path.join(_PKG_DIR, "configs")

# HuggingFace repo references (for error messages only — no auto-download)
_VOID_HF_REPO = "https://huggingface.co/netflix/void-model"
_VAE_HF_REPO  = "https://huggingface.co/alibaba-pai/CogVideoX-Fun-V1.5-5b-InP"
_T5_HF_REPO   = "https://huggingface.co/Comfy-Org/flux1-dev/blob/main/t5xxl_fp8_e4m3fn.safetensors"

# Default negative prompt used in the VOID paper
NEGATIVE_PROMPT_DEFAULT = (
    "The video is not of a high quality, it has a low resolution. "
    "Watermark present in each frame. The background is solid. "
    "Strange body and strange trajectory. Distortion. "
)

# T5-v1_1-XXL architecture config (matches CogVideoX-Fun text encoder)
_T5_CONFIG = {
    "d_model": 4096,
    "d_ff": 10240,
    "d_kv": 64,
    "num_heads": 64,
    "num_layers": 24,
    "relative_attention_num_buckets": 32,
    "relative_attention_max_distance": 128,
    "feed_forward_proj": "gated-gelu",
    "is_gated_act": True,
    "dense_act_fn": "gelu_new",
    "vocab_size": 32128,
    "classifier_dropout": 0.0,
    "dropout_rate": 0.1,
}

_FP8_DTYPES = set()
try:
    _FP8_DTYPES.add(torch.float8_e4m3fn)
    _FP8_DTYPES.add(torch.float8_e5m2)
except AttributeError:
    pass  # older PyTorch without fp8 support


_TRAINED_WINDOW = 85   # temporal window size the model was trained with
_MAX_FRAMES     = 197  # hard ceiling for CogVideoX temporal VAE

# RoPE spatial bounds from transformer_config.json:
#   sample_height=60, sample_width=90, patch_size=2, VAE spatial factor=8
#   base_size_height = 60 // 2 = 30 patches  →  max pixel H = 30 × 16 = 480
#   base_size_width  = 90 // 2 = 45 patches  →  max pixel W = 45 × 16 = 720
# Exceeding these bounds causes a shape mismatch in get_3d_rotary_pos_embed
# ("slice" mode silently caps freqs, then expand uses the larger grid_size).
_MAX_SPATIAL_H = 480
_MAX_SPATIAL_W = 720


def snap_to_valid_dims(height: int, width: int) -> tuple:
    """
    Scale video dimensions to fit within CogVideoX-Fun V1.5 RoPE bounds,
    then round DOWN to the nearest multiple of 16.

    The training config (sample_height=60, sample_width=90, patch_size=2)
    limits the maximum RoPE grid to 30×45 patches, which corresponds to a
    maximum pixel resolution of 480×720.  Inputs larger than this cause a
    tensor shape mismatch in get_3d_rotary_pos_embed.  We scale down
    proportionally (preserving aspect ratio) before snapping to multiples of 16.
    """
    scale = min(_MAX_SPATIAL_H / height, _MAX_SPATIAL_W / width, 1.0)
    h = max(int(height * scale) // 16 * 16, 16)
    w = max(int(width  * scale) // 16 * 16, 16)
    return h, w


def snap_to_valid_frames(num_frames: int) -> int:
    """
    Trim frame count DOWN to the nearest value that satisfies (n−1) % 4 == 0.
    Capped at _TRAINED_WINDOW (85) — the model's temporal window size.
    Minimum is 5 frames.
    """
    n = min(num_frames, _TRAINED_WINDOW)
    n = max(((n - 1) // 4) * 4 + 1, 5)
    return n


def _load_json(path: str) -> dict:
    with open(path, "r") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Component loaders
# ---------------------------------------------------------------------------

def load_transformer(
    checkpoint_path: str,
    weight_dtype: torch.dtype = torch.bfloat16,
    use_vae_mask: bool = True,
) -> CogVideoXTransformer3DModel:
    """
    Load the VOID transformer from a local .safetensors checkpoint.

    The base architecture is CogVideoX-Fun-V1.5-5b-InP. The VOID checkpoint
    replaces the transformer weights with fine-tuned inpainting weights.

    Args:
        checkpoint_path: Path to void_pass1.safetensors or void_pass2.safetensors.
        weight_dtype: Compute dtype for the transformer.
        use_vae_mask: If True, extends in_channels from 32 → 48 to accept
                      a VAE-encoded mask as additional conditioning channels.
                      Must match how the checkpoint was trained (default True for VOID).
    """
    config = _load_json(os.path.join(CONFIGS_DIR, "transformer_config.json"))

    if use_vae_mask:
        # 32 (base inpaint) + 16 (VAE-encoded mask channels) = 48
        config["in_channels"] = 48

    transformer = CogVideoXTransformer3DModel.from_config(config)
    transformer = transformer.to(weight_dtype)

    state_dict = load_file(checkpoint_path)
    state_dict = state_dict.get("state_dict", state_dict)

    # Handle channel mismatch: if the checkpoint has fewer channels than the
    # architecture (e.g., trained without vae_mask), interpolate the weights.
    param_name = "patch_embed.proj.weight"
    if param_name in state_dict and param_name in transformer.state_dict():
        ckpt_ch = state_dict[param_name].size(1)
        model_ch = transformer.state_dict()[param_name].size(1)
        if ckpt_ch != model_ch:
            feat_dim = 16 * 8  # latent_channels * feat_scale = 128
            new_weight = transformer.state_dict()[param_name].clone()
            new_weight[:, :feat_dim] = state_dict[param_name][:, :feat_dim]
            new_weight[:, -feat_dim:] = state_dict[param_name][:, -feat_dim:]
            state_dict[param_name] = new_weight
            print(f"[VOID] Adapted patch_embed channels {ckpt_ch} → {model_ch}")

    m, u = transformer.load_state_dict(state_dict, strict=False)
    print(f"[VOID] Transformer loaded — missing: {len(m)}, unexpected: {len(u)}")
    return transformer


def load_vae(
    vae_path: str,
    weight_dtype: torch.dtype = torch.bfloat16,
) -> AutoencoderKLCogVideoX:
    """
    Load the CogVideoX 3D VAE from a local .safetensors file.

    Args:
        vae_path: Path to CogVideoX-Fun-V1.5-5b-InP-vae.safetensors
                  (or equivalent).
        weight_dtype: Compute dtype for the VAE.
    """
    config = _load_json(os.path.join(CONFIGS_DIR, "vae_config.json"))
    vae = AutoencoderKLCogVideoX.from_config(config)
    vae = vae.to(weight_dtype)

    state_dict = load_file(vae_path)
    state_dict = state_dict.get("state_dict", state_dict)
    m, u = vae.load_state_dict(state_dict, strict=False)
    print(f"[VOID] VAE loaded — missing: {len(m)}, unexpected: {len(u)}")
    return vae


_TOKENIZER_CACHE_DIR = os.path.join(CONFIGS_DIR, "t5_tokenizer")


def load_text_encoder(
    t5_path: str,
    weight_dtype: torch.dtype = torch.bfloat16,
) -> Tuple[T5EncoderModel, T5Tokenizer]:
    """
    Load the T5-v1_1-XXL text encoder and its tokenizer.

    The tokenizer files (~800 KB) are downloaded from HuggingFace on first use
    and saved to configs/t5_tokenizer/ inside the node pack directory.
    All subsequent loads use local_files_only=True — no network calls.

    Args:
        t5_path: Path to t5xxl_fp8_e4m3fn.safetensors or a standard
                 T5-XXL .safetensors file.
        weight_dtype: Target compute dtype (fp8 weights are cast on load).
    """
    # Tokenizer — load from local cache; download once on first use.
    if os.path.isdir(_TOKENIZER_CACHE_DIR) and os.listdir(_TOKENIZER_CACHE_DIR):
        print("[VOID] Loading T5 tokenizer from local cache...")
        tokenizer = T5Tokenizer.from_pretrained(
            _TOKENIZER_CACHE_DIR, local_files_only=True
        )
    else:
        print("[VOID] Downloading T5 tokenizer (one-time)...")
        tokenizer = T5Tokenizer.from_pretrained("google/t5-v1_1-xxl")
        os.makedirs(_TOKENIZER_CACHE_DIR, exist_ok=True)
        tokenizer.save_pretrained(_TOKENIZER_CACHE_DIR)
        print(f"[VOID] Tokenizer cached at {_TOKENIZER_CACHE_DIR}")

    # Text encoder architecture
    t5_config = T5Config(**_T5_CONFIG)
    text_encoder = T5EncoderModel(t5_config)

    # Load weights; cast fp8 → target dtype
    print(f"[VOID] Loading T5 weights from {t5_path}")
    state_dict = load_file(t5_path)
    state_dict = {
        k: v.to(weight_dtype) if v.dtype in _FP8_DTYPES else v
        for k, v in state_dict.items()
    }
    m, u = text_encoder.load_state_dict(state_dict, strict=False)
    print(f"[VOID] Text encoder loaded — missing: {len(m)}, unexpected: {len(u)}")
    text_encoder = text_encoder.to(weight_dtype)
    return text_encoder, tokenizer


# ---------------------------------------------------------------------------
# Pipeline assembly
# ---------------------------------------------------------------------------

def assemble_pipeline(
    transformer: CogVideoXTransformer3DModel,
    vae: AutoencoderKLCogVideoX,
    text_encoder: T5EncoderModel,
    tokenizer: T5Tokenizer,
    memory_mode: str = "fp8 + cpu offload (~12 GB)",
) -> CogVideoXFunInpaintPipeline:
    """
    Build a CogVideoXFunInpaintPipeline from pre-loaded components and
    apply the selected memory optimisation mode.

    Memory modes (must match strings from VoidLoader COMBO):
        "fp8 + cpu offload (~12 GB)"  — offload + fp8 transformer (~12 GB VRAM)
        "cpu offload (~16 GB)"        — offload after use (~16 GB VRAM)
        "full GPU (~40 GB)"           — all on GPU, fastest (~40 GB VRAM)
        "sequential (~min VRAM)"      — layer-by-layer offload, slowest
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    scheduler = CogVideoXDDIMScheduler(
        num_train_timesteps=1000,
        beta_schedule="scaled_linear",
        beta_start=0.00085,
        beta_end=0.012,
        clip_sample=False,
        set_alpha_to_one=True,
        steps_offset=0,
        prediction_type="v_prediction",
        rescale_betas_zero_snr=True,
    )

    pipeline = CogVideoXFunInpaintPipeline(
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        transformer=transformer,
        scheduler=scheduler,
    )

    if memory_mode == "sequential (~min VRAM)":
        pipeline.enable_sequential_cpu_offload(device=device)
    elif memory_mode == "fp8 + cpu offload (~12 GB)":
        convert_weight_dtype_wrapper(transformer, torch.bfloat16)
        pipeline.enable_model_cpu_offload(device=device)
    elif memory_mode == "cpu offload (~16 GB)":
        pipeline.enable_model_cpu_offload(device=device)
    else:  # full GPU (~40 GB)
        pipeline = pipeline.to(device)

    # Spatial tiling reduces peak VRAM during VAE encode/decode.
    # Slicing processes the batch dimension incrementally.
    pipeline.vae.enable_tiling()
    pipeline.vae.enable_slicing()

    return pipeline


# ---------------------------------------------------------------------------
# Tensor pre/post-processing
# ---------------------------------------------------------------------------

def temporal_pad(
    video: torch.Tensor,
    min_len: int,
    max_len: int,
    dim: int = 2,
) -> torch.Tensor:
    """Pad video to target length with ping-pong reflection."""
    length = video.size(dim)
    # Compute the nearest valid length (must satisfy (len-1) % 4 == 0 and
    # odd multiples of 4+1 for the CogVideoX temporal VAE)
    aligned = (length // 4) * 4 + 1
    if aligned < length:
        aligned += 4
    if (aligned // 4) % 2 == 0:
        aligned += 4
    target = max(min_len, min(aligned, max_len))

    slices = [slice(None)] * video.ndim
    slices[dim] = slice(0, target)
    video = video[tuple(slices)]

    while video.size(dim) < target:
        flipped = torch.flip(video, [dim])
        video = torch.cat([video, flipped], dim=dim)
        slices[dim] = slice(0, target)
        video = video[tuple(slices)]

    return video


def preprocess_video(
    video: torch.Tensor,
    height: int,
    width: int,
    num_frames: int,
    max_frames: int = 197,
) -> torch.Tensor:
    """
    Convert a ComfyUI video tensor to pipeline format.

    Args:
        video: [T, H, W, C] float32 0-1 (ComfyUI IMAGE batch).
        height, width: Target spatial resolution.
        num_frames: Minimum temporal length (window size, e.g. 85).
        max_frames: Hard cap on temporal length (default 197).

    Returns:
        [1, C, T, H, W] float32 0-1 ready for the pipeline.
    """
    # [T, H, W, C] → [T, C, H, W]
    video = video.permute(0, 3, 1, 2).float()
    # Resize spatial
    video = F.interpolate(video, size=(height, width), mode="area")
    # [T, C, H, W] → [1, C, T, H, W]
    video = video.permute(1, 0, 2, 3).unsqueeze(0)
    # Pad temporally
    video = temporal_pad(video, min_len=num_frames, max_len=max_frames, dim=2)
    return video


def preprocess_quadmask(
    mask: torch.Tensor,
    height: int,
    width: int,
    num_frames: int,
    max_frames: int = 197,
    dilate_width: int = 11,
) -> torch.Tensor:
    """
    Convert a quadmask tensor to pipeline format.

    Quadmask pixel values encode four semantic regions:
        0   → primary object to remove
        63  → overlap of primary + affected region
        127 → affected region (interaction effects)
        255 → background (keep)

    After inversion (255-x), higher values → regions to inpaint.

    Args:
        mask: [T, H, W, C] or [T, H, W] float32 0-1 (ComfyUI IMAGE/MASK).
              Uses the first channel only (grayscale quadmask).
        height, width: Target spatial resolution.
        num_frames: Minimum temporal length.
        max_frames: Hard cap on temporal length.
        dilate_width: Morphological dilation kernel size (11 = ~1 cm at 384p).
                      Set to 0 to disable.

    Returns:
        [1, 1, T, H, W] float32 0-1 ready for the pipeline.
    """
    # Extract single channel
    if mask.ndim == 4:
        m = mask[:, :, :, 0]  # [T, H, W]
    else:
        m = mask  # [T, H, W]

    m = m.float() * 255.0  # scale to 0-255

    # Resize spatial: [T, H, W] → [1, T, H, W] for interpolate
    m = F.interpolate(m.unsqueeze(0), size=(height, width), mode="area").squeeze(0)

    # Quantise to 4-value quadmask
    m_q = torch.where(m <= 31,               torch.zeros_like(m),         m)
    m_q = torch.where((m > 31) & (m <= 95),  torch.full_like(m, 63.0),    m_q)
    m_q = torch.where((m > 95) & (m <= 191), torch.full_like(m, 127.0),   m_q)
    m_q = torch.where(m > 191,               torch.full_like(m, 255.0),   m_q)

    # Invert: background (255) → 0 (preserve), primary object (0) → 255 (inpaint)
    m_q = 255.0 - m_q

    # Optional morphological dilation to expand mask boundaries
    if dilate_width > 0:
        m_q = _dilate_mask(m_q, dilate_width)

    # Normalise and add batch + channel dims → [1, 1, T, H, W]
    m_q = (m_q / 255.0).unsqueeze(0).unsqueeze(0)

    # Pad temporally
    m_q = temporal_pad(m_q, min_len=num_frames, max_len=max_frames, dim=2)
    return m_q


def _dilate_mask(mask: torch.Tensor, width: int) -> torch.Tensor:
    """
    Morphological dilation on a [T, H, W] inverted quadmask (float, values in
    {0, 63, 128, 192, 255} after inversion in preprocess_quadmask).

    Only the border pixels added by dilation are modified — existing pixel values
    (primary=255, overlap=192, affected=128, background=0) are preserved.
    Newly expanded border pixels are set to 128 (the "affected region" level),
    giving them the softest inpaint signal rather than binarizing the whole mask.
    """
    try:
        import skimage.morphology
    except ImportError:
        print("[VOID] skimage not found, skipping mask dilation")
        return mask

    mask_np = mask.numpy().astype(np.float32)
    footprint = np.ones((width, width), dtype=bool)
    frames = []
    for frame in mask_np:
        foreground = frame > 0                                          # any non-background pixel
        expanded   = skimage.morphology.binary_dilation(foreground, footprint=footprint)
        new_border = expanded & ~foreground                             # pixels added by dilation only
        result     = frame.copy()
        result[new_border] = 128.0                                      # "affected region" invert value
        frames.append(result)

    return torch.from_numpy(np.stack(frames, axis=0))


def postprocess_video(output: torch.Tensor) -> torch.Tensor:
    """
    Convert pipeline output to ComfyUI IMAGE format.

    Args:
        output: [1, C, T, H, W] float32 0-1 (pipeline .videos output).

    Returns:
        [T, H, W, C] float32 0-1 (ComfyUI IMAGE batch).
    """
    video = output[0]                    # [C, T, H, W]
    video = video.permute(1, 2, 3, 0)   # [T, H, W, C]
    return video.clamp(0.0, 1.0).cpu().float()


# ---------------------------------------------------------------------------
# Inference runners
# ---------------------------------------------------------------------------

def run_pass1(
    pipeline: CogVideoXFunInpaintPipeline,
    input_video: torch.Tensor,
    input_mask: torch.Tensor,
    prompt: str,
    num_frames: int = 85,
    height: int = 384,
    width: int = 672,
    guidance_scale: float = 1.0,
    num_inference_steps: int = 50,
    seed: int = 42,
    denoise_strength: float = 1.0,
    negative_prompt: str = NEGATIVE_PROMPT_DEFAULT,
    step_callback=None,
) -> torch.Tensor:
    """
    Run VOID Pass 1 (base inpainting) inference.

    Args:
        pipeline: Assembled CogVideoXFunInpaintPipeline.
        input_video: [1, C, T, H, W] float32 0-1.
        input_mask:  [1, 1, T, H, W] float32 0-1 (quadmask, inverted).
        prompt: Background description after removal (e.g. "A table with a cup.").
        num_frames: Temporal window size for multi-diffusion (85 or 49).
        height, width: Spatial resolution (must match input tensors).
        guidance_scale: CFG scale (1.0 = distillation mode used in paper).
        num_inference_steps: Denoising steps.
        seed: RNG seed for reproducibility.
        denoise_strength: Strength parameter for video-to-video (1.0 = full denoise).
        negative_prompt: Negative conditioning prompt.

    Returns:
        [1, C, T, H, W] float32 0-1.
    """
    device = _get_pipeline_device(pipeline)
    generator = torch.Generator(device=device).manual_seed(seed)

    call_kwargs = dict(
        num_frames=num_frames,
        negative_prompt=negative_prompt,
        height=height,
        width=width,
        generator=generator,
        guidance_scale=guidance_scale,
        num_inference_steps=num_inference_steps,
        video=input_video,
        mask_video=input_mask,
        strength=denoise_strength,
        use_trimask=True,
        zero_out_mask_region=False,
        use_vae_mask=True,
        stack_mask=False,
    )
    if step_callback is not None:
        call_kwargs["callback_on_step_end"] = step_callback

    with torch.no_grad():
        output = pipeline(prompt, **call_kwargs).videos

    return output


def run_pass2(
    pipeline: CogVideoXFunInpaintPipeline,
    input_video: torch.Tensor,
    input_mask: torch.Tensor,
    prompt: str,
    num_frames: int = 85,
    height: int = 384,
    width: int = 672,
    guidance_scale: float = 6.0,
    num_inference_steps: int = 50,
    seed: int = 42,
    warped_noise_path: Optional[str] = None,
    negative_prompt: str = "",
    step_callback=None,
) -> torch.Tensor:
    """
    Run VOID Pass 2 (warped-noise refinement) inference.

    Pass 2 initialises the denoising latents with optical-flow-warped noise
    derived from the Pass 1 output, improving temporal consistency on longer
    clips. Without warped noise it falls back to random initialisation
    (equivalent to re-running with a different checkpoint).

    Warped noise pre-generation requires the Go-with-the-Flow dependency:
        pip install rp
    Then use make_warped_noise.py from the void-model repo to produce a
    noises.npy file and pass its path as warped_noise_path.

    Args:
        pipeline: Assembled pipeline loaded with void_pass2.safetensors.
        input_video: [1, C, T, H, W] float32 0-1 (original input, not Pass 1 output).
        input_mask:  [1, 1, T, H, W] float32 0-1 (same quadmask as Pass 1).
        prompt: Same background description used in Pass 1.
        warped_noise_path: Optional path to noises.npy from make_warped_noise.py.
        guidance_scale: CFG scale (6.0 recommended for Pass 2).

    Returns:
        [1, C, T, H, W] float32 0-1.
    """
    device = _get_pipeline_device(pipeline)
    generator = torch.Generator(device=device).manual_seed(seed)

    latents = None
    if warped_noise_path and os.path.exists(warped_noise_path):
        latents = _load_warped_noise(
            warped_noise_path, num_frames, height, width, device, torch.bfloat16
        )
        print(f"[VOID] Pass 2 using warped noise: {warped_noise_path}")
    else:
        print("[VOID] Pass 2 running without warped noise (random init).")

    call_kwargs = dict(
        num_frames=num_frames,
        negative_prompt=negative_prompt,
        height=height,
        width=width,
        generator=generator,
        guidance_scale=guidance_scale,
        num_inference_steps=num_inference_steps,
        video=input_video,
        mask_video=input_mask,
        strength=1.0,
        use_trimask=False,
        zero_out_mask_region=False,
        use_vae_mask=True,
        stack_mask=False,
    )
    if latents is not None:
        call_kwargs["latents"] = latents
    if step_callback is not None:
        call_kwargs["callback_on_step_end"] = step_callback

    with torch.no_grad():
        output = pipeline(prompt, **call_kwargs).videos

    return output


# ---------------------------------------------------------------------------
# Warped noise helpers (Pass 2)
# ---------------------------------------------------------------------------

def _load_warped_noise(
    noise_path: str,
    num_frames: int,
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Load and resize a noises.npy warped noise file to the target latent shape."""
    latent_T = (num_frames - 1) // 4 + 1
    latent_H = height // 8
    latent_W = width // 8
    latent_C = 16

    noise = np.load(noise_path)
    if noise.dtype == np.float16:
        noise = noise.astype(np.float32)

    # Convert TCHW → THWC if needed
    if noise.ndim == 4 and noise.shape[1] == latent_C:
        noise = noise.transpose(0, 2, 3, 1)

    target = (latent_T, latent_H, latent_W, latent_C)
    if noise.shape != target:
        noise = _resize_noise(noise, latent_T, latent_H, latent_W)

    # [T, H, W, C] → [1, T, C, H, W]
    warped = torch.from_numpy(noise.transpose(0, 3, 1, 2)).float().unsqueeze(0)
    return warped.to(device=device, dtype=dtype)


def _resize_noise(noise: np.ndarray, T: int, H: int, W: int) -> np.ndarray:
    """Resize THWC warped noise to target dimensions."""
    import cv2

    if noise.shape[0] != T:
        idx = np.linspace(0, noise.shape[0] - 1, T).astype(int)
        noise = noise[idx]

    if noise.shape[1] != H or noise.shape[2] != W:
        frames = []
        for t in range(T):
            frame = noise[t]
            channels = [cv2.resize(frame[:, :, c], (W, H)) for c in range(frame.shape[2])]
            frames.append(np.stack(channels, axis=2))
        noise = np.stack(frames, axis=0)

    return noise


def _get_pipeline_device(pipeline: CogVideoXFunInpaintPipeline) -> torch.device:
    """Retrieve the device from a (possibly offloaded) pipeline."""
    try:
        return next(pipeline.transformer.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
