"""
ComfyUI custom nodes for VOID — Video Object and Interaction Deletion.

Built on CogVideoX-Fun-V1.5-5b-InP fine-tuned for interaction-aware
video inpainting (netflix/void-model).

Workflow:
    VOID Load VAE ─────────────────┐
    VOID Load Text Encoder ─────────┤→ VOID Loader → VOID Inference
                                    │    (loads both pass1 & pass2)
                                    └────────────────────────────────

Note on custom load nodes
--------------------------
ComfyUI's built-in "Load VAE" and "Load CLIP" nodes are incompatible here:
  • CogVideoX uses a 3D temporal VAE (AutoencoderKLCogVideoX), not the SD VAE.
  • The pipeline requires raw HuggingFace T5EncoderModel + T5Tokenizer objects,
    not ComfyUI's CLIP abstraction.
Custom load nodes are therefore required per the project guidelines.

Model download locations
--------------------------
  VAE:            https://huggingface.co/alibaba-pai/CogVideoX-Fun-V1.5-5b-InP
                  file: vae/diffusion_pytorch_model.safetensors
                  save to: ComfyUI/models/vae/

  T5 encoder:     https://huggingface.co/Comfy-Org/flux1-dev
                  file: t5xxl_fp8_e4m3fn.safetensors  (bundled with FLUX setups)
                  save to: ComfyUI/models/clip/

  Transformers:   https://huggingface.co/netflix/void-model
                  files: void_pass1.safetensors, void_pass2.safetensors
                  save to: ComfyUI/models/void-model/
"""

import os
import torch
import folder_paths
import comfy.model_management as mm
from comfy_api.latest import io
from typing_extensions import override

from .void_pipeline import (
    load_transformer,
    load_vae,
    load_text_encoder,
    assemble_pipeline,
    preprocess_video,
    preprocess_quadmask,
    postprocess_video,
    run_pass1,
    run_pass2,
    NEGATIVE_PROMPT_DEFAULT,
)

# ---------------------------------------------------------------------------
# Custom data types  (not compatible with core VAE / CLIP types)
# ---------------------------------------------------------------------------
VoidVAE         = io.Custom("VOID_VAE")
VoidTextEncoder = io.Custom("VOID_TEXT_ENCODER")
VoidPipeline    = io.Custom("VOID_PIPELINE")

# Known VOID transformer checkpoints on HF (netflix/void-model)
_VOID_PASS1_VERSIONS = ["void_pass1.safetensors"]
_VOID_PASS2_VERSIONS = ["void_pass2.safetensors"]


def _default_dir(subfolder: str) -> str:
    """Return the absolute path to a subfolder of ComfyUI's models directory."""
    return os.path.join(folder_paths.models_dir, subfolder)


# ---------------------------------------------------------------------------
# Node: VOID Load VAE
# ---------------------------------------------------------------------------
class VoidLoadVAE(io.ComfyNode):
    """
    Load the CogVideoX-Fun 3D VAE for VOID inference.

    Download the VAE manually from HuggingFace and place it in models/vae/:
        https://huggingface.co/alibaba-pai/CogVideoX-Fun-V1.5-5b-InP
        File: vae/diffusion_pytorch_model.safetensors

    A custom model_dir can be specified to load from a different location.
    """

    @classmethod
    def define_schema(cls):
        options = folder_paths.get_filename_list("vae") or ["(no files in models/vae/)"]

        return io.Schema(
            node_id="VoidLoadVAE",
            display_name="VOID Load VAE",
            category="VOID",
            description="Load the CogVideoX-Fun 3D VAE from models/vae/.",
            inputs=[
                io.Combo.Input(
                    "vae_name",
                    options=options,
                    tooltip="VAE .safetensors in models/vae/ (or custom model_dir).",
                ),
                io.String.Input(
                    "model_dir",
                    default="",
                    tooltip="Directory to load from. Leave empty to use models/vae/.",
                ),
            ],
            outputs=[
                VoidVAE.Output("VOID_VAE"),
            ],
        )

    @classmethod
    def execute(cls, vae_name: str, model_dir: str):
        base     = model_dir.strip() if model_dir.strip() else _default_dir("vae")
        vae_path = os.path.join(base, vae_name)

        if not os.path.exists(vae_path):
            raise FileNotFoundError(
                f"VAE not found: {vae_path}\n"
                "Download from: https://huggingface.co/alibaba-pai/CogVideoX-Fun-V1.5-5b-InP\n"
                "File: vae/diffusion_pytorch_model.safetensors\n"
                "Place it in ComfyUI/models/vae/ and refresh the node."
            )

        vae = load_vae(vae_path)
        return io.NodeOutput({"vae": vae, "path": vae_path})


# ---------------------------------------------------------------------------
# Node: VOID Load Text Encoder
# ---------------------------------------------------------------------------
class VoidLoadTextEncoder(io.ComfyNode):
    """
    Load the T5-v1_1-XXL text encoder for VOID inference.

    Supports quantised fp8 weights (t5xxl_fp8_e4m3fn.safetensors) which are
    cast to bfloat16 on load. This file is bundled with most FLUX ComfyUI
    setups in models/clip/.

    Download from: https://huggingface.co/Comfy-Org/flux1-dev
    File: t5xxl_fp8_e4m3fn.safetensors

    The T5 tokenizer (~770 KB) is fetched from HuggingFace once and cached
    by the transformers library — this is the only network call.

    Note: ComfyUI's Load CLIP node is incompatible — the CogVideoX-Fun pipeline
    requires raw HuggingFace T5EncoderModel / T5Tokenizer objects.
    """

    @classmethod
    def define_schema(cls):
        all_clip = folder_paths.get_filename_list("clip")
        t5_files = [f for f in all_clip if "t5" in f.lower()]
        options  = t5_files if t5_files else (all_clip or ["(no files in models/clip/)"])

        return io.Schema(
            node_id="VoidLoadTextEncoder",
            display_name="VOID Load Text Encoder",
            category="VOID",
            description=(
                "Load the T5-XXL text encoder from models/clip/ "
                "(e.g. t5xxl_fp8_e4m3fn.safetensors)."
            ),
            inputs=[
                io.Combo.Input(
                    "t5_name",
                    options=options,
                    tooltip="T5-XXL .safetensors in models/clip/ (or custom model_dir).",
                ),
                io.String.Input(
                    "model_dir",
                    default="",
                    tooltip="Directory to load from. Leave empty to use models/clip/.",
                ),
            ],
            outputs=[
                VoidTextEncoder.Output("VOID_TEXT_ENCODER"),
            ],
        )

    @classmethod
    def execute(cls, t5_name: str, model_dir: str):
        base    = model_dir.strip() if model_dir.strip() else _default_dir("clip")
        t5_path = os.path.join(base, t5_name)

        if not os.path.exists(t5_path):
            raise FileNotFoundError(
                f"T5 encoder not found: {t5_path}\n"
                "Download t5xxl_fp8_e4m3fn.safetensors from:\n"
                "  https://huggingface.co/Comfy-Org/flux1-dev\n"
                "Place it in ComfyUI/models/clip/ (bundled with most FLUX setups)."
            )

        text_encoder, tokenizer = load_text_encoder(t5_path)
        return io.NodeOutput(
            {"text_encoder": text_encoder, "tokenizer": tokenizer, "path": t5_path}
        )


# ---------------------------------------------------------------------------
# Node: VOID Loader
# ---------------------------------------------------------------------------
class VoidLoader(io.ComfyNode):
    """
    Load both VOID transformer checkpoints and assemble two inference pipelines
    (Pass 1 and Pass 2) in a single node.

    Download both checkpoints from HuggingFace and place them in models/void-model/:
        https://huggingface.co/netflix/void-model
        Files: void_pass1.safetensors, void_pass2.safetensors

    Both passes share the same VAE and text encoder inputs.

    Memory modes:
        model_cpu_offload_and_qfloat8 — least VRAM (~12 GB), fp8 transformer
        model_cpu_offload             — moderate VRAM (~16 GB)
        model_full_load               — all on GPU (~40 GB), fastest
        sequential_cpu_offload        — minimal VRAM, slowest
    """

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VoidLoader",
            display_name="VOID Loader",
            category="VOID",
            description=(
                "Load both VOID pass checkpoints and assemble inference pipelines. "
                "Place void_pass1.safetensors and void_pass2.safetensors in models/void-model/."
            ),
            inputs=[
                io.Combo.Input(
                    "pass1_model",
                    options=_VOID_PASS1_VERSIONS,
                    tooltip="Pass 1 checkpoint (base inpainting).",
                ),
                io.Combo.Input(
                    "pass2_model",
                    options=_VOID_PASS2_VERSIONS,
                    tooltip="Pass 2 checkpoint (warped-noise refinement).",
                ),
                io.String.Input(
                    "model_dir",
                    default="",
                    tooltip=(
                        "Directory containing VOID checkpoints. "
                        "Leave empty to use models/void-model/."
                    ),
                ),
                VoidVAE.Input("void_vae"),
                VoidTextEncoder.Input("void_text_encoder"),
                io.Combo.Input(
                    "memory_mode",
                    options=[
                        "model_cpu_offload_and_qfloat8",
                        "model_cpu_offload",
                        "model_full_load",
                        "sequential_cpu_offload",
                    ],
                    default="model_cpu_offload_and_qfloat8",
                ),
            ],
            outputs=[
                VoidPipeline.Output("VOID_PIPELINE"),
            ],
        )

    @classmethod
    def execute(
        cls,
        pass1_model: str,
        pass2_model: str,
        model_dir: str,
        void_vae: dict,
        void_text_encoder: dict,
        memory_mode: str,
    ):
        base = model_dir.strip() if model_dir.strip() else _default_dir("void-model")

        p1_path = os.path.join(base, pass1_model)
        p2_path = os.path.join(base, pass2_model)

        for path, name in [(p1_path, pass1_model), (p2_path, pass2_model)]:
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"VOID checkpoint not found: {path}\n"
                    "Download from: https://huggingface.co/netflix/void-model\n"
                    f"Place {name} in {base}"
                )

        vae          = void_vae["vae"]
        text_encoder = void_text_encoder["text_encoder"]
        tokenizer    = void_text_encoder["tokenizer"]

        transformer1 = load_transformer(p1_path, use_vae_mask=True)
        pipeline1    = assemble_pipeline(
            transformer=transformer1,
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            memory_mode=memory_mode,
        )

        transformer2 = load_transformer(p2_path, use_vae_mask=True)
        pipeline2    = assemble_pipeline(
            transformer=transformer2,
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            memory_mode=memory_mode,
        )

        return io.NodeOutput({
            "pipeline1":   pipeline1,
            "pipeline2":   pipeline2,
            "vae":         vae,
            "memory_mode": memory_mode,
        })


# ---------------------------------------------------------------------------
# Node: VOID Inference
# ---------------------------------------------------------------------------
class VoidInference(io.ComfyNode):
    """
    Run VOID inference — Pass 1 base inpainting followed by optional Pass 2
    warped-noise refinement.

    Pass 1 removes the object and its interaction effects using the quadmask.
    Pass 2 (enabled by default) refines temporal consistency using optical-flow-
    warped noise from the Pass 1 result.

    Inputs:
        void_pipeline — assembled pipeline from VOID Loader (both passes).
        video         — input video frames as IMAGE [T, H, W, C].
        quadmask      — quadmask video as IMAGE [T, H, W, C] (grayscale).
                        Pixel values encode four regions:
                            0   = primary object to remove
                            63  = overlap primary + affected
                            127 = affected region (interaction effects)
                            255 = background (keep)
        prompt        — background description AFTER removal.
                        Describe the clean scene, not the object being removed.
                        Example: "A table with a cup on it."
        enable_pass2  — toggle Pass 2 refinement (default: on).
    """

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VoidInference",
            display_name="VOID Inference",
            category="VOID",
            description=(
                "Run VOID Pass 1 inpainting and optional Pass 2 warped-noise refinement."
            ),
            inputs=[
                VoidPipeline.Input("void_pipeline"),
                io.Image.Input("video",    tooltip="Input video frames [T, H, W, C]."),
                io.Image.Input("quadmask", tooltip=(
                    "Quadmask video [T, H, W, C]. Grayscale values: "
                    "0=remove, 63=overlap, 127=affected, 255=background."
                )),
                io.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="Describe the background after removal (what should remain).",
                ),
                io.Int.Input(
                    "num_frames", default=85, min=13, max=197, step=4,
                    tooltip="Temporal window size (default 85).",
                ),
                io.Int.Input("height", default=384, min=64, max=1024, step=8),
                io.Int.Input("width",  default=672, min=64, max=1024, step=8),
                io.Int.Input("num_inference_steps", default=50, min=10, max=200,
                             tooltip="Denoising steps, shared by both passes."),
                io.Int.Input("seed", default=42, min=0, max=2**31 - 1,
                             tooltip="RNG seed, shared by both passes."),
                # --- Pass 1 ---
                io.Float.Input(
                    "guidance_scale", default=1.0, min=1.0, max=20.0, step=0.5,
                    tooltip="CFG for Pass 1. 1.0 = distillation mode (recommended).",
                ),
                io.Float.Input(
                    "denoise_strength", default=1.0, min=0.1, max=1.0, step=0.05,
                    tooltip="1.0 = full inpainting; lower values preserve more of the original.",
                ),
                io.String.Input(
                    "negative_prompt",
                    multiline=True,
                    default=NEGATIVE_PROMPT_DEFAULT,
                    tooltip="Negative prompt for Pass 1.",
                ),
                # --- Pass 2 ---
                io.Boolean.Input(
                    "enable_pass2",
                    default=True,
                    tooltip="Run Pass 2 warped-noise refinement after Pass 1.",
                ),
                io.Float.Input(
                    "pass2_guidance_scale", default=6.0, min=1.0, max=20.0, step=0.5,
                    tooltip="CFG for Pass 2. 6.0 recommended.",
                ),
                io.String.Input(
                    "warped_noise_path",
                    default="",
                    tooltip=(
                        "Optional path to noises.npy from make_warped_noise.py. "
                        "Enables optical-flow-guided refinement. "
                        "Leave empty to run Pass 2 with random latent init."
                    ),
                ),
                io.String.Input(
                    "pass2_negative_prompt",
                    multiline=True,
                    default="",
                    tooltip="Negative prompt for Pass 2. Empty string recommended.",
                ),
            ],
            outputs=[
                io.Image.Output("IMAGE", tooltip="Output video frames [T, H, W, C]."),
            ],
        )

    @classmethod
    def execute(
        cls,
        void_pipeline: dict,
        video: torch.Tensor,
        quadmask: torch.Tensor,
        prompt: str,
        num_frames: int,
        height: int,
        width: int,
        num_inference_steps: int,
        seed: int,
        guidance_scale: float,
        denoise_strength: float,
        negative_prompt: str,
        enable_pass2: bool,
        pass2_guidance_scale: float,
        warped_noise_path: str,
        pass2_negative_prompt: str,
    ):
        # Free VRAM held by other ComfyUI models before the VOID pipeline runs.
        mm.unload_all_models()
        mm.soft_empty_cache()

        pipeline1 = void_pipeline["pipeline1"]

        input_video = preprocess_video(video, height, width, num_frames)
        input_mask  = preprocess_quadmask(quadmask, height, width, num_frames)

        device = _infer_device()
        input_video = input_video.to(device)
        input_mask  = input_mask.to(device)

        raw = run_pass1(
            pipeline=pipeline1,
            input_video=input_video,
            input_mask=input_mask,
            prompt=prompt,
            num_frames=num_frames,
            height=height,
            width=width,
            guidance_scale=guidance_scale,
            num_inference_steps=num_inference_steps,
            seed=seed,
            denoise_strength=denoise_strength,
            negative_prompt=negative_prompt,
        )

        if enable_pass2:
            # Pass 1 transformer is no longer needed — offload it to CPU before
            # Pass 2 runs so the full GPU budget is available for the pass2 model.
            if hasattr(pipeline1, "transformer"):
                pipeline1.transformer.to("cpu")
            torch.cuda.empty_cache()

            pipeline2  = void_pipeline["pipeline2"]
            noise_path = warped_noise_path.strip() or None

            raw = run_pass2(
                pipeline=pipeline2,
                input_video=input_video,
                input_mask=input_mask,
                prompt=prompt,
                num_frames=num_frames,
                height=height,
                width=width,
                guidance_scale=pass2_guidance_scale,
                num_inference_steps=num_inference_steps,
                seed=seed,
                warped_noise_path=noise_path,
                negative_prompt=pass2_negative_prompt,
            )

        return io.NodeOutput(postprocess_video(raw))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _infer_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
