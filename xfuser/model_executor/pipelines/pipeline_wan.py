import os
from typing import Any, Callable, Dict, List, Optional, Union

import torch
from diffusers import WanPipeline
from diffusers.callbacks import MultiPipelineCallbacks, PipelineCallback
from diffusers.pipelines.wan.pipeline_output import WanPipelineOutput
from diffusers.utils import is_torch_xla_available, logging

from xfuser.config import EngineConfig
from xfuser.core.distributed import (
    get_cfg_group,
    get_classifier_free_guidance_rank,
    get_classifier_free_guidance_world_size,
    model_parallel_is_initialized,
)

try:
    from diffusers.utils.torch_utils import get_module_execution_device
except ImportError:
    get_module_execution_device = None

if is_torch_xla_available():
    import torch_xla.core.xla_model as xm

    XLA_AVAILABLE = True
else:
    XLA_AVAILABLE = False

logger = logging.get_logger(__name__)


def _normalize_negative_prompt(
    prompt: Optional[Union[str, List[str]]],
    negative_prompt: Optional[Union[str, List[str]]],
    batch_size: int,
) -> List[str]:
    """Validate and expand negative_prompt to a list of length batch_size, matching WanPipeline.encode_prompt."""
    prompt_list = [prompt] if isinstance(prompt, str) else prompt
    neg_prompt = negative_prompt or ""
    neg_prompt = batch_size * [neg_prompt] if isinstance(neg_prompt, str) else neg_prompt

    if prompt_list is not None and type(prompt_list) is not type(neg_prompt):
        raise TypeError(
            f"`negative_prompt` should be the same type to `prompt`, but got {type(neg_prompt)} != {type(prompt_list)}."
        )
    if batch_size != len(neg_prompt):
        raise ValueError(
            f"`negative_prompt`: {neg_prompt} has batch size {len(neg_prompt)}, but `prompt`: "
            f"{prompt_list} has batch size {batch_size}. Please make sure that passed `negative_prompt` matches "
            "the batch size of `prompt`."
        )
    return neg_prompt


class xFuserWanPipeline(WanPipeline):
    """Direct subclass of diffusers' WanPipeline adding CFG parallelism for T2V."""

    @torch.no_grad()
    def __call__(
        self,
        prompt: Union[str, List[str]] = None,
        negative_prompt: Union[str, List[str]] = None,
        height: int = 480,
        width: int = 832,
        num_frames: int = 81,
        num_inference_steps: int = 50,
        guidance_scale: float = 5.0,
        guidance_scale_2: Optional[float] = None,
        num_videos_per_prompt: Optional[int] = 1,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.Tensor] = None,
        prompt_embeds: Optional[torch.Tensor] = None,
        negative_prompt_embeds: Optional[torch.Tensor] = None,
        output_type: Optional[str] = "np",
        return_dict: bool = True,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        callback_on_step_end: Optional[
            Union[Callable[[int, int, Dict], None], PipelineCallback, MultiPipelineCallbacks]
        ] = None,
        callback_on_step_end_tensor_inputs: List[str] = ["latents"],
        max_sequence_length: int = 512,
    ):
        if isinstance(callback_on_step_end, (PipelineCallback, MultiPipelineCallbacks)):
            callback_on_step_end_tensor_inputs = callback_on_step_end.tensor_inputs

        # 1. Check inputs. Raise error if not correct
        self.check_inputs(
            prompt,
            negative_prompt,
            height,
            width,
            prompt_embeds,
            negative_prompt_embeds,
            callback_on_step_end_tensor_inputs,
            guidance_scale_2,
        )

        if num_frames % self.vae_scale_factor_temporal != 1:
            logger.warning(
                f"`num_frames - 1` has to be divisible by {self.vae_scale_factor_temporal}. Rounding to the nearest number."
            )
            num_frames = num_frames // self.vae_scale_factor_temporal * self.vae_scale_factor_temporal + 1
        num_frames = max(num_frames, 1)

        patch_size = (
            self.transformer.config.patch_size if self.transformer is not None else self.transformer_2.config.patch_size
        )
        h_multiple_of = self.vae_scale_factor_spatial * patch_size[1]
        w_multiple_of = self.vae_scale_factor_spatial * patch_size[2]
        calc_height = height // h_multiple_of * h_multiple_of
        calc_width = width // w_multiple_of * w_multiple_of
        if height != calc_height or width != calc_width:
            logger.warning(
                f"`height` and `width` must be multiples of ({h_multiple_of}, {w_multiple_of}) for proper patchification. "
                f"Adjusting ({height}, {width}) -> ({calc_height}, {calc_width})."
            )
            height, width = calc_height, calc_width

        if self.config.boundary_ratio is not None and guidance_scale_2 is None:
            guidance_scale_2 = guidance_scale

        self._guidance_scale = guidance_scale
        self._guidance_scale_2 = guidance_scale_2
        self._attention_kwargs = attention_kwargs
        self._current_timestep = None
        self._interrupt = False

        device = self._execution_device

        # 2. Define call parameters
        if prompt is not None and isinstance(prompt, str):
            batch_size = 1
        elif prompt is not None and isinstance(prompt, list):
            batch_size = len(prompt)
        else:
            batch_size = prompt_embeds.shape[0]

        if model_parallel_is_initialized():
            cfg_rank = get_classifier_free_guidance_rank()
            cfg_world_size = get_classifier_free_guidance_world_size()
        else:
            cfg_rank = 0
            cfg_world_size = 1
        do_cfg_parallel = self.do_classifier_free_guidance and cfg_world_size == 2

        # 3. Encode input prompt
        if do_cfg_parallel:
            # Validate on both ranks before encoding so mismatched batch sizes fail
            # symmetrically rather than hanging at the denoising all_gather.
            neg_prompt = (
                _normalize_negative_prompt(prompt, negative_prompt, batch_size)
                if negative_prompt_embeds is None
                else None
            )
            if cfg_rank == 0:
                if negative_prompt_embeds is None:
                    negative_prompt_embeds, _ = self.encode_prompt(
                        prompt=neg_prompt,
                        negative_prompt=None,
                        do_classifier_free_guidance=False,
                        num_videos_per_prompt=num_videos_per_prompt,
                        prompt_embeds=None,
                        negative_prompt_embeds=None,
                        max_sequence_length=max_sequence_length,
                        device=device,
                    )
            else:
                if prompt_embeds is None:
                    prompt_embeds, _ = self.encode_prompt(
                        prompt=prompt,
                        negative_prompt=None,
                        do_classifier_free_guidance=False,
                        num_videos_per_prompt=num_videos_per_prompt,
                        prompt_embeds=None,
                        negative_prompt_embeds=None,
                        max_sequence_length=max_sequence_length,
                        device=device,
                    )
        else:
            prompt_embeds, negative_prompt_embeds = self.encode_prompt(
                prompt=prompt,
                negative_prompt=negative_prompt,
                do_classifier_free_guidance=self.do_classifier_free_guidance,
                num_videos_per_prompt=num_videos_per_prompt,
                prompt_embeds=prompt_embeds,
                negative_prompt_embeds=negative_prompt_embeds,
                max_sequence_length=max_sequence_length,
                device=device,
            )

        transformer_dtype = self.transformer.dtype if self.transformer is not None else self.transformer_2.dtype
        if prompt_embeds is not None:
            prompt_embeds = prompt_embeds.to(transformer_dtype)
        if negative_prompt_embeds is not None:
            negative_prompt_embeds = negative_prompt_embeds.to(transformer_dtype)

        if do_cfg_parallel:
            prompt_embeds_local = negative_prompt_embeds if cfg_rank == 0 else prompt_embeds
            cache_key = "uncond" if cfg_rank == 0 else "cond"
        else:
            prompt_embeds_local = prompt_embeds
            cache_key = "cond"

        # 4. Prepare timesteps
        self.scheduler.set_timesteps(num_inference_steps, device=device)
        timesteps = self.scheduler.timesteps

        # 5. Prepare latent variables
        num_channels_latents = (
            self.transformer.config.in_channels
            if self.transformer is not None
            else self.transformer_2.config.in_channels
        )
        latents = self.prepare_latents(
            batch_size * num_videos_per_prompt,
            num_channels_latents,
            height,
            width,
            num_frames,
            torch.float32,
            device,
            generator,
            latents,
        )

        expand_timesteps = getattr(self.config, "expand_timesteps", False)
        mask = torch.ones(latents.shape, dtype=torch.float32, device=device) if expand_timesteps else None

        # 6. Denoising loop
        num_warmup_steps = len(timesteps) - num_inference_steps * self.scheduler.order
        self._num_timesteps = len(timesteps)

        # We set the index here to remove DtoH sync, helpful especially during compilation.
        if hasattr(self.scheduler, "set_begin_index"):
            self.scheduler.set_begin_index(0)

        if self.config.boundary_ratio is not None:
            boundary_timestep = self.config.boundary_ratio * self.scheduler.config.num_train_timesteps
        else:
            boundary_timestep = None

        with self.progress_bar(total=num_inference_steps) as progress_bar:
            for i, t in enumerate(timesteps):
                if self.interrupt:
                    continue

                self._current_timestep = t

                if boundary_timestep is None or t >= boundary_timestep:
                    # wan2.1 or high-noise stage in wan2.2
                    current_model = self.transformer
                    current_guidance_scale = guidance_scale
                else:
                    # low-noise stage in wan2.2
                    current_model = self.transformer_2
                    current_guidance_scale = guidance_scale_2

                latent_model_input = latents.to(transformer_dtype)
                if expand_timesteps:
                    # seq_len: num_latent_frames * latent_height//2 * latent_width//2
                    temp_ts = (mask[0][0][:, ::2, ::2] * t).flatten()
                    # batch_size, seq_len
                    timestep = temp_ts.unsqueeze(0).expand(latents.shape[0], -1)
                else:
                    timestep = t.expand(latents.shape[0])

                with current_model.cache_context(cache_key):
                    noise_pred = current_model(
                        hidden_states=latent_model_input,
                        timestep=timestep,
                        encoder_hidden_states=prompt_embeds_local,
                        attention_kwargs=attention_kwargs,
                        return_dict=False,
                    )[0]

                if self.do_classifier_free_guidance:
                    if do_cfg_parallel:
                        noise_pred_uncond, noise_pred_text = get_cfg_group().all_gather(
                            noise_pred.contiguous(), separate_tensors=True
                        )
                        noise_pred = noise_pred_uncond + current_guidance_scale * (noise_pred_text - noise_pred_uncond)
                    else:
                        with current_model.cache_context("uncond"):
                            noise_uncond = current_model(
                                hidden_states=latent_model_input,
                                timestep=timestep,
                                encoder_hidden_states=negative_prompt_embeds,
                                attention_kwargs=attention_kwargs,
                                return_dict=False,
                            )[0]
                        noise_pred = noise_uncond + current_guidance_scale * (noise_pred - noise_uncond)

                # compute the previous noisy sample x_t -> x_t-1
                latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

                if callback_on_step_end is not None:
                    callback_kwargs = {}
                    for k in callback_on_step_end_tensor_inputs:
                        callback_kwargs[k] = locals()[k]
                    callback_outputs = callback_on_step_end(self, i, t, callback_kwargs)

                    latents = callback_outputs.pop("latents", latents)
                    prompt_embeds = callback_outputs.pop("prompt_embeds", prompt_embeds)
                    negative_prompt_embeds = callback_outputs.pop("negative_prompt_embeds", negative_prompt_embeds)
                    if do_cfg_parallel:
                        prompt_embeds_local = negative_prompt_embeds if cfg_rank == 0 else prompt_embeds
                    else:
                        prompt_embeds_local = prompt_embeds

                # call the callback, if provided
                if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0):
                    progress_bar.update()

                if XLA_AVAILABLE:
                    xm.mark_step()

        self._current_timestep = None

        if not output_type == "latent":
            if get_module_execution_device is not None:
                latents = latents.to(get_module_execution_device(self.vae), dtype=self.vae.dtype)
            else:
                latents = latents.to(self.vae.dtype)
            latents_mean = (
                torch.tensor(self.vae.config.latents_mean)
                .view(1, self.vae.config.z_dim, 1, 1, 1)
                .to(latents.device, latents.dtype)
            )
            latents_std = 1.0 / torch.tensor(self.vae.config.latents_std).view(1, self.vae.config.z_dim, 1, 1, 1).to(
                latents.device, latents.dtype
            )
            latents = latents / latents_std + latents_mean
            video = self.vae.decode(latents, return_dict=False)[0]
            video = self.video_processor.postprocess_video(video, output_type=output_type)
        else:
            video = latents

        # Offload all models
        self.maybe_free_model_hooks()

        if not return_dict:
            return (video,)

        return WanPipelineOutput(frames=video)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: Optional[Union[str, os.PathLike]],
        engine_config: Optional[EngineConfig] = None,
        **kwargs,
    ):
        pipeline = super().from_pretrained(pretrained_model_name_or_path, **kwargs)
        pipeline.engine_config = engine_config
        return pipeline
