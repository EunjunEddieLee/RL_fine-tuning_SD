import torch
from typing import Any, Callable, Dict, List, Optional, Union
from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion import (
    StableDiffusionPipeline,
    rescale_noise_cfg,
)

@torch.no_grad()
def pipeline_with_fpo(
    self: StableDiffusionPipeline,
    prompt: Union[str, List[str]] = None,
    height: Optional[int] = None,
    width: Optional[int] = None,
    num_inference_steps: int = 50,
    guidance_scale: float = 7.5,
    negative_prompt: Optional[Union[str, List[str]]] = None,
    num_images_per_prompt: Optional[int] = 1,
    eta: float = 0.0,
    generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
    latents: Optional[torch.FloatTensor] = None,
    prompt_embeds: Optional[torch.FloatTensor] = None,
    negative_prompt_embeds: Optional[torch.FloatTensor] = None,
    output_type: Optional[str] = "pt", # Reward 계산을 위해 기본값을 pt로 설정
    return_dict: bool = True,
    callback: Optional[Callable[[int, int, torch.FloatTensor], None]] = None,
    callback_steps: int = 1,
    cross_attention_kwargs: Optional[Dict[str, Any]] = None,
    guidance_rescale: float = 0.0,
):
    # =========================================================================
    # 1. Image Generation (Simplify using standard pipeline call)
    # =========================================================================
    
    # 복잡한 for loop 없이 파이프라인 자체를 호출합니다.
    # output_type="latent"로 설정하여 VAE 디코딩 전의 x0를 받습니다.
    # 이때 guidance_scale 등을 넘기면 내부적으로 CFG가 적용된 이미지가 생성됩니다.
    
    # 주의: self(...) 호출 시 infinite recursion을 막기 위해 
    # __call__이 아닌 StableDiffusionPipeline의 상위 메서드나 
    # 혹은 현재 함수가 __call__을 오버라이딩 하는 것이 아니라 별도 함수로 존재해야 합니다.
    # 보통 diffusers Patching 방식에서는 이 함수를 __call__로 덮어씌우므로,
    # super().__call__을 쓰거나, 아래처럼 self.check_inputs 등 필요한 것만 하고
    # loop 부분만 self.scheduler.step을 쓰는 게 아니라
    # "이미 구현된 로직"을 쓰고 싶으신 거죠?
    
    # 하지만 pipeline_with_fpo가 __call__ 메서드를 대체(Patching)하는 구조라면,
    # 내부에서 self(...)를 호출하면 무한 재귀에 빠집니다.
    # 따라서 "Denoising Loop"만 간소화하려면, 아래와 같이 작성하는 것이 가장 안전하고 깔끔합니다.
    
    # --- [A] 설정 준비 ---
    height = height or self.unet.config.sample_size * self.vae_scale_factor
    width = width or self.unet.config.sample_size * self.vae_scale_factor

    self.check_inputs(
        prompt, height, width, callback_steps, negative_prompt, 
        prompt_embeds, negative_prompt_embeds
    )

    if prompt is not None and isinstance(prompt, str):
        batch_size = 1
    elif prompt is not None and isinstance(prompt, list):
        batch_size = len(prompt)
    else:
        batch_size = prompt_embeds.shape[0]

    device = self._execution_device
    do_classifier_free_guidance = guidance_scale > 1.0

    # Encode prompt
    prompt_embeds = self._encode_prompt(
        prompt, device, num_images_per_prompt, do_classifier_free_guidance,
        negative_prompt, prompt_embeds=prompt_embeds, 
        negative_prompt_embeds=negative_prompt_embeds,
    )

    # Prepare timesteps
    self.scheduler.set_timesteps(num_inference_steps, device=device)
    timesteps = self.scheduler.timesteps

    # Prepare latents
    num_channels_latents = self.unet.config.in_channels
    latents = self.prepare_latents(
        batch_size * num_images_per_prompt, num_channels_latents, height, width,
        prompt_embeds.dtype, device, generator, latents,
    )
    
    # Prepare extra step kwargs
    extra_step_kwargs = self.prepare_extra_step_kwargs(generator, eta)

    # --- [B] Simplified Denoising Loop ---
    # FPO는 중간 과정의 log_prob가 필요 없으므로, 아주 기본적인 Loop만 돌면 됩니다.
    num_warmup_steps = len(timesteps) - num_inference_steps * self.scheduler.order
    
    # *참고: 만약 이 함수가 Pipeline 클래스 외부에서 호출되는 유틸리티 함수라면 
    # pipeline(output_type='latent', ...) 한 줄로 대체 가능하지만,
    # train.py에서 pipeline.__call__ = pipeline_with_fpo 형태로 패치해서 쓴다면
    # 아래 Loop를 유지해야 재귀 호출 오류가 안 납니다.*
    
    with self.progress_bar(total=num_inference_steps) as progress_bar:
        for i, t in enumerate(timesteps):
            # 1. CFG를 위한 Latent 확장
            latent_model_input = torch.cat([latents] * 2) if do_classifier_free_guidance else latents
            latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)

            # 2. U-Net 예측
            noise_pred = self.unet(
                latent_model_input, t, encoder_hidden_states=prompt_embeds,
                cross_attention_kwargs=cross_attention_kwargs, return_dict=False,
            )[0]

            # 3. CFG 적용
            if do_classifier_free_guidance:
                noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

            if do_classifier_free_guidance and guidance_rescale > 0.0:
                noise_pred = rescale_noise_cfg(noise_pred, noise_pred_text, guidance_rescale=guidance_rescale)

            # 4. Step (x_t -> x_t-1)
            latents = self.scheduler.step(noise_pred, t, latents, **extra_step_kwargs).prev_sample

            if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0):
                progress_bar.update()

    # Inference 끝! latents는 이제 x_0 입니다.
    latents_x0 = latents

    # =========================================================================
    # 2. Decode Images (for Rewards)
    # =========================================================================
    if not output_type == "latent":
        image = self.vae.decode(latents_x0 / self.vae.config.scaling_factor, return_dict=False)[0]
        image, has_nsfw_concept = self.run_safety_checker(image, device, prompt_embeds.dtype)
    else:
        image = latents_x0
        has_nsfw_concept = None

    if has_nsfw_concept is None:
        do_denormalize = [True] * image.shape[0]
    else:
        do_denormalize = [not has_nsfw for has_nsfw in has_nsfw_concept]

    image = self.image_processor.postprocess(image, output_type=output_type, do_denormalize=do_denormalize)

    # =========================================================================
    # 3. FPO Logic: Initial Loss Calculation (One-shot)
    # =========================================================================
    
    # 3-1. Random Sampling (t, eps)
    loss_t = torch.randint(0, self.scheduler.config.num_train_timesteps, (batch_size,), device=device).long()
    loss_eps = torch.randn_like(latents_x0)

    # 3-2. Re-noising (x0 -> xt)
    latents_xt = self.scheduler.add_noise(latents_x0, loss_eps, loss_t)

    # 3-3. Noise Prediction with CFG (Loss 계산용)
    if do_classifier_free_guidance:
        # CFG를 위해 입력 2배 (Uncond + Cond)
        latent_input = torch.cat([latents_xt] * 2)
        t_input = torch.cat([loss_t] * 2)
        # prompt_embeds는 이미 [neg, pos] 순서로 준비되어 있음
    else:
        latent_input = latents_xt
        t_input = loss_t

    noise_pred = self.unet(
        latent_input, t_input, encoder_hidden_states=prompt_embeds, return_dict=False
    )[0]

    # 3-4. Apply CFG Logic for Loss
    if do_classifier_free_guidance:
        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
        
        # Guidance Rescale (Optional but recommended if used in generation)
        if guidance_rescale > 0.0:
            noise_pred = rescale_noise_cfg(noise_pred, noise_pred_text, guidance_rescale=guidance_rescale)

    # 3-5. Compute MSE Loss
    if self.scheduler.config.prediction_type == "epsilon":
        target = loss_eps
    elif self.scheduler.config.prediction_type == "v_prediction":
        target = self.scheduler.get_velocity(latents_x0, loss_eps, loss_t)
    else:
        raise ValueError(f"Unknown prediction type {self.scheduler.config.prediction_type}")

    initial_loss = (noise_pred - target).pow(2).mean(dim=[1, 2, 3])

    return image, has_nsfw_concept, latents_x0, loss_t, loss_eps, initial_loss