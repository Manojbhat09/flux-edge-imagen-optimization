import torch

from diffusers import FluxPipeline, FluxTransformer2DModel, GGUFQuantizationConfig
from huggingface_hub.constants import HF_HUB_CACHE
ckpt_path = ("https://huggingface.co/city96/FLUX.1-schnell-gguf/blob/main/flux1-schnell-Q8_0.gguf")
# ckpt_path = ("https://huggingface.co/manbeast3b/FLUX.1-schnell-Q8/blob/main/flux1-schnell-Q8.gguf")
# ckpt_path = ("https://huggingface.co/manbeast3b/FLUX.1-schnell-Q8_state/blob/main/flux1-schnell-Q8_0.gguf")

transformer = FluxTransformer2DModel.from_single_file(
    ckpt_path,
    quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
    torch_dtype=torch.bfloat16,
)
pipe = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-schnell",
    transformer=transformer,
    generator=torch.manual_seed(0),
    torch_dtype=torch.bfloat16,
)
pipe.enable_model_cpu_offload()
prompt = "A cat holding a sign that says hello world"
image = pipe(
    prompt_embeds=prompt_embeds, pooled_prompt_embeds=pooled_prompt_embeds
).images[0]
image.save("flux-gguf_test1.png")


# ### pipe and then transformer for schnell and same quant
# import os
# pipe = FluxPipeline.from_pretrained(
#     # "black-forest-labs/FLUX.1-dev",
#     "black-forest-labs/FLUX.1-schnell",
#     generator=torch.manual_seed(0),
#     torch_dtype=torch.bfloat16,
# )

# curr_ckpt = os.path.join(HF_HUB_CACHE, "models--manbeast3b--FLUX.1-schnell-Q8/snapshots/4b11963f4914a0e963bbe8ae7b3eee5e616eb924/flux1-schnell-Q8.gguf")
# #curr_ckpt = os.path.join(HF_HUB_CACHE, "models--manbeast3b--FLUX.1-schnell-Q8_state/snapshots/e0ecdedc5b7d2ec24da1fd9b2817d7d4dbd3ae60/flux1-schnell-Q8_0.gguf")

# transformer = FluxTransformer2DModel.from_single_file(
#         curr_ckpt,
#         # config=pipe.transformer.config,
#         quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
#         torch_dtype=torch.bfloat16,
#         local_files_only=True, 
#         use_safetensors=False,
#     )

# '''
# ### transformer and then pipe for the same quant but for dev
# import os
# transformer = FluxTransformer2DModel.from_single_file(
#     ckpt_path,
#     quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
#     torch_dtype=torch.bfloat16,
# )

# pipe = FluxPipeline.from_pretrained(
#     "black-forest-labs/FLUX.1-dev",
#     generator=torch.manual_seed(0),
#     torch_dtype=torch.bfloat16,
# )
# pipe.transformer = transformer
# pipe.to("cuda")
# '''

# # pipe.enable_model_cpu_offload()
# prompt = "A cat holding a sign that says hello world"
# # image = pipe(prompt).images[0]
# image = pipe(prompt, width=1024,
#     height=1024,
#     guidance_scale=0.0,num_inference_steps=4).images[0]
# # image.save("flux-gguf-schnell_dev.png")
# # image.save("flux-gguf-schnell_full.png")
# # image.save("flux-gguf-schnell_trygguf_dev.png")
# image.save("flux-gguf-schnell_trygguf_schnell_other.png")
