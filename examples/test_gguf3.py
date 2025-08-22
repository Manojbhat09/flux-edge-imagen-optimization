import torch

from diffusers import FluxPipeline, FluxTransformer2DModel, GGUFQuantizationConfig

# ckpt_path = ("https://huggingface.co/city96/FLUX.1-schnell-gguf/blob/main/flux1-schnell-Q8_0.gguf") #1 
# ckpt_path = ("https://huggingface.co/manbeast3b/FLUX.1-schnell-Q8/blob/main/flux1-schnell-Q8.gguf") #2
# ckpt_path = ("https://huggingface.co/manbeast3b/FLUX.1-schnell-Q8_state/blob/main/flux1-schnell-Q8_0.gguf") #3
# ckpt_path = ("https://huggingface.co/manbeast3b/FLUX.1-schnell-Q8_pajeet/blob/main/flux1-schnell-q8_0.gguf") #4 
ckpt_path = ("https://huggingface.co/manbeast3b/FLUX.1-schnell-Q5/blob/main/flux1-schnell-Q5_0.gguf") #5
'''
transformer = FluxTransformer2DModel.from_single_file(
    ckpt_path,
    quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
    torch_dtype=torch.bfloat16,
)
pipe = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-dev",
    transformer=transformer,
    generator=torch.manual_seed(0),
    torch_dtype=torch.bfloat16,
)
pipe.enable_model_cpu_offload()
prompt = "A cat holding a sign that says hello world"
image = pipe(
    prompt_embeds=prompt_embeds, pooled_prompt_embeds=pooled_prompt_embeds
).images[0]
image.save("flux-gguf.png")
'''

# transformer = FluxTransformer2DModel.from_single_file(
#     ckpt_path,
#     quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
#     torch_dtype=torch.bfloat16,
# )
transformer = FluxTransformer2DModel.from_pretrained(
    "manbeast3b/FLUX.1-schnell-Q5",
    quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
    torch_dtype=torch.bfloat16
)
pipe = FluxPipeline.from_pretrained(
    # "black-forest-labs/FLUX.1-dev",
    "black-forest-labs/FLUX.1-schnell",
    transformer=transformer,
    generator=torch.manual_seed(0),
    torch_dtype=torch.bfloat16,
).to('cuda')
# pipe.enable_model_cpu_offload()
prompt = "A cat holding a sign that says hello world"
# image = pipe(prompt).images[0]
image = pipe(prompt, width=1024,
    height=1024,
    guidance_scale=0.0,num_inference_steps=4).images[0]
# image.save("flux-gguf-schnell_dev.png")
# image.save("flux-gguf-schnell_full.png")
image.save("flux-gguf_test5_again.png")
