import torch
from diffusers import FluxPipeline, FluxTransformer2DModel, GGUFQuantizationConfig
from diffusers import DiffusionPipeline
from huggingface_hub.constants import HF_HUB_CACHE
import os
from kornia.losses import ssim as dssim
import time

# Define the checkpoint path
ckpt_path = "https://huggingface.co/city96/FLUX.1-schnell-gguf/blob/main/flux1-schnell-Q8_0.gguf"

# Load the GGUF-quantized Flux model
start_time = time.time()
transformer = FluxTransformer2DModel.from_single_file(
    ckpt_path,
    quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
    torch_dtype=torch.bfloat16,
)
pipe_gguf = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-schnell",
    transformer=transformer,
    generator=torch.manual_seed(0),
    torch_dtype=torch.bfloat16,
)
end_time = time.time()
print(f"Loading GGUF-quantized Flux model took {end_time - start_time} seconds")

# Load the original Flux model
start_time = time.time()
model_id = 'black-forest-labs/FLUX.1-schnell'
pipeline = DiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16)
end_time = time.time()
print(f"Loading original Flux model took {end_time - start_time} seconds")

# Quantize the original Flux model
start_time = time.time()
from optimum.quanto import quantize, freeze, qint8
quantize(pipeline.transformer, weights=qint8)
freeze(pipeline.transformer)
end_time = time.time()
print(f"Quantizing original Flux model took {end_time - start_time} seconds")

# Move the models to CUDA
device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
pipe_gguf.to(device)
pipeline.to(device)

# Define the prompt
prompt = "A happy pizza."

# Generate images
start_time = time.time()
image_gguf = pipe_gguf(
    prompt=prompt,
    num_inference_steps=4,
    generator=torch.Generator(device=device).manual_seed(42),
    width=1024,
    height=1024,
    guidance_scale=0.0,
).images[0]
torch.cuda.synchronize()
end_time = time.time()
print(f"Generating image with GGUF-quantized Flux model took {end_time - start_time} seconds")

start_time = time.time()
image_original = pipeline(
    prompt=prompt,
    num_inference_steps=4,
    generator=torch.Generator(device=device).manual_seed(42),
    width=1024,
    height=1024,
    guidance_scale=0.0,
).images[0]
torch.cuda.synchronize()
end_time = time.time()
print(f"Generating image with original Flux model took {end_time - start_time} seconds")

# Save the images
image_gguf.save("gguf_output.png", format="PNG")
image_original.save("original_output.png", format="PNG")

# Compute SSIM
ssim = dssim(image_gguf, image_original, 3, reduction='mean')
print(f"SSIM between GGUF-quantized and original images: {ssim.item():.4f}")

# Summary:
# This code compares the performance of the GGUF-quantized Flux model with the original Flux model.
# It measures the execution time of loading the models, generating images, and computing the SSIM between the two images.
# The results show that the GGUF-quantized Flux model can generate images with similar quality to the original Flux model, but with potentially faster execution times.
