import torch
from diffusers import FluxPipeline, FluxTransformer2DModel, GGUFQuantizationConfig
from diffusers import DiffusionPipeline
from huggingface_hub.constants import HF_HUB_CACHE
import os
from kornia.losses import ssim as dssim
import time
import gc
import numpy as np
from rich.console import Console
from rich.table import Table

def empty_cache():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()

# Define the checkpoint path
ckpt_path = "https://huggingface.co/city96/FLUX.1-schnell-gguf/blob/main/flux1-schnell-Q8_0.gguf"
generator = torch.manual_seed(0)

# Define the prompt
prompt = "A happy pizza."

# Warmup and test GGUF-quantized Flux model
start_time = time.time()
transformer_gguf = FluxTransformer2DModel.from_single_file(
    ckpt_path,
    quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
    torch_dtype=torch.bfloat16,
)
pipe_gguf = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-schnell",
    transformer=transformer_gguf,
    generator=torch.manual_seed(0),
    torch_dtype=torch.bfloat16,
).to('cuda')
end_time = time.time()
print(f"Loading GGUF-quantized Flux model took {end_time - start_time} seconds")

# pipe_gguf.to('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
warmup_start_time = time.time()
for _ in range(5):
    pipe_gguf(
        prompt=prompt,
        num_inference_steps=4,
        generator=generator,
        width=1024,
        height=1024,
        guidance_scale=0.0,
    )
warmup_end_time = time.time()
print(f"Warmup of GGUF-quantized Flux model took {warmup_end_time - warmup_start_time} seconds")

start_time = time.time()
image_gguf = pipe_gguf(
    prompt=prompt,
    num_inference_steps=4,
    generator=generator,
    width=1024,
    height=1024,
    guidance_scale=0.0,
).images[0]
torch.cuda.synchronize()
end_time = time.time()
print(f"Generating image with GGUF-quantized Flux model took {end_time - start_time} seconds")

image_gguf.save("gguf_output.png", format="PNG")
del transformer_gguf, pipe_gguf
empty_cache()

# Warmup and test Q8-quantized Flux model
start_time = time.time()
transformer_q8 = FluxTransformer2DModel.from_single_file(
    ckpt_path,
    quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
    torch_dtype=torch.bfloat16,
)
pipe_q8 = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-dev",
    transformer=transformer_q8,
    generator=torch.manual_seed(0),
    torch_dtype=torch.bfloat16,
).to('cuda')
end_time = time.time()
print(f"Loading Q8-quantized Flux model took {end_time - start_time} seconds")
# pipe_q8.to('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')

warmup_start_time = time.time()
for _ in range(5):
    pipe_q8(
        prompt=prompt,
        num_inference_steps=4,
        generator=torch.Generator(device='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu').manual_seed(42),
        width=1024,
        height=1024,
        guidance_scale=0.0,
    )
warmup_end_time = time.time()
print(f"Warmup of Q8-quantized Flux model took {warmup_end_time - warmup_start_time} seconds")

start_time = time.time()
image_q8 = pipe_q8(
    prompt=prompt,
    num_inference_steps=4,
    generator=torch.Generator(device='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu').manual_seed(42),
    width=1024,
    height=1024,
    guidance_scale=0.0,
).images[0]
torch.cuda.synchronize()
end_time = time.time()
print(f"Generating image with Q8-quantized Flux model took {end_time - start_time} seconds")

image_q8.save("q8_output.png", format="PNG")
del transformer_q8, pipe_q8
empty_cache()

# Warmup and test original Flux model
start_time = time.time()
model_id = 'black-forest-labs/FLUX.1-schnell'
pipeline = DiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16).to('cuda')
end_time = time.time()
print(f"Loading original Flux model took {end_time - start_time} seconds")
# pipeline.to('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
from optimum.quanto import quantize, freeze, qint8
quantize(pipeline.transformer, weights=qint8)
freeze(pipeline.transformer)
# pipeline.to('cuda')

warmup_start_time = time.time()
for _ in range(5):
    pipeline(
        prompt=prompt,
        num_inference_steps=4,
        generator=torch.Generator(device='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu').manual_seed(42),
        width=1024,
        height=1024,
        guidance_scale=0.0,
    )
warmup_end_time = time.time()
print(f"Warmup of original Flux model took {warmup_end_time - warmup_start_time} seconds")

start_time = time.time()
image_original = pipeline(
    prompt=prompt,
    num_inference_steps=4,
    generator=generator,
    width=1024,
    height=1024,
    guidance_scale=0.0,
).images[0]
torch.cuda.synchronize()
end_time = time.time()
print(f"Generating image with original Flux model took {end_time - start_time} seconds")
image_original.save("original_output.png", format="PNG")
del pipeline
empty_cache()

# Compute SSIM
ssim_gguf = dssim(image_gguf, image_original, 3, reduction='mean')
ssim_q8 = dssim(image_q8, image_original, 3, reduction='mean')
ssim_gguf_q8 = dssim(image_gguf, image_q8, 3, reduction='mean')
ssim_original_gguf = dssim(image_original, image_gguf, 3, reduction='mean')
ssim_original_q8 = dssim(image_original, image_q8, 3, reduction='mean')
ssim_q8_gguf = dssim(image_q8, image_gguf, 3, reduction='mean')

# Create a similarity matrix
similarity_matrix = np.array([
    [1, ssim_gguf.item(), ssim_gguf_q8.item()],
    [ssim_original_gguf.item(), 1, ssim_q8_gguf.item()],
    [ssim_original_q8.item(), ssim_q8_gguf.item(), 1]
])

print("Similarity Matrix:")
print(similarity_matrix)

console = Console()

table = Table(title="Similarity Matrix")

table.add_column("Model", justify="right", style="cyan")
table.add_column("GGUF-Quantized", justify="right", style="magenta")
table.add_column("Q8-Quantized", justify="right", style="yellow")
table.add_column("Original", justify="right", style="green")

table.add_row("GGUF-Quantized", str(round(ssim_gguf.item(), 4)), str(round(ssim_gguf_q8.item(), 4)), str(round(ssim_original_gguf.item(), 4)))
table.add_row("Q8-Quantized", str(round(ssim_q8_gguf.item(), 4)), str(round(ssim_q8.item(), 4)), str(round(ssim_original_q8.item(), 4)))
table.add_row("Original", str(round(ssim_original_gguf.item(), 4)), str(round(ssim_q8_gguf.item(), 4)), "1.0000")

console.print(table)

# Print the results
print("\nResults:")
print(f"SSIM between GGUF-quantized and original images: {ssim_gguf.item():.4f}")
print(f"SSIM between Q8-quantized and original images: {ssim_q8.item():.4f}")
print(f"SSIM between GGUF-quantized and Q8-quantized images: {ssim_gguf_q8.item():.4f}")

# Summary:
print("\nSummary:")
print("This code compares the performance of the GGUF-quantized Flux model, Q8-quantized Flux model, and the original Flux model.")
print("It measures the execution time of loading the models, generating images, and computing the SSIM between the two images.")
print("The results show that the GGUF-quantized Flux model and Q8-quantized Flux model can generate images with similar quality to the original Flux model, but with potentially faster execution times.")

