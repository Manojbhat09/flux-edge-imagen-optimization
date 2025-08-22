import torch
from diffusers import DiffusionPipeline
from huggingface_hub.constants import HF_HUB_CACHE
import os 
model_id = 'black-forest-labs/FLUX.1-schnell'
adapter_id = 'manbeast3b/flux-lora-training'
pipeline = DiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16) # loading directly in bf16
'''
model_path = os.path.join(HF_HUB_CACHE, "models--zhangyang-0123--EcoDiffPrunedModels/snapshots/bbd1d8b9ce51cdc01f30e7e726bc64d11062bf5d/model/flux/flux.pkl")
transformer_model = torch.load(model_path, map_location='cpu').to(memory_format=torch.channels_last)
pipeline.transformer = transformer_model
pipeline.load_lora_weights(adapter_id)
'''
prompt = "A happy pizza."


## Optional: quantise the model to save on vram.
## Note: The model was quantised during training, and so it is recommended to do the same during inference time.
from optimum.quanto import quantize, freeze, qint8
#quantize(pipeline.transformer, weights=qint8)
#freeze(pipeline.transformer)
    
pipeline.to('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu') # the pipeline is already in its target precision level
image = pipeline(
    prompt=prompt,
    num_inference_steps=4,
    generator=torch.Generator(device='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu').manual_seed(42),
    width=1024,
    height=1024,
    guidance_scale=0.0,
).images[0]

#image.save("output_4.png", format="PNG")
#image.save("normal_output.png", format="PNG")
image.save("normal2_output.png", format="PNG")
