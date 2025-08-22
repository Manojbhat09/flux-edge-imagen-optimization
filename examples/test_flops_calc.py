import torch
#from import AutoencoderTiny
from diffusers import FluxPipeline, AutoencoderTiny
import copy
from thop import profile

def calculate_flops(model, input_size):
    """Calculate FLOPs and MACs."""
    input_tensor = torch.randn(1, *input_size).to(torch.bfloat16)
    flops, params = profile(model, inputs=(input_tensor,))
    return {
        "flops": flops,
        "macs": flops / 2  # Multiply-Accumulate operations
    }

# Load the pre-trained model
model = AutoencoderTiny.from_pretrained("madebyollin/taef1", torch_dtype=torch.bfloat16)
original_model = copy.deepcopy(model)

# Set input size
input_size = (3, 224, 224)  # e.g. typical image size for this model

# Calculate FLOPs and MACs
result = calculate_flops(model, input_size)

# Print the results
print("FLOPs:", result["flops"])
print("MACs:", result["macs"])

# Check that the model is not modified
assert model == original_model, "Model was modified during calculation"
