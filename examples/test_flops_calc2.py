import torch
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

# Calculate FLOPs and MACs for the encoder
encoder_result = calculate_flops(model.encoder, input_size)
print("\nEncoder:")
print("FLOPs:", encoder_result["flops"])
print("MACs:", encoder_result["macs"])

input_size=( 16, 3, 3)

# Calculate FLOPs and MACs for the decoder
decoder_result = calculate_flops(model.decoder, input_size)
print("\nDecoder:")
print("FLOPs:", decoder_result["flops"])
print("MACs:", decoder_result["macs"])

# Check that the model is not modified
assert model == original_model, "Model was modified during calculation"
