import torch
from diffusers import AutoencoderTiny
import logging
from pathlib import Path
from typing import Dict, Tuple
from thop import profile
import json
from tqdm import tqdm
import copy
import torch.nn.utils.prune as prune

class ModelAnalyzer:
    # ... (previous ModelAnalyzer code remains the same) ...
    pass

class ModelAnalyzer:
    def __init__(self, save_dir: str = "analysis_results"):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.INFO)

        def calculate_flops(self, model, input_size: Tuple) -> Dict[str, float]:
            """Calculate FLOPs and MACs."""
            try:
                input_tensor = torch.randn(1, *input_size).to(torch.bfloat16)
                flops, params = profile(model, inputs=(input_tensor,))
                return {
                    "flops": flops,
                    "macs": flops / 2,
                    "flops_g": flops / 1e9,
                    "macs_g": (flops / 2) / 1e9
                }
            except Exception as e:
                self.logger.error(f"Error calculating FLOPs: {str(e)}")
                return {"flops": 0, "macs": 0, "flops_g": 0, "macs_g": 0}
    
        def count_parameters(self, model) -> Dict[str, int]:
            """Count total and non-zero parameters in the model."""
            total_params = sum(p.numel() for p in model.parameters())
            nonzero_params = sum(torch.count_nonzero(p) for p in model.parameters())
            return {
                "total_params": total_params,
                "nonzero_params": nonzero_params.item(),
                "sparsity": 1 - (nonzero_params.item() / total_params)
            }
    
        def get_layer_sparsity(self, model) -> Dict[str, float]:
            """Calculate sparsity for each layer."""
            layer_sparsity = {}
            for name, module in model.named_modules():
                if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
                    weight = module.weight.data
                    total = weight.numel()
                    nonzero = torch.count_nonzero(weight).item()
                    sparsity = 1 - (nonzero / total)
                    layer_sparsity[name] = float(sparsity)
            return layer_sparsity
    
        def get_model_size(self, model) -> Dict[str, float]:
            """Calculate model size in different formats."""
            state_dict = model.state_dict()
            model_size = sum(param.numel() * param.element_size() for param in model.parameters())
            return {
                "size_bytes": model_size,
                "size_mb": model_size / (1024 * 1024),
                "size_gb": model_size / (1024 * 1024 * 1024)
            }

def apply_l1_pruning(model, amount=0.1):
    """Apply L1 unstructured pruning to model."""
    model = copy.deepcopy(model)

    # Prune encoder
    for name, module in model.encoder.named_modules():
        if isinstance(module, torch.nn.Conv2d):
            prune.l1_unstructured(module, name='weight', amount=amount)
            prune.remove(module, 'weight')
    # Prune decoder
    for name, module in model.decoder.named_modules():
        if isinstance(module, torch.nn.Conv2d):
            prune.l1_unstructured(module, name='weight', amount=amount)
            prune.remove(module, 'weight')
    return model

def analyze_model_components(model, analyzer):
    """Analyze encoder and decoder separately with their correct input sizes."""
    # Encoder analysis (input: image)
    encoder_input_size = (3, 224, 224)
    encoder_flops = analyzer.calculate_flops(model.encoder, encoder_input_size)
    encoder_params = analyzer.count_parameters(model.encoder)
    encoder_size = analyzer.get_model_size(model.encoder)
    encoder_sparsity = analyzer.get_layer_sparsity(model.encoder)

    # Decoder analysis (input: latent)
    decoder_input_size = (16, 3, 3)
    decoder_flops = analyzer.calculate_flops(model.decoder, decoder_input_size)
    decoder_params = analyzer.count_parameters(model.decoder)
    decoder_size = analyzer.get_model_size(model.decoder)
    decoder_sparsity = analyzer.get_layer_sparsity(model.decoder)

    return {
        'encoder': {
            'flops': encoder_flops,
            'parameters': encoder_params,
            'model_size': encoder_size,
            'layer_sparsity': encoder_sparsity
        },
        'decoder': {
            'flops': decoder_flops,
            'parameters': decoder_params,
            'model_size': decoder_size,
            'layer_sparsity': decoder_sparsity
        }
    }

def print_comparison(original_analysis, pruned_analysis, component_name):
    """Print comparison between original and pruned versions."""
    print(f"\n=== {component_name} Comparison ===")

    # Parameters comparison
    orig_params = original_analysis['parameters']['total_params']
    pruned_nonzero = pruned_analysis['parameters']['nonzero_params']
    param_reduction = (1 - pruned_nonzero/orig_params) * 100

    print(f"\nParameters:")
    print(f"Original: {orig_params:,}")
    print(f"After pruning (non-zero): {pruned_nonzero:,}")
    print(f"Reduction: {param_reduction:.2f}%")

    # FLOPs comparison
    orig_flops = original_analysis['flops']['flops']
    pruned_flops = pruned_analysis['flops']['flops']
    flops_reduction = (1 - pruned_flops/orig_flops) * 100

    print(f"\nFLOPs:")
    print(f"Original: {orig_flops:,}")
    print(f"After pruning: {pruned_flops:,}")
    print(f"Reduction: {flops_reduction:.2f}%")

    # Size comparison
    orig_size = original_analysis['model_size']['size_mb']
    pruned_size = pruned_analysis['model_size']['size_mb']
    size_reduction = (1 - pruned_size/orig_size) * 100

    print(f"\nModel Size (MB):")
    print(f"Original: {orig_size:.2f}")
    print(f"After pruning: {pruned_size:.2f}")
    print(f"Reduction: {size_reduction:.2f}%")

    # Layer-wise sparsity comparison
    print("\nLayer-wise Sparsity After Pruning:")
    for layer_name, sparsity in pruned_analysis['layer_sparsity'].items():
        print(f"- {layer_name}: {sparsity*100:.2f}%")


def count_parameters(model) -> Dict[str, int]:
    """Count total and non-zero parameters in the model."""
    total_params = 0
    nonzero_params = 0

    for param in model.parameters():
        total_params += param.numel()
        nonzero_params += torch.count_nonzero(param).item()

    return {
        "total_params": total_params,
        "nonzero_params": nonzero_params,
        "sparsity": 1 - (nonzero_params / total_params)
    }

def get_model_size(model, count_zeros=False) -> Dict[str, float]:
    """
    Calculate model size in different formats.
    Args:
        model: The PyTorch model
        count_zeros: If False, only count non-zero parameters for size calculation
    """
    total_size = 0
    for param in model.parameters():
        if count_zeros:
            param_size = param.numel() * param.element_size()
        else:
            # Only count non-zero parameters
            param_size = torch.count_nonzero(param).item() * param.element_size()
        total_size += param_size

    return {
        "size_bytes": total_size,
        "size_mb": total_size / (1024 * 1024),
        "size_gb": total_size / (1024 * 1024 * 1024),
        "counted_zeros": count_zeros
    }

def print_comparison(original_analysis, pruned_analysis, component_name):
    """Print comparison between original and pruned versions."""
    print(f"\n=== {component_name} Comparison ===")

    # Parameters comparison
    orig_params = original_analysis['parameters']['total_params']
    orig_nonzero = original_analysis['parameters']['nonzero_params']
    pruned_nonzero = pruned_analysis['parameters']['nonzero_params']
    param_reduction = (1 - pruned_nonzero/orig_nonzero) * 100

    print(f"\nParameters:")
    print(f"Original total: {orig_params:,}")
    print(f"Original non-zero: {orig_nonzero:,}")
    print(f"After pruning (non-zero): {pruned_nonzero:,}")
    print(f"Actual reduction: {param_reduction:.2f}%")

    # Model Size comparison (excluding zeros)
    orig_size = original_analysis['model_size']['size_mb']
    pruned_size = pruned_analysis['model_size']['size_mb']
    size_reduction = (1 - pruned_size/orig_size) * 100

    print(f"\nModel Size (MB, counting only non-zero parameters):")
    print(f"Original: {orig_size:.2f}")
    print(f"After pruning: {pruned_size:.2f}")
    print(f"Actual reduction: {size_reduction:.2f}%")

    # Storage Size (including zeros)
    storage_size = pruned_analysis['storage_size']['size_mb']
    print(f"\nStorage Size (MB, including zero parameters): {storage_size:.2f}")

    print("\nLayer-wise Sparsity After Pruning:")
    for layer_name, sparsity in pruned_analysis['layer_sparsity'].items():
        print(f"- {layer_name}: {sparsity*100:.2f}%")

def analyze_model_components(model, analyzer):
    """Analyze encoder and decoder separately with their correct input sizes."""
    results = {}
    for component_name, component in [('encoder', model.encoder), ('decoder', model.decoder)]:
        input_size = (3, 224, 224) if component_name == 'encoder' else (16, 3, 3)

        results[component_name] = {
            'flops': analyzer.calculate_flops(component, input_size),
            'parameters': count_parameters(component),
            'model_size': get_model_size(component, count_zeros=False),  # Size without zeros
            'storage_size': get_model_size(component, count_zeros=True),  # Actual storage size
            'layer_sparsity': analyzer.get_layer_sparsity(component)
        }

    return results

def test_model_pruning_analysis():
    # Initialize analyzer
    analyzer = ModelAnalyzer(save_dir="taesd_analysis")

    # Load original model
    print("Loading TAESD model...")
    original_model = AutoencoderTiny.from_pretrained("madebyollin/taef1", torch_dtype=torch.bfloat16)

    # Analyze original model
    print("\nAnalyzing original model...")
    original_analysis = analyze_model_components(original_model, analyzer)

    # Apply pruning
    print("\nApplying L1 pruning...")
    pruning_amount = 0.1  # 10% pruning
    pruned_model = apply_l1_pruning(original_model, amount=pruning_amount)

    # Analyze pruned model
    print("\nAnalyzing pruned model...")
    pruned_analysis = analyze_model_components(pruned_model, analyzer)

    # Print comparisons
    print_comparison(
        original_analysis['encoder'],
        pruned_analysis['encoder'],
        "Encoder"
    )

    print_comparison(
        original_analysis['decoder'],
        pruned_analysis['decoder'],
        "Decoder"
    )

    # Calculate and print total metrics
    total_orig_params = (original_analysis['encoder']['parameters']['total_params'] +
                        original_analysis['decoder']['parameters']['total_params'])
    total_pruned_params = (pruned_analysis['encoder']['parameters']['nonzero_params'] +
                          pruned_analysis['decoder']['parameters']['nonzero_params'])
    total_param_reduction = (1 - total_pruned_params/total_orig_params) * 100

    print("\n=== Total Model Comparison ===")
    print(f"Total Parameters:")
    print(f"Original: {total_orig_params:,}")
    print(f"After pruning (non-zero): {total_pruned_params:,}")
    print(f"Total reduction: {total_param_reduction:.2f}%")

    # Save analysis results
    analysis_results = {
        'pruning_amount': pruning_amount,
        'original': original_analysis,
        'pruned': pruned_analysis,
        'comparison': {
            'total_parameter_reduction': total_param_reduction,
            'encoder_parameter_reduction': (1 - pruned_analysis['encoder']['parameters']['nonzero_params']/
                                         original_analysis['encoder']['parameters']['total_params']) * 100,
            'decoder_parameter_reduction': (1 - pruned_analysis['decoder']['parameters']['nonzero_params']/
                                         original_analysis['decoder']['parameters']['total_params']) * 100
        }
    }

    with open('taesd_analysis/pruning_analysis.json', 'w') as f:
        json.dump(analysis_results, f, indent=4, default=str)

    print("\nDetailed analysis saved to 'taesd_analysis/pruning_analysis.json'")

if __name__ == "__main__":
    test_model_pruning_analysis()

# Created/Modified files during execution:
# - taesd_analysis/
#   └── pruning_analysis.json
