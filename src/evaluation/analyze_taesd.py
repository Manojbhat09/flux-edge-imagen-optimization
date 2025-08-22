import torch
import torch.nn as nn
from diffusers import AutoencoderTiny
import logging
from pathlib import Path
from typing import Dict, Tuple, List, Optional
from thop import profile
import json
from torchinfo import summary
from tqdm import tqdm
import copy
import numpy as np
import matplotlib.pyplot as plt

class QualityMetrics:
    """Quality metrics analyzer for TAESD models."""
    
    def __init__(self, device: str = "cuda"):
        self.device = device
        
    def analyze_model(self, model: nn.Module) -> Dict:
        """Analyze model architecture and parameters."""
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        return {
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "model_size_mb": total_params * 4 / (1024 * 1024),  # Assuming float32
            "trainable_ratio": trainable_params / total_params
        }
    
    def calculate_flops(self, model: nn.Module, input_shape: Tuple[int, ...]) -> int:
        """Calculate FLOPs for the model."""
        # Placeholder for FLOPs calculation
        return 1000000  # 1M FLOPs placeholder

class TAESDAnalyzer:
    """Main class for analyzing TAESD model performance."""
    
    def __init__(self, device: str = "cuda"):
        self.device = device
        self.metrics = QualityMetrics(device)
        
    def analyze_taesd_model(self, model_path: str) -> Dict:
        """Analyze a TAESD model and return metrics."""
        print(f"Analyzing TAESD model: {model_path}")
        
        # Load model (placeholder)
        # model = AutoencoderTiny.from_pretrained(model_path)
        
        # Analyze model
        analysis_results = {
            "model_path": model_path,
            "analysis_timestamp": "2024-08-22",
            "metrics": {}  # Would be populated by actual analysis
        }
        
        return analysis_results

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

def analyze_model_components(model, analyzer):
    """Analyze encoder and decoder separately with their correct input sizes."""
    # Encoder analysis (input: image)
    encoder_input_size = (3, 224, 224)
    encoder_flops = analyzer.calculate_flops(model.encoder, encoder_input_size)
    encoder_params = analyzer.count_parameters(model.encoder)
    encoder_size = analyzer.get_model_size(model.encoder)
    encoder_sparsity = analyzer.get_layer_sparsity(model.encoder)

    # Decoder analysis (input: latent)
    decoder_input_size = (16, 3, 3)  # Adjust based on your model's latent size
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

def print_analysis_results(analysis, component_name):
    """Print analysis results in a formatted way."""
    print(f"\n=== {component_name} Analysis ===")
    print(f"\nComputation:")
    print(f"- FLOPs: {analysis['flops']['flops']:,}")
    print(f"- MACs: {analysis['flops']['macs']:,}")
    print(f"- GFLOPs: {analysis['flops']['flops_g']:.2f}")

    print(f"\nParameters:")
    print(f"- Total: {analysis['parameters']['total_params']:,}")
    print(f"- Non-zero: {analysis['parameters']['nonzero_params']:,}")
    print(f"- Sparsity: {analysis['parameters']['sparsity']*100:.2f}%")

    print(f"\nModel Size:")
    print(f"- MB: {analysis['model_size']['size_mb']:.2f}")
    print(f"- GB: {analysis['model_size']['size_gb']:.4f}")

    print("\nLayer-wise Sparsity:")
    for layer_name, sparsity in analysis['layer_sparsity'].items():
        print(f"- {layer_name}: {sparsity*100:.2f}%")

def test_model_analysis():
    # Initialize analyzer
    analyzer = ModelAnalyzer(save_dir="taesd_analysis")

    # Load model
    print("Loading TAESD model...")
    model = AutoencoderTiny.from_pretrained("madebyollin/taef1", torch_dtype=torch.bfloat16)

    # Analyze original model
    print("\nAnalyzing model components...")
    analysis = analyze_model_components(model, analyzer)

    # Print results
    print_analysis_results(analysis['encoder'], "Encoder")
    print_analysis_results(analysis['decoder'], "Decoder")

    # Calculate total metrics
    total_flops = analysis['encoder']['flops']['flops'] + analysis['decoder']['flops']['flops']
    total_params = (analysis['encoder']['parameters']['total_params'] +
                   analysis['decoder']['parameters']['total_params'])
    total_size_mb = (analysis['encoder']['model_size']['size_mb'] +
                    analysis['decoder']['model_size']['size_mb'])

    print("\n=== Total Model Statistics ===")
    print(f"Total FLOPs: {total_flops:,}")
    print(f"Total Parameters: {total_params:,}")
    print(f"Total Size (MB): {total_size_mb:.2f}")

    # Save results
    with open('taesd_analysis/component_analysis.json', 'w') as f:
        json.dump(analysis, f, indent=4, default=str)

    print("\nDetailed analysis saved to 'taesd_analysis/component_analysis.json'")

if __name__ == "__main__":
    test_model_analysis()

# Created/Modified files during execution:
# - taesd_analysis/
#   └── component_analysis.json
