# import torch
# import torch.nn.utils.prune as prune
# import torch.nn as nn
# import torchvision.transforms.functional as TF
# from torch.utils.data import DataLoader, Dataset
# from datasets import load_dataset
# import copy
# import logging
# import numpy as np
# from typing import Tuple, List, Dict, Optional
# from dataclasses import dataclass
# import matplotlib.pyplot as plt
# from tqdm import tqdm
# import wandb  # For experiment tracking
# import torch
# from diffusers import FluxPipeline, AutoencoderTiny
# import random
# from PIL import Image

# import numpy as np
# from thop import profile  # for FLOPs calculation
# import os
# from pathlib import Path
# import json
# from torchinfo import summary
# import json

# exp_name = "eagle3"

# # Configuration
# @dataclass
# class PruningConfig:
#     # hw: Tuple[int, int] = (256, 256)
#     hw: int =  256
#     batch_size: int = 8
#     num_workers: int = 4
#     learning_rate: float = 1e-4
#     fine_tuning_epochs: int = 20
#     pruning_amounts: List[float] = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35,  0.4, 0.45, 0.5, 0.55)
#     iterative_pruning_steps: int = 10
#     iterative_pruning_epochs: int = 10
#     dataset_size: int = 100
#     use_wandb: bool = True
#     device: str = "cuda" if torch.cuda.is_available() else "cpu"


# class ModelAnalyzer:
#     def __init__(self, save_dir: str = "pruning_results"):
#         self.save_dir = Path(save_dir)
#         self.save_dir.mkdir(parents=True, exist_ok=True)

#     def calculate_flops(self, model: nn.Module, input_size: Tuple) -> Dict[str, float]:
#         """
#         Calculate FLOPs and MACs.
#         input_size should be (channels, height, width) for images
#         """
#         # Ensure input_size is properly formatted
#         if len(input_size) == 2:  # If only (height, width) is provided
#             # Assume 3 channels for RGB images
#             input_size = (3, *input_size)

#         try:
#             # Create input tensor with batch dimension
#             input_tensor = torch.randn(1, *input_size).to(next(model.parameters()).device)
#             flops, params = profile(model, inputs=(input_tensor,))
#             return {
#                 "flops": flops,
#                 "macs": flops / 2,  # Multiply-Accumulate operations
#                 "flops_g": flops / 1e9,  # Convert to GFLOPs
#                 "macs_g": (flops / 2) / 1e9  # Convert to GMACs
#             }
#         except Exception as e:
#             print(f"Error calculating FLOPs: {str(e)}")
#             return {
#                 "flops": 0,
#                 "macs": 0,
#                 "flops_g": 0,
#                 "macs_g": 0
#             }

# class PruningConfig:
#     def __init__(self):
#         self.hw = (3, 256, 256)  # (channels, height, width)
#         self.batch_size = 8
#         self.num_workers = 4
#         self.learning_rate = 1e-3
#         self.fine_tuning_epochs = 10
#         self.pruning_amounts = [0.1, 0.2, 0.3, 0.4, 0.5]
#         self.iterative_pruning_steps = 5
#         self.iterative_pruning_epochs = 5
#         self.dataset_size = 100
#         self.use_wandb = True
#         self.device = "cuda" if torch.cuda.is_available() else "cpu"

# class ModelPruner:
#     def analyze_model(self, model: nn.Module, input_size: Tuple) -> Dict:
#         """Comprehensive model analysis."""
#         # Ensure input_size is properly formatted
#         if len(input_size) == 2:
#             input_size = (3, *input_size)

#         analysis = {
#             'parameters': self.analyzer.count_parameters(model),
#             'flops': self.analyzer.calculate_flops(model, input_size),
#             'layer_sparsity': self.analyzer.get_layer_sparsity(model),
#             'model_size': self.analyzer.get_model_size(model),
#             'memory_usage': self.analyzer.get_memory_usage(model)
#         }

#         # Add model summary
#         try:
#             model_summary = summary(model,
#                                   input_size=(1, *input_size),
#                                   verbose=0,
#                                   device=self.config.device)
#             analysis['model_summary'] = str(model_summary)
#         except Exception as e:
#             print(f"Error generating model summary: {str(e)}")
#             analysis['model_summary'] = "Error generating summary"

#         return analysis

# def main():
#     # Initialize configuration with proper input size
#     config = PruningConfig()

#     # Initialize model and pruner
#     model = TAESD()  # Your model initialization
#     pruner = ModelPruner(model, config)

#     # Analyze original model
#     original_analysis = pruner.analyze_model(model, config.hw)

#     # Your pruning code here
#     pruned_model = # ... your pruning implementation ...

#     # Analyze pruned model
#     pruned_analysis = pruner.analyze_model(pruned_model, config.hw)

#     # Print analysis results
#     print("\nOriginal Model Analysis:")
#     print(f"Parameters: {original_analysis['parameters']}")
#     print(f"FLOPs: {original_analysis['flops']['flops_g']:.2f} GFLOPs")
#     print(f"Model Size: {original_analysis['model_size']['size_mb']:.2f} MB")

#     print("\nPruned Model Analysis:")
#     print(f"Parameters: {pruned_analysis['parameters']}")
#     print(f"FLOPs: {pruned_analysis['flops']['flops_g']:.2f} GFLOPs")
#     print(f"Model Size: {pruned_analysis['model_size']['size_mb']:.2f} MB")

#     # Calculate reduction percentages
#     params_reduction = (1 - pruned_analysis['parameters']['nonzero_params'] /
#                        original_analysis['parameters']['total_params']) * 100
#     flops_reduction = (1 - pruned_analysis['flops']['flops'] /
#                       original_analysis['flops']['flops']) * 100
#     size_reduction = (1 - pruned_analysis['model_size']['size_mb'] /
#                      original_analysis['model_size']['size_mb']) * 100

#     print("\nReduction Analysis:")
#     print(f"Parameters Reduction: {params_reduction:.2f}%")
#     print(f"FLOPs Reduction: {flops_reduction:.2f}%")
#     print(f"Model Size Reduction: {size_reduction:.2f}%")

# if __name__ == "__main__":
#     main()


import torch
from diffusers import AutoencoderTiny
import logging
from pathlib import Path
from typing import Dict, Tuple
from thop import profile
import json
from torchinfo import summary
from tqdm import tqdm
import copy

import torch
import torch.nn.utils.prune as prune
import torch.nn as nn
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset
import copy
import logging
import numpy as np
from typing import Tuple, List, Dict, Optional
from dataclasses import dataclass
import matplotlib.pyplot as plt
from tqdm import tqdm
import wandb  # For experiment tracking
import torch
from diffusers import FluxPipeline, AutoencoderTiny
import random
from PIL import Image

import numpy as np
from thop import profile  # for FLOPs calculation
import os
from pathlib import Path
import json
from torchinfo import summary
import json

class ModelAnalyzer:
    def __init__(self, save_dir: str = "analysis_results"):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.logger = self._setup_logging()

    def _setup_logging(self):
        logger = logging.getLogger(__name__)
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler()
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        return logger

    def count_parameters(self, model) -> Dict[str, int]:
        """Count total and non-zero parameters in the model."""
        total_params = sum(p.numel() for p in model.parameters())
        nonzero_params = sum(torch.count_nonzero(p) for p in model.parameters())
        return {
            "total_params": total_params,
            "nonzero_params": nonzero_params.item(),
            "sparsity": 1 - (nonzero_params.item() / total_params)
        }

    def calculate_flops(self, model, input_size: Tuple) -> Dict[str, float]:
        """Calculate FLOPs and MACs."""
        if len(input_size) == 2:
            input_size = (3, *input_size)

        try:
            input_tensor = torch.randn(1, *input_size).to(next(model.parameters()).device).to(torch.bfloat16)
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

    def analyze_model(self, model, input_size: Tuple) -> Dict:
        """Comprehensive model analysis."""
        self.logger.info("Starting model analysis...")

        analysis = {
            'parameters': self.count_parameters(model),
            'flops': self.calculate_flops(model, input_size),
            'layer_sparsity': self.get_layer_sparsity(model),
            'model_size': self.get_model_size(model)
        }
        import pdb; pdb.set_trace()
        try:
            model_summary = summary(model,input_size=(1, *input_size),verbose=0,device=next(model.parameters()).device)
            analysis['model_summary'] = str(model_summary)
        except Exception as e:
            self.logger.error(f"Error generating model summary: {str(e)}")
            analysis['model_summary'] = "Error generating summary"

        # Save analysis results
        self.save_analysis(analysis)
        return analysis

    def analyze_submodels(self, model, input_size: Tuple) -> Dict:
        """Analyze encoder and decoder separately."""
        encoder_analysis = self.analyze_model(model.encoder, input_size)
        decoder_analysis = self.analyze_model(model.decoder, input_size)

        return {
            'encoder': encoder_analysis,
            'decoder': decoder_analysis,
            'full_model': self.analyze_model(model, input_size)
        }

    def save_analysis(self, analysis: Dict):
        """Save analysis results to JSON file."""
        analysis_file = self.save_dir / "model_analysis.json"

        # Convert any torch tensors or non-serializable types to regular Python types
        def convert_to_serializable(obj):
            if torch.is_tensor(obj):
                return obj.item() if obj.numel() == 1 else obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [convert_to_serializable(x) for x in obj]
            return obj

        serializable_analysis = convert_to_serializable(analysis)

        with open(analysis_file, 'w') as f:
            json.dump(serializable_analysis, f, indent=4)


def prune_model(model, amount: float):
    """Apply pruning to both encoder and decoder."""
    model_copy = copy.deepcopy(model)

    # Prune encoder
    for name, module in model_copy.encoder.named_modules():
        if isinstance(module, torch.nn.Conv2d):
            prune.l1_unstructured(module, name='weight', amount=amount)

    # Prune decoder
    for name, module in model_copy.decoder.named_modules():
        if isinstance(module, torch.nn.Conv2d):
            prune.l1_unstructured(module, name='weight', amount=amount)

    return model_copy

def print_comparison(original_analysis: Dict, pruned_analysis: Dict, section: str):
    """Print comparison between original and pruned models."""
    print(f"\n=== {section} Comparison ===")

    # Parameters comparison
    orig_params = original_analysis['parameters']['total_params']
    pruned_params = pruned_analysis['parameters']['nonzero_params']
    reduction = (1 - pruned_params/orig_params) * 100

    print(f"\nParameters:")
    print(f"Original: {orig_params:,}")
    print(f"After pruning: {pruned_params:,}")
    print(f"Reduction: {reduction:.2f}%")

    # FLOPs comparison
    orig_flops = original_analysis['flops']['flops_g']
    pruned_flops = pruned_analysis['flops']['flops_g']
    flops_reduction = (1 - pruned_flops/orig_flops) * 100

    print(f"\nComputation (GFLOPs):")
    print(f"Original: {orig_flops:.2f}")
    print(f"After pruning: {pruned_flops:.2f}")
    print(f"Reduction: {flops_reduction:.2f}%")

    # Size comparison
    orig_size = original_analysis['model_size']['size_mb']
    pruned_size = pruned_analysis['model_size']['size_mb']
    size_reduction = (1 - pruned_size/orig_size) * 100

    print(f"\nModel Size (MB):")
    print(f"Original: {orig_size:.2f}")
    print(f"After pruning: {pruned_size:.2f}")
    print(f"Reduction: {size_reduction:.2f}%")

    
# def test_model_analysis():
#     # Configuration
#     input_size = (3, 256, 256)  # (channels, height, width)
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#     # Initialize analyzer
#     analyzer = ModelAnalyzer(save_dir="taesd_analysis")

#     # Load model
#     print("Loading TAESD model...")
#     model = AutoencoderTiny.from_pretrained("madebyollin/taef1", torch_dtype=torch.bfloat16)
#     model = model.to(device)
#     print("Model loaded successfully")

#     # Analyze model
#     print("\nAnalyzing model...")
#     analysis = analyzer.analyze_model(model, input_size)

#     # Print results
#     print("\n=== Model Analysis Results ===")
#     print(f"\nModel Size:")
#     print(f"- Total size: {analysis['model_size']['size_mb']:.2f} MB")
#     print(f"- Size in GB: {analysis['model_size']['size_gb']:.4f} GB")

#     print(f"\nParameters:")
#     print(f"- Total parameters: {analysis['parameters']['total_params']:,}")
#     print(f"- Non-zero parameters: {analysis['parameters']['nonzero_params']:,}")
#     print(f"- Sparsity: {analysis['parameters']['sparsity']*100:.2f}%")

#     print(f"\nComputation:")
#     print(f"- GFLOPs: {analysis['flops']['flops_g']:.2f}")
#     print(f"- GMACs: {analysis['flops']['macs_g']:.2f}")

#     print("\nLayer-wise Sparsity:")
#     for layer_name, sparsity in analysis['layer_sparsity'].items():
#         print(f"- {layer_name}: {sparsity*100:.2f}%")

#     print(f"\nModel Summary:")
#     print(analysis['model_summary'])

#     print("\nFull analysis results saved to 'taesd_analysis/model_analysis.json'")


def test_model_analysis():
    # Configuration
    input_size = (3, 256, 256)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pruning_amount = 0.1  # 10% pruning

    # Initialize analyzer
    analyzer = ModelAnalyzer(save_dir="taesd_analysis")

    # Load original model
    print("Loading TAESD model...")
    original_model = AutoencoderTiny.from_pretrained("madebyollin/taef1", torch_dtype=torch.bfloat16)
    original_model = original_model.to(device)

    # Create pruned model
    print("\nApplying pruning...")
    pruned_model = prune_model(original_model, pruning_amount)

    # Analyze both models
    print("\nAnalyzing original model...")
    original_analysis = analyzer.analyze_submodels(original_model, input_size)

    print("\nAnalyzing pruned model...")
    pruned_analysis = analyzer.analyze_submodels(pruned_model, input_size)

    # Print comparisons
    print("\n=== Analysis Results ===")

    # Full model comparison
    print_comparison(
        original_analysis['full_model'],
        pruned_analysis['full_model'],
        "Full Model"
    )

    # Encoder comparison
    print_comparison(
        original_analysis['encoder'],
        pruned_analysis['encoder'],
        "Encoder"
    )

    # Decoder comparison
    print_comparison(
        original_analysis['decoder'],
        pruned_analysis['decoder'],
        "Decoder"
    )

    # Print layer-wise sparsity for pruned model
    print("\nLayer-wise Sparsity After Pruning:")
    print("\nEncoder Layers:")
    for layer_name, sparsity in pruned_analysis['encoder']['layer_sparsity'].items():
        print(f"- {layer_name}: {sparsity*100:.2f}%")

    print("\nDecoder Layers:")
    for layer_name, sparsity in pruned_analysis['decoder']['layer_sparsity'].items():
        print(f"- {layer_name}: {sparsity*100:.2f}%")

    # Save detailed analysis to JSON
    analysis_results = {
        'original': original_analysis,
        'pruned': pruned_analysis,
        'pruning_amount': pruning_amount
    }

    with open('taesd_analysis/detailed_analysis.json', 'w') as f:
        json.dump(analysis_results, f, indent=4, default=str)

    print("\nDetailed analysis saved to 'taesd_analysis/detailed_analysis.json'")
    
if __name__ == "__main__":
    test_model_analysis()

# Created/Modified files during execution:
# - taesd_analysis/
#   └── model_analysis.json