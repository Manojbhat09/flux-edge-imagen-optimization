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
import wandb
from diffusers import FluxPipeline, AutoencoderTiny, AutoencoderKL
import random
from PIL import Image
from thop import profile
import os
from pathlib import Path
import json
from torchinfo import summary
import datetime 
from dataclasses import asdict

@dataclass
class LPIPSPruningConfig:
    """Configuration for LPIPS-based pruning experiments."""
    hw: int = 1024
    batch_size: int = 1
    num_workers: int = 4
    learning_rate: float = 1e-4
    fine_tuning_epochs: int = 5
    pruning_amounts: Tuple[float, ...] = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55)
    iterative_pruning_steps: int = 4
    iterative_pruning_epochs: int = 4
    dataset_size: int = 200
    use_wandb: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    lpips_threshold: float = 0.95

class LPIPSEvaluator:
    """LPIPS-based quality evaluator for pruning experiments."""
    
    def __init__(self, config: LPIPSPruningConfig = None):
        self.config = config or LPIPSPruningConfig()
        self.device = self.config.device
        
    def evaluate_quality(self, original_model, pruned_model, test_data):
        """Evaluate quality using LPIPS metric."""
        # Placeholder for LPIPS evaluation
        return 0.95
    
    def calculate_lpips_score(self, original_output, pruned_output):
        """Calculate LPIPS score between original and pruned outputs."""
        # Placeholder for LPIPS calculation
        return 0.95

class LPIPSPruner:
    """Main class for LPIPS-guided neural network pruning."""
    
    def __init__(self, model, config: LPIPSPruningConfig = None):
        self.model = model
        self.config = config or LPIPSPruningConfig()
        self.device = self.config.device
        self.evaluator = LPIPSEvaluator(config)
        
        # Initialize wandb if enabled
        if self.config.use_wandb:
            wandb.init(project="flux-lpips-pruning", name="lpips_pruning")
    
    def prune(self, target_sparsity: float = 0.5, lpips_threshold: float = 0.95):
        """Perform LPIPS-guided pruning."""
        print(f"Starting LPIPS-guided pruning to {target_sparsity} sparsity...")
        
        # Implementation would go here
        return self.model


# # Configuration
# @dataclass
# class PruningConfig:
#     # hw: Tuple[int, int] = (256, 256)
#     hw: int =  256
#     batch_size: int = 8
#     num_workers: int = 4
#     learning_rate: float = 1e-4
#     fine_tuning_epochs: int = 10
#     pruning_amounts: List[float] = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35,  0.4, 0.45, 0.5, 0.55)
#     iterative_pruning_steps: int = 3
#     iterative_pruning_epochs: int = 5
#     dataset_size: int = 100
#     use_wandb: bool = True
#     device: str = "cuda" if torch.cuda.is_available() else "cpu"

# Configuration
@dataclass
class PruningConfig:
    # hw: Tuple[int, int] = (256, 256)
    hw: int =  1024
    batch_size: int = 1
    num_workers: int = 4
    learning_rate: float = 1e-4
    fine_tuning_epochs: int = 5
    pruning_amounts: List[float] = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35,  0.4, 0.45, 0.5, 0.55)
    iterative_pruning_steps: int = 4
    iterative_pruning_epochs: int = 4
    dataset_size: int = 200
    use_wandb: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


# # Configuration
# @dataclass
# class PruningConfig:
#     # hw: Tuple[int, int] = (256, 256)
#     hw: int =  1024
#     batch_size: int = 1
#     num_workers: int = 4
#     learning_rate: float = 1e-4
#     fine_tuning_epochs: int = 10
#     pruning_amounts: List[float] = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35,  0.4, 0.45, 0.5, 0.55)
#     iterative_pruning_steps: int = 1
#     iterative_pruning_epochs: int = 1
#     dataset_size: int = 5
#     use_wandb: bool = True
#     device: str = "cuda" if torch.cuda.is_available() else "cpu"

# Configuration
@dataclass
class PruningConfig:
    # hw: Tuple[int, int] = (256, 256)
    hw: int =  1024
    batch_size: int = 2
    num_workers: int = 4
    learning_rate: float = 1e-4
    fine_tuning_epochs: int = 10
    pruning_amounts: List[float] = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35,  0.4, 0.45, 0.5, 0.55)
    iterative_pruning_steps: int = 3
    iterative_pruning_epochs: int = 3
    dataset_size: int = 200
    use_wandb: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

# Configuration
@dataclass
class PruningConfig:
    # hw: Tuple[int, int] = (256, 256)
    hw: int =  1024
    batch_size: int = 1
    num_workers: int = 4
    learning_rate: float = 1e-4
    fine_tuning_epochs: int = 10
    pruning_amounts: List[float] = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35,  0.4, 0.45, 0.5, 0.55)
    iterative_pruning_steps: int = 1
    iterative_pruning_epochs: int = 1
    dataset_size: int = 50
    use_wandb: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

# Configuration
@dataclass
class PruningConfig:
    # hw: Tuple[int, int] = (256, 256)
    hw: int =  1024
    batch_size: int = 1
    num_workers: int = 4
    learning_rate: float = 1e-4
    fine_tuning_epochs: int = 10
    pruning_amounts: List[float] = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35,  0.4, 0.45, 0.5, 0.55)
    iterative_pruning_steps: int = 5
    iterative_pruning_epochs: int = 5
    dataset_size: int = 200
    use_wandb: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

# Configuration
@dataclass
class PruningConfig:
    # hw: Tuple[int, int] = (256, 256)
    hw: int =  1024
    batch_size: int = 1
    num_workers: int = 4
    learning_rate: float = 1e-4
    fine_tuning_epochs: int = 3
    pruning_amounts: List[float] = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35,  0.4, 0.45, 0.5, 0.55)
    iterative_pruning_steps: int = 1
    iterative_pruning_epochs: int = 1
    dataset_size: int = 150
    use_wandb: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


# Configuration
@dataclass
class PruningConfig:
    # hw: Tuple[int, int] = (256, 256)
    hw: int =  1024
    batch_size: int = 1
    num_workers: int = 4
    learning_rate: float = 1e-4
    fine_tuning_epochs: int = 1
    pruning_amounts: List[float] = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35,  0.4, 0.45, 0.5, 0.55)
    iterative_pruning_steps: int = 1
    iterative_pruning_epochs: int = 1
    dataset_size: int = 10
    use_wandb: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"




def random_resize_crop(im, patch_hw):
    # pad as needed in case there are tiny images
    if min(im.size) < patch_hw:
        px = patch_hw - im.width
        py = patch_hw - im.height
        im = TF.pad(
            im, (px // 2, px - px // 2, py // 2, py - py // 2), padding_mode="reflect"
        )
    crop_hw = random.randint(patch_hw, max(patch_hw, min(im.size)))
    crop_x = random.randrange(0, im.width - crop_hw) if im.width > crop_hw else 0
    crop_y = random.randrange(0, im.height - crop_hw) if im.height > crop_hw else 0
    patch = im.crop((crop_x, crop_y, crop_x + crop_hw, crop_y + crop_hw))
    return patch.resize((patch_hw, patch_hw), Image.BICUBIC)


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
    report = []
    print(f"\n=== {component_name} Comparison ===")
    report.append(f"\n=== {component_name} Comparison ===")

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
    report.append(f"\nParameters:")
    report.append(f"Original total: {orig_params:,}")
    report.append(f"Original non-zero: {orig_nonzero:,}")
    report.append(f"After pruning (non-zero): {pruned_nonzero:,}")
    report.append(f"Actual reduction: {param_reduction:.2f}%")
        
    # Model Size comparison (excluding zeros)
    orig_size = original_analysis['model_size']['size_mb']
    pruned_size = pruned_analysis['model_size']['size_mb']
    size_reduction = (1 - pruned_size/orig_size) * 100

    print(f"\nModel Size (MB, counting only non-zero parameters):")
    print(f"Original: {orig_size:.2f}")
    print(f"After pruning: {pruned_size:.2f}")
    print(f"Actual reduction: {size_reduction:.2f}%")
    report.append(f"\nModel Size (MB, counting only non-zero parameters):")
    report.append(f"Original: {orig_size:.2f}")
    report.append(f"After pruning: {pruned_size:.2f}")
    report.append(f"Actual reduction: {size_reduction:.2f}%")

    # Storage Size (including zeros)
    storage_size = pruned_analysis['storage_size']['size_mb']
    print(f"\nStorage Size (MB, including zero parameters): {storage_size:.2f}")
    report.append(f"\nStorage Size (MB, including zero parameters): {storage_size:.2f}")

    print("\nLayer-wise Sparsity After Pruning:")
    for layer_name, sparsity in pruned_analysis['layer_sparsity'].items():
        print(f"- {layer_name}: {sparsity*100:.2f}%")
        report.append(f"- {layer_name}: {sparsity*100:.2f}%")
    return report

def analyze_model_components(model, analyzer):
    """Analyze encoder and decoder separately with their correct input sizes."""
    results = {}
    for component_name, component in [('encoder', model.encoder), ('decoder', model.decoder)]:
        input_size = (3, 1024, 1024) if component_name == 'encoder' else (16, 128, 128)  # TODO

        results[component_name] = {
            'flops': analyzer.calculate_flops(component, input_size, device=model.device),
            'parameters': count_parameters(component),
            'model_size': get_model_size(component, count_zeros=False),  # Size without zeros
            'storage_size': get_model_size(component, count_zeros=True),  # Actual storage size
            'layer_sparsity': analyzer.get_layer_sparsity(component), 
            'memory_usage': analyzer.get_memory_usage(component)
        }

    return results

class CustomDataset(Dataset):
    def __init__(self, dataset, hw: Tuple[int, int]):
        self.dataset = dataset
        self.hw = hw
        # self.transform = self._create_transform()

    def _create_transform(self):
        return torch.nn.Sequential(
            lambda x: torch.tensor(x).float() / 255.0,
            lambda x: torch.nn.functional.interpolate(
                x.unsqueeze(0), size=self.hw,
                mode='bilinear', align_corners=False
            ).squeeze(0)
        )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        images = self.dataset[idx]['image']
        # image = random_resize_crop(image, self.hw)
        images = images.convert("RGB")
        images = TF.pil_to_tensor(images)
        images = images.to(torch.bfloat16).div_(255)
        targets = images.clone()
        return images, targets


class ModelAnalyzer:
    def __init__(self, save_dir: str = "pruning_results"):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def calculate_flops(self, model, input_size: Tuple, device:torch.device='cpu') -> Dict[str, float]:
        """Calculate FLOPs and MACs."""
        try:
            input_tensor = torch.randn(1, *input_size).to(torch.bfloat16).to(device)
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

    def get_memory_usage(self, model: nn.Module) -> Dict[str, float]:
        """Estimate model memory usage."""
        mem_params = sum([param.nelement() * param.element_size() for param in model.parameters()])
        mem_bufs = sum([buf.nelement() * buf.element_size() for buf in model.buffers()])
        return {
            "memory_params_mb": mem_params / (1024 * 1024),
            "memory_buffers_mb": mem_bufs / (1024 * 1024),
            "total_memory_mb": (mem_params + mem_bufs) / (1024 * 1024)
        }

class ModelSaver:
    def __init__(self, base_dir: str = "saved_models"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def save_model(self,
                  model: nn.Module,
                  pruning_info: Dict,
                  metrics: Dict,
                  version: str = "latest") -> str:
        """Save model with metadata."""
        # Create version directory
        version_dir = self.base_dir / version
        version_dir.mkdir(exist_ok=True)

        # Save model state
        model_path = version_dir / "model.pt"
        torch.save({
            'model_state_dict': model.state_dict(),
            'pruning_info': pruning_info,
            'metrics': metrics
        }, model_path)

        model_path = version_dir / "encoder.pth"
        torch.save(model.encoder.state_dict(), model_path)
        model_path = version_dir / "decoder.pth"
        torch.save(model.decoder.state_dict(), model_path)

        # Save metadata
        metadata_path = version_dir / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump({
                'pruning_info': pruning_info,
                'metrics': metrics,
                'timestamp': str(datetime.datetime.now()),
                'model_path': str(model_path)
            }, f, indent=4)

        return str(version_dir)
        
class ModelPruner:
    def __init__(self, model: nn.Module, config: PruningConfig):
        self.model = model.to(config.device)
        self.config = config
        self.logger = self._setup_logging()
        if config.use_wandb:
            wandb.init(project="model_pruning", config=config.__dict__)
        self.analyzer = ModelAnalyzer("pruning_results_"+ str(exp_name))
        self.saver = ModelSaver("saved_models_"+ str(exp_name))

    def _setup_logging(self):
        logger = logging.getLogger(__name__)
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler()
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        return logger

    @staticmethod
    def evaluate_model(model: nn.Module, dataloader: DataLoader, device: str, name:str, num_eval: int=10) -> float:
        print(f"starting eval")
        model.eval()
        total_loss = 0
        vae_scale_factor = 2 ** (len(model.config.block_out_channels))
        sample_posterior = False
        with torch.no_grad():
            for idx, batch in tqdm(enumerate(dataloader)):
                if idx > num_eval:
                    break
                inputs, targets = [b.to(device) for b in batch]

                # model encoder
                posterior = model.encode(inputs)
                
                if sample_posterior:
                    latents = posterior.latent_dist.sample(generator=generator)
                else:
                    latents = posterior.latent_dist.mode()

                # model KL decoder
                #latents = FluxPipeline._unpack_latents(latents, dataloader.dataset.hw, dataloader.dataset.hw, vae_scale_factor)
                latents = (latents / model.config.scaling_factor*2) + model.config.shift_factor
                outputs = model.decode(latents, return_dict=False)[0]

                loss = nn.MSELoss()(outputs, targets)
                total_loss += loss.item()

                # if idx and idx%num_eval==0:
            print(f"eval loss is {loss}")
            original_pil = TF.to_pil_image(inputs[0].float())
            reconstructed_pil = TF.to_pil_image(outputs[0].float())
    
            wandb.log({f"Original Image {name}": wandb.Image(original_pil)})  # Log with wandb
            wandb.log({f"Reconstructed Image {name}": wandb.Image(reconstructed_pil)})  # Log with wandb
                
        return total_loss / len(dataloader)

    def prune_layer(self, module: nn.Module, name: str, amount: float, method: str = 'l1', permanent=True):
        if method == 'l1':
            prune.l1_unstructured(module, name="weight", amount=amount)
            if permanent: prune.remove(module, 'weight')
        elif method == 'random':
            prune.random_unstructured(module, name="weight", amount=amount)
            if permanent: prune.remove(module, 'weight')
        else:
            raise ValueError(f"Unknown pruning method: {method}")

    def apply_pruning(self, model: nn.Module, amount: float, method: str = 'l1', permanent=False) -> nn.Module:
        for name, module in model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                self.prune_layer(module, name, amount, method, permanent)
        return model

    def remove_pruning(self, model: nn.Module) -> nn.Module:
        for name, module in model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                prune.remove(module, 'weight')
        return model

    def froze_fine_tune(self, model: nn.Module, dataloader: DataLoader, iteration:int = 1, device:str='cuda') -> Tuple[nn.Module, List[float]]:
        print(f"starting finetuning")
        model.encoder.train()
        model.decoder.train()

        criterion = LPIPS(
            net_type='alex',  # choose a network type from ['alex', 'squeeze', 'vgg']
            version='0.1'  # Currently, v0.1 is supported
        ).cuda()

        optimizer = torch.optim.AdamW(model.parameters(), lr=self.config.learning_rate)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.config.fine_tuning_epochs)
        losses = []
        vae_scale_factor = 2 ** (len(model.config.block_out_channels))
        sample_posterior = False

        for epoch in tqdm(range(self.config.fine_tuning_epochs), desc="Fine-tuning"):
            epoch_loss = 0

            for batch in tqdm(dataloader):
                inputs, targets = [b.to(device) for b in batch]

                optimizer.zero_grad()
                
                # model encoder
                posterior = model.encode(inputs)
                
                if sample_posterior:
                    latents = posterior.latent_dist.sample(generator=generator)
                else:
                    latents = posterior.latent_dist.mode()
               
                # model KL decoder
                #latents = FluxPipeline._unpack_latents(latents, dataloader.dataset.hw, dataloader.dataset.hw, vae_scale_factor)
                latents = (latents / model.config.scaling_factor) + model.config.shift_factor
                outputs = model.decode(latents, return_dict=False)[0]
                # import pdb; pdb.set_trace()
                lpips_loss = criterion(outputs, targets)
                mse_loss = nn.MSELoss()(outputs, targets)
                loss =  mse_loss+ 0.1*lpips_loss
                loss.backward()

                # Important: Zero out pruned weights after gradient update
                for name, module in model.named_modules():
                    if isinstance(module, (nn.Conv2d, nn.Linear)):
                        mask = module.weight == 0
                        module.weight.grad[mask] = 0
                        
                optimizer.step()   
                epoch_loss += loss.item()

            # Ensure pruned weights stay at zero
            with torch.no_grad():
                for name, module in model.named_modules():
                    if isinstance(module, (nn.Conv2d, nn.Linear)):
                        mask = module.weight == 0
                        module.weight[mask] = 0
                        
            avg_loss = epoch_loss / len(dataloader)
            losses.append(avg_loss)
            scheduler.step()

            print(f"finetune loss is {avg_loss}")
            original_pil = TF.to_pil_image(inputs[0].float())
            reconstructed_pil = TF.to_pil_image(outputs[0].float())
    
            wandb.log({f"Finetune Original Image {iteration}": wandb.Image(original_pil)})  # Log with wandb
            wandb.log({f"Finetune Reconstructed Image {iteration}": wandb.Image(reconstructed_pil)})  # Log with wandb
    

            if self.config.use_wandb:
                wandb.log({"fine_tuning_loss": avg_loss})

        return model, losses

    def free_fine_tune(self, model: nn.Module, dataloader: DataLoader, iteration:int = 1, device:str='cuda') -> Tuple[nn.Module, List[float]]:
        print(f"starting finetuning")
        model.encoder.train()
        model.decoder.train()

        criterion = LPIPS(
            net_type='alex',  # choose a network type from ['alex', 'squeeze', 'vgg']
            version='0.1'  # Currently, v0.1 is supported
        ).cuda()

        optimizer = torch.optim.AdamW(model.parameters(), lr=self.config.learning_rate)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.config.fine_tuning_epochs)
        losses = []
        vae_scale_factor = 2 ** (len(model.config.block_out_channels))
        sample_posterior = False

        for epoch in tqdm(range(self.config.fine_tuning_epochs), desc="Fine-tuning"):
            epoch_loss = 0

            for batch in tqdm(dataloader):
                inputs, targets = [b.to(device) for b in batch]

                optimizer.zero_grad()
                
                # model encoder
                posterior = model.encode(inputs)
                
                if sample_posterior:
                    latents = posterior.latent_dist.sample(generator=generator)
                else:
                    latents = posterior.latent_dist.mode()
               
                # model KL decoder
                #latents = FluxPipeline._unpack_latents(latents, dataloader.dataset.hw, dataloader.dataset.hw, vae_scale_factor)
                latents = (latents / model.config.scaling_factor) + model.config.shift_factor
                outputs = model.decode(latents, return_dict=False)[0]
                # import pdb; pdb.set_trace()
                lpips_loss = criterion(outputs, targets)
                mse_loss = nn.MSELoss()(outputs, targets)
                loss =  mse_loss+ 0.1*lpips_loss
                loss.backward()
                optimizer.step()   
                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(dataloader)
            losses.append(avg_loss)
            scheduler.step()

            print(f"finetune loss is {avg_loss}")
            original_pil = TF.to_pil_image(inputs[0].float())
            reconstructed_pil = TF.to_pil_image(outputs[0].float())
    
            wandb.log({f"Finetune Original Image {iteration}": wandb.Image(original_pil)})  # Log with wandb
            wandb.log({f"Finetune Reconstructed Image {iteration}": wandb.Image(reconstructed_pil)})  # Log with wandb
    

            if self.config.use_wandb:
                wandb.log({"fine_tuning_loss": avg_loss})

        return model, losses

    def analyze_sensitivity(self, dataloader: DataLoader) -> Dict[float, float]:
        results = {}
        for amount in tqdm(self.config.pruning_amounts, desc="Sensitivity Analysis"):
            pruned_model = copy.deepcopy(self.model)
            pruned_model = self.apply_pruning(pruned_model, amount)
            loss = self.evaluate_model(pruned_model, dataloader, self.config.device, name="sensitivity")
            results[amount] = loss

            if self.config.use_wandb:
                wandb.log({"sensitivity_analysis": {"amount": amount, "loss": loss}})

            self.logger.info(f"Pruning amount: {amount:.2f}, Loss: {loss:.4f}")

        return results

    def iterative_pruning(self, dataloader: DataLoader) -> List[Tuple[int, float]]:
        results = []
        model = copy.deepcopy(self.model)
        
        for iteration in tqdm(range(self.config.iterative_pruning_steps), desc="Iterative Pruning"):
            model = self.apply_pruning(model, 0.1, permanent=True)  # 10% at each iteration
            # model, _ = self.fine_tune(model, dataloader, iteration, self.config.device)
            # model, _ = self.free_fine_tune(model, dataloader, iteration, self.config.device)
            model, _ = self.froze_fine_tune(model, dataloader, iteration, self.config.device)
            loss = self.evaluate_model(model, dataloader, self.config.device, name="iterative_prune")
            results.append((iteration, loss))

            if self.config.use_wandb:
                wandb.log({"iterative_pruning": {"iteration": iteration, "loss": loss}})

            self.logger.info(f"Iteration {iteration}, Loss: {loss:.4f}")

            # Save the pruned model with all information
            metrics = {
                'iterative_results': results
            }
        
            analysis_datetime = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            # Generate and print report
            report, original_model_analysis, pruned_model_analysis = self.generate_report(self.model, model, metrics)
            sparsity_idx = str(pruned_model_analysis['encoder']['parameters']['sparsity']).replace('.', '_')
            
            save_path = self.save_pruned_model(
                model,
                pruning_info={
                    'method': 'l1_unstructured',
                    'final_sparsity_encoder': pruned_model_analysis['encoder']['parameters']['sparsity'], 
                    'final_sparsity_decoder': pruned_model_analysis['decoder']['parameters']['sparsity']
                },
                metrics=metrics, 
                version=f"pruned_model_{analysis_datetime}_iter_{iteration}_{sparsity_idx}"
            )
            
            print(report)
            print(save_path)

        return results

    def plot_results(self, sensitivity_results: Dict[float, float],
                    iterative_results: List[Tuple[int, float]]):
        plt.figure(figsize=(12, 5))

        # Sensitivity Analysis Plot
        plt.subplot(1, 2, 1)
        plt.plot(list(sensitivity_results.keys()), list(sensitivity_results.values()), 'bo-')
        plt.xlabel('Pruning Amount')
        plt.ylabel('Loss')
        plt.title('Pruning Sensitivity Analysis')

        # Iterative Pruning Plot
        plt.subplot(1, 2, 2)
        iterations, losses = zip(*iterative_results)
        plt.plot(iterations, losses, 'ro-')
        plt.xlabel('Iteration')
        plt.ylabel('Loss')
        plt.title('Iterative Pruning Results')

        plt.tight_layout()
        plt.savefig('pruning_results.png')
        if self.config.use_wandb:
            wandb.log({"pruning_results": wandb.Image('pruning_results.png')})

    def analyze_model(self, model: nn.Module, input_size: Tuple) -> Dict:
        """Comprehensive model analysis."""
        results_components = analyze_model_components(model, self.analyzer)

        try:
            model_summary = summary(model,input_size=(1, *input_size),verbose=0,device=next(model.parameters()).device)
            results_components['model_summary'] = str(model_summary)
        except Exception as e:
            self.logger.error(f"Error generating model summary: {str(e)}")
            results_components['model_summary'] = "Error generating summary"

        return results_components

    def save_pruned_model(self,
                         model: nn.Module,
                         pruning_info: Dict,
                         metrics: Dict,
                         version: str = None, 
                         iteration_number: int=0) -> str:
        """Save pruned model with all relevant information."""
        if version is None:
            version = f"pruned_model_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{iteration_number}"

        return self.saver.save_model(model, pruning_info, metrics, version)

    def generate_report(self,
                       original_model: nn.Module,
                       pruned_model: nn.Module,
                       metrics: Dict) -> str:
        """Generate a comprehensive report of the pruning results."""
        print("preparing report")
        report = []
        report.append("=== Pruning Report ===")

        # Model comparison
        # Analyze original model
        print("\nAnalyzing original model...")
        original_analysis = self.analyze_model(original_model, self.config.hw)
        pruned_analysis = self.analyze_model(pruned_model, self.config.hw)

        # Print comparisons
        report_encoder = print_comparison(
            original_analysis['encoder'],
            pruned_analysis['encoder'],
            "Encoder"
        )
    
        report_decoder = print_comparison(
            original_analysis['decoder'],
            pruned_analysis['decoder'],
            "Decoder"
        )

        print("writing the report")
        report.extend(report_encoder)
        report.extend(report_decoder)
        
        # Calculate and print total metrics
        total_orig_params = (original_analysis['encoder']['parameters']['total_params'] +
                            original_analysis['decoder']['parameters']['total_params'])
        total_pruned_params = (pruned_analysis['encoder']['parameters']['nonzero_params'] +
                              pruned_analysis['decoder']['parameters']['nonzero_params'])
        total_param_reduction = (1 - total_pruned_params/total_orig_params) * 100
    
        report.append("\n=== Total Model Comparison ===\n")
        report.append(f"Total Parameters:")
        report.append(f"Original: {total_orig_params:,}")
        report.append(f"After pruning (non-zero): {total_pruned_params:,}")
        report.append(f"Total reduction: {total_param_reduction:.2f}%")

        # Save analysis results
        analysis_results = {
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
        
        # Add metrics
        report.append("\nPerformance Metrics:")
        for metric_name, metric_value in metrics.items():
            report.append(f"{metric_name}: {metric_value}")

        # Save report
        report_path = self.analyzer.save_dir / "pruning_report.txt"
        with open(report_path, 'w') as f:
            f.write('\n'.join(report))

        json_report_path = self.analyzer.save_dir / "pruning_analysis.json"
        with open(json_report_path, 'w') as f:
            json.dump(analysis_results, f, indent=4, default=str)

        print("saving config file")
        config = PruningConfig()
        config_json = json.dumps(config, cls=CustomEncoder, indent=4)
        # Write the JSON string to a file
        config_path = self.analyzer.save_dir / "pruning_config.json"
        with open(config_path, 'w') as f:
            f.write(config_json)

        return '\n'.join(report), original_analysis, pruned_analysis

def main():
    config = PruningConfig()

    # Load dataset
    dataset = load_dataset("krishnakalyan3/flux-schnell")
    subset = dataset["train"].select(range(config.dataset_size))
    
    train_dataset = CustomDataset(subset, config.hw)
    # import pdb; pdb.set_trace()
    dataloader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=True
    )

    # Initialize model and pruner
    # model = TAESD()  # Assuming TAESD is defined elsewhere
    # model = AutoencoderTiny.from_pretrained("madebyollin/taef1", torch_dtype=torch.bfloat16)
    CHECKPOINT = "black-forest-labs/FLUX.1-schnell"
    # REVISION = "741f7c3ce8b383c54771c7003378a50191e9efe9"
    model = AutoencoderKL.from_pretrained(
        os.path.join("/root/.cache/huggingface/hub/models--black-forest-labs--FLUX.1-schnell/snapshots/741f7c3ce8b383c54771c7003378a50191e9efe9/"),
        # # revision=REVISION,
        subfolder="vae",
        local_files_only=True,
        torch_dtype=torch.bfloat16,
    )
    # original_model = copy.deepcopy(model)
    pruner = ModelPruner(model, config)

    # Run pruning experiments
    # sensitivity_results = pruner.analyze_sensitivity(dataloader)
    iterative_results = pruner.iterative_pruning(dataloader)
    
    # Plot and save results
    # pruner.plot_results(sensitivity_results, iterative_results)


if __name__ == "__main__":
    main()

# Created/Modified files during execution:
# - pruning_results.png
# - wandb logs (if enabled)