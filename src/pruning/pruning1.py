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

exp_name = "eagle3"

# Configuration
@dataclass
class PruningConfig:
    # hw: Tuple[int, int] = (256, 256)
    hw: int =  256
    batch_size: int = 8
    num_workers: int = 4
    learning_rate: float = 1e-4
    fine_tuning_epochs: int = 20
    pruning_amounts: List[float] = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35,  0.4, 0.45, 0.5, 0.55)
    iterative_pruning_steps: int = 10
    iterative_pruning_epochs: int = 10
    dataset_size: int = 100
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

    def count_parameters(self, model: nn.Module) -> Dict[str, int]:
        """Count total and non-zero parameters in the model."""
        total_params = sum(p.numel() for p in model.parameters())
        nonzero_params = sum(p.nonzero().size(0) for p in model.parameters())
        return {
            "total_params": total_params,
            "nonzero_params": nonzero_params,
            "sparsity": 1 - (nonzero_params / total_params)
        }

    def calculate_flops(self, model: nn.Module, input_size: Tuple) -> Dict[str, float]:
        """Calculate FLOPs and MACs."""
        input_tensor = torch.randn(1, *input_size)
        flops, params = profile(model, inputs=(input_tensor,))
        return {
            "flops": flops,
            "macs": flops / 2  # Multiply-Accumulate operations
        }

    def get_layer_sparsity(self, model: nn.Module) -> Dict[str, float]:
        """Calculate sparsity for each layer."""
        layer_sparsity = {}
        for name, module in model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                weight = module.weight.data
                total = weight.numel()
                nonzero = weight.nonzero().size(0)
                sparsity = 1 - (nonzero / total)
                layer_sparsity[name] = float(sparsity)
        return layer_sparsity

    def get_model_size(self, model: nn.Module) -> Dict[str, float]:
        """Calculate model size in different formats."""
        state_dict = model.state_dict()
        model_size = sum(param.numel() * param.element_size() for param in state_dict.values())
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
        with torch.no_grad():
            for idx, batch in tqdm(enumerate(dataloader)):
                if idx > num_eval:
                    break
                inputs, targets = [b.to(device) for b in batch]
                image_enc = model.encoder(inputs)
                outputs = model.decoder(image_enc).clamp(0, 1)
                
                # outputs = model(inputs)
                loss = nn.MSELoss()(outputs, targets)
                total_loss += loss.item()

                if idx and idx%num_eval==0:
                    print(f"eval loss is {loss}")
                    original_pil = TF.to_pil_image(inputs[0].float())
                    reconstructed_pil = TF.to_pil_image(outputs[0].float())
            
                    wandb.log({f"Original Image {name}": wandb.Image(original_pil)})  # Log with wandb
                    wandb.log({f"Reconstructed Image {name}": wandb.Image(reconstructed_pil)})  # Log with wandb
                
        return total_loss / len(dataloader)

    def prune_layer(self, module: nn.Module, name: str, amount: float, method: str = 'l1'):
        if method == 'l1':
            prune.l1_unstructured(module, name="weight", amount=amount)
        elif method == 'random':
            prune.random_unstructured(module, name="weight", amount=amount)
        else:
            raise ValueError(f"Unknown pruning method: {method}")

    def apply_pruning(self, model: nn.Module, amount: float, method: str = 'l1') -> nn.Module:
        for name, module in model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                self.prune_layer(module, name, amount, method)
        return model

    def remove_pruning(self, model: nn.Module) -> nn.Module:
        for name, module in model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                prune.remove(module, 'weight')
        return model

    def fine_tune(self, model: nn.Module, dataloader: DataLoader, iteration:int = 1, device:str='cuda') -> Tuple[nn.Module, List[float]]:
        print(f"starting finetuning")
        model.encoder.train()
        model.decoder.train()

        optimizer = torch.optim.AdamW(model.parameters(), lr=self.config.learning_rate)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.config.fine_tuning_epochs)
        losses = []

        for epoch in tqdm(range(self.config.fine_tuning_epochs), desc="Fine-tuning"):
            epoch_loss = 0
            for batch in tqdm(dataloader):
                inputs, targets = [b.to(device) for b in batch]

                optimizer.zero_grad()
                image_enc = model.encoder(inputs)
                outputs = model.decoder(image_enc).clamp(0, 1)
                
                loss = nn.MSELoss()(outputs, targets)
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
        models = []
        for iteration in tqdm(range(self.config.iterative_pruning_steps), desc="Iterative Pruning"):
            model = self.apply_pruning(model, 0.1)  # 10% at each iteration
            model, _ = self.fine_tune(model, dataloader, iteration, self.config.device)
            loss = self.evaluate_model(model, dataloader, self.config.device, name="iterative_prune")
            results.append((iteration, loss))

            if self.config.use_wandb:
                wandb.log({"iterative_pruning": {"iteration": iteration, "loss": loss}})

            self.logger.info(f"Iteration {iteration}, Loss: {loss:.4f}")
            saving_model = copy.deepcopy(model).cpu()
            models.append(saving_model)

        return results, models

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
        analysis = {
            'parameters': self.analyzer.count_parameters(model),
            'flops': self.analyzer.calculate_flops(model, input_size),
            'layer_sparsity': self.analyzer.get_layer_sparsity(model),
            'model_size': self.analyzer.get_model_size(model),
            'memory_usage': self.analyzer.get_memory_usage(model)
        }

        # Add model summary
        model_summary = summary(model, input_size=(1, *input_size),
                              verbose=0, device=self.config.device)
        analysis['model_summary'] = str(model_summary)

        return analysis

    def save_pruned_model(self,
                         model: nn.Module,
                         pruning_info: Dict,
                         metrics: Dict,
                         version: str = None) -> str:
        """Save pruned model with all relevant information."""
        if version is None:
            version = f"pruned_model_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"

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
        original_analysis = self.analyze_model(original_model, self.config.hw)
        pruned_analysis = self.analyze_model(pruned_model, self.config.hw)

        # Calculate improvements
        size_reduction = (1 - pruned_analysis['model_size']['size_mb'] /
                         original_analysis['model_size']['size_mb']) * 100
        flops_reduction = (1 - pruned_analysis['flops']['flops'] /
                          original_analysis['flops']['flops']) * 100

        report.append(f"\nSize Reduction: {size_reduction:.2f}%")
        report.append(f"FLOPs Reduction: {flops_reduction:.2f}%")
        report.append(f"Final Sparsity: {pruned_analysis['parameters']['sparsity']:.2f}")

        print("writing the report")
        # Add metrics
        report.append("\nPerformance Metrics:")
        for metric_name, metric_value in metrics.items():
            report.append(f"{metric_name}: {metric_value}")

        # Save report
        report_path = self.save_dir / "pruning_report.txt"
        with open(report_path, 'w') as f:
            f.write('\n'.join(report))

        print("saving config file")
        # Convert the instance to a dictionary
        config_dict = PruningConfig.__dict__
        
        # Convert the dictionary to a JSON string
        config_json = json.dumps(config_dict, indent=4)
        
        # Write the JSON string to a file
        config_path = self.save_dir / "pruning_config.json"
        with open(config_path, 'w') as f:
            f.write(config_json)

        return '\n'.join(report)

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
    model = AutoencoderTiny.from_pretrained("madebyollin/taef1", torch_dtype=torch.bfloat16)
    original_model = copy.deepcopy(model)
    pruner = ModelPruner(model, config)

    # Run pruning experiments
    sensitivity_results = pruner.analyze_sensitivity(dataloader)
    iterative_results, models = pruner.iterative_pruning(dataloader)
    
    # Plot and save results
    pruner.plot_results(sensitivity_results, iterative_results)

    # Save the pruned model with all information
    metrics = {
        # 'validation_loss': validation_loss,
        'sensitivity_results': sensitivity_results,
        'iterative_results': iterative_results
    }

    for idx, pruned_model in tqdm(enumerate(models)):
        pruned_analysis = pruner.analyze_model(pruned_model, config.hw)
        save_path = pruner.save_pruned_model(
            pruned_model,
            pruning_info={
                'method': 'l1_unstructured',
                'final_sparsity': pruned_analysis['parameters']['sparsity']
            },
            metrics=metrics, 
            version=f"iteration_{idx}"
        )
        # Generate and print report
        report = pruner.generate_report(original_model, pruned_model, metrics)
        print(report)
        print(save_path)

if __name__ == "__main__":
    main()

# Created/Modified files during execution:
# - pruning_results.png
# - wandb logs (if enabled)