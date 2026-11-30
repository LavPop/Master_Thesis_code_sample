"""
Training Utilities for VAE Models
==================================

This module provides training loops and utilities for training VAE models
on fMRI data. It includes:

    - Standard VAE training loop
    - Weight scheduling for multi-phase training
    - Training state management and checkpointing
"""

import torch
from torch import nn
from torch.utils.data import DataLoader
from typing import Optional
import os


# =============================================================================
# Training State
# =============================================================================

class TrainingState:
    """
    Manages training state for checkpointing and resumption.
    """

    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer):
        self.model = model
        self.optimizer = optimizer
        self.epoch = 0
        self.best_loss = float('inf')
        self.history = {'train': [], 'val': []}

    def save_checkpoint(self, path: str, is_best: bool = False):
        """Save model and optimizer state."""
        state = {
            'epoch': self.epoch,
            'model_state': self.model.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'best_loss': self.best_loss,
            'history': self.history
        }
        torch.save(state, path)
        if is_best:
            torch.save(self.model.state_dict(), path.replace('.pth', '_best.pth'))

    def load_checkpoint(self, path: str, map_location: str = 'cpu'):
        """Load model and optimizer state from checkpoint."""
        state = torch.load(path, map_location=map_location)
        self.epoch = state['epoch']
        self.model.load_state_dict(state['model_state'])
        self.optimizer.load_state_dict(state['optimizer_state'])
        self.best_loss = state['best_loss']
        self.history = state['history']
        return state

    def update_history(self, split: str, metrics: dict):
        """Update training history."""
        self.history[split].append(metrics)


# =============================================================================
# Weight Scheduler
# =============================================================================

class WeightScheduler:
    """
    Manages weight scheduling across training phases.

    Training is divided into phases:
        Phase 1 (epochs 0-9): Pure reconstruction
        Phase 2 (epochs 10-99): Ramp up KL weight
        Phase 3 (epochs 100+): Ramp up alignment weight

    This gradual introduction of regularization terms helps training stability.
    """

    def __init__(
        self,
        phase1_epochs: int = 10,
        phase2_epochs: int = 100,
        recon_weight: float = 1.0,
        kl_weight_final: float = 2.0,
        align_weight_final: float = 1.0
    ):
        self.phase1_epochs = phase1_epochs
        self.phase2_epochs = phase2_epochs
        self.recon_weight = recon_weight
        self.kl_weight_final = kl_weight_final
        self.align_weight_final = align_weight_final

    def get_weights(self, epoch: int) -> dict[str, float]:
        """
        Get loss weights for given epoch.

        Args:
            epoch: Current epoch number

        Returns:
            Dictionary with weight values
        """
        if epoch < self.phase1_epochs:
            # Phase 1: Pure reconstruction
            return {
                'recon': self.recon_weight,
                'kl': 0.0,
                'align': 0.0
            }
        elif epoch < self.phase2_epochs:
            # Phase 2: Ramp up KL
            progress = (epoch - self.phase1_epochs) / (self.phase2_epochs - self.phase1_epochs)
            return {
                'recon': self.recon_weight,
                'kl': progress * self.kl_weight_final,
                'align': 0.0
            }
        else:
            # Phase 3: Ramp up alignment
            progress = (epoch - self.phase2_epochs) / 100.0  # Assuming 100 more epochs
            progress = min(progress, 1.0)
            return {
                'recon': self.recon_weight,
                'kl': self.kl_weight_final,
                'align': progress * self.align_weight_final
            }


# =============================================================================
# Training Loop
# =============================================================================

def train_vae_epoch(
    dataloader: DataLoader,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    latent_dim: int,
    loss_fn: callable,
    weight_scheduler: Optional[WeightScheduler] = None,
    epoch: Optional[int] = None
) -> dict[str, float]:
    """
    Train VAE model for one epoch.

    Args:
        dataloader: DataLoader yielding batches
        model: VAE model to train
        optimizer: Optimizer for model parameters
        device: Device to run on (CPU/GPU)
        latent_dim: Dimensionality of latent space
        loss_fn: Function that computes loss (returns total, *metrics)
        weight_scheduler: Optional scheduler for dynamic weights
        epoch: Current epoch number (required if using scheduler)

    Returns:
        Dictionary with average loss values
    """
    model.train()

    running_total = 0.0
    running_metrics = {}

    for batch_idx, batch in enumerate(dataloader):
        # Handle different batch formats
        if len(batch) == 1:
            X = batch[0]
            subj_idx = None
        elif len(batch) == 2:
            X, subj_idx = batch
            subj_idx = subj_idx.to(device)
        else:
            raise ValueError(f"Unexpected batch format: {len(batch)} elements")

        X = X.to(device)
        optimizer.zero_grad()

        # Forward pass
        if subj_idx is None:
            recon_x, mu, logvar, z = model(X)
        else:
            recon_x, mu, logvar, z = model(X, subj_idx)

        # Compute loss with optional weight scheduling
        if weight_scheduler is not None and epoch is not None:
            weights = weight_scheduler.get_weights(epoch)
            if 'all_mu_list' in batch:
                loss, *metrics = loss_fn(
                    recon_x, X, mu, logvar,
                    all_mu_list=batch['all_mu_list'],
                    **weights
                )
            else:
                loss, *metrics = loss_fn(recon_x, X, mu, logvar, **weights)
        else:
            loss, *metrics = loss_fn(recon_x, X, mu, logvar, latent_dim)

        # Backward pass
        loss.backward()
        optimizer.step()

        # Track metrics
        running_total += loss.item()
        for i, name in enumerate(['kl', 'recon', 'align']):
            if i < len(metrics):
                if name not in running_metrics:
                    running_metrics[name] = 0.0
                running_metrics[name] += metrics[i].item()

    num_batches = len(dataloader)
    result = {'total': running_total / num_batches}
    result.update({k: v / num_batches for k, v in running_metrics.items()})

    return result


# =============================================================================
# Evaluation Loop
# =============================================================================

def evaluate_vae(
    dataloader: DataLoader,
    model: nn.Module,
    device: torch.device,
    latent_dim: int,
    loss_fn: callable
) -> dict[str, float]:
    """
    Evaluate VAE model on validation data.

    Args:
        dataloader: Validation DataLoader
        model: VAE model to evaluate
        device: Device to run on
        latent_dim: Dimensionality of latent space
        loss_fn: Function that computes loss

    Returns:
        Dictionary with average loss values
    """
    model.eval()

    running_total = 0.0
    running_metrics = {}

    with torch.no_grad():
        for batch in dataloader:
            if len(batch) == 1:
                X = batch[0]
                subj_idx = None
            elif len(batch) == 2:
                X, subj_idx = batch
                subj_idx = subj_idx.to(device)
            else:
                continue

            X = X.to(device)

            if subj_idx is None:
                recon_x, mu, logvar, z = model(X)
            else:
                recon_x, mu, logvar, z = model(X, subj_idx)

            loss, *metrics = loss_fn(recon_x, X, mu, logvar, latent_dim)

            running_total += loss.item()
            for i, name in enumerate(['kl', 'recon', 'align']):
                if i < len(metrics):
                    if name not in running_metrics:
                        running_metrics[name] = 0.0
                    running_metrics[name] += metrics[i].item()

    num_batches = len(dataloader)
    result = {'total': running_total / num_batches}
    result.update({k: v / num_batches for k, v in running_metrics.items()})

    return result


# =============================================================================
# Utility Functions
# =============================================================================

def ensure_dir(path: str):
    """Ensure directory exists."""
    os.makedirs(path, exist_ok=True)


def get_model_size(model: nn.Module) -> str:
    """Get human-readable model size."""
    num_params = sum(p.numel() for p in model.parameters())
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    def format_num(n):
        if n >= 1e6:
            return f"{n / 1e6:.2f}M"
        elif n >= 1e3:
            return f"{n / 1e3:.2f}K"
        return f"{n}"

    return f"Total: {format_num(num_params)}, Trainable: {format_num(num_trainable)}"
