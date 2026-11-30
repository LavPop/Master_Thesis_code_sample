"""
Conditional VAE (cVAE) for Inter-Subject fMRI Alignment
========================================================

This module implements a conditional VAE (cVAE) architecture used for aligning 
brain responses across subjects, it is optimized for inter-subject alignment 
by conditioning the decoder on subject identity and including an additional 
correlation-based loss term (align_loss)

"""

import torch
from torch import nn
import torch.nn.functional as F


# =============================================================================
# Conditional VAE (cVAE)
# =============================================================================

class cVAE(nn.Module):
    """
    Conditional Variational Autoencoder with decoder conditioning.

    This cVAE uses subject identity as a condition in the decoder only.
    The encoder learns a shared latent space that is invariant to subject-specific
    factors (anatomy, head size, etc.), while the decoder can reconstruct
    subject-specific features using the identity code.

    Architecture:
        Encoder: Input -> Shared Hidden -> Latent (mu, logvar)
        Decoder: Latent + Subject ID -> Shared Hidden -> Reconstruction

    Usage:
        # Subject identity is one-hot encoded
        subj_idx = torch.tensor([0, 1, 2])  # Subject indices
        condition = F.one_hot(subj_idx, num_classes=num_subjects)
        z_cond = torch.cat([z, condition], dim=1)
        recon = decoder(z_cond)
    """

    def __init__(self, input_dim, hidden_dim, latent_dim, num_subjects):
        """
        Args:
            input_dim: Number of input voxels (e.g., 21516)
            hidden_dim: Size of hidden layers
            latent_dim: Size of latent representation
            num_subjects: Number of subjects in the dataset
        """
        super().__init__()
        self.num_subjects = num_subjects
        self.hidden_dim = hidden_dim
        self.dropout = nn.Dropout(p=0.20)

        # Shared Encoder (NO subject conditioning)
        # This ensures the encoder learns subject-agnostic features
        self.shared_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.1),
            self.dropout
        )
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        # Shared Decoder WITH subject conditioning
        # The decoder takes latent + subject identity to reconstruct subject-specific quirks
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + self.num_subjects, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, input_dim)
        )

    def encode(self, x):
        """
        Encode fMRI data to latent distribution.

        Args:
            x: Input fMRI data [batch_size, input_dim]

        Returns:
            mu: Mean of latent distribution
            logvar: Log variance of latent distribution
        """
        h_shared = self.shared_encoder(x)
        mu = self.fc_mu(h_shared)
        logvar = self.fc_logvar(h_shared)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        """
        Reparameterization trick for sampling from latent distribution.

        Args:
            mu: Mean of latent distribution
            logvar: Log variance of latent distribution

        Returns:
            z: Sampled latent vector
        """
        std = torch.exp(0.5 * logvar)
        epsilon = torch.randn_like(std)
        return mu + std * epsilon

    def decode(self, z, subj_idx):
        """
        Decode latent representation to reconstructed fMRI data.

        Args:
            z: Latent representation [batch_size, latent_dim]
            subj_idx: Subject indices for conditioning [batch_size]

        Returns:
            recon: Reconstructed fMRI data
        """
        # One-hot encode subject identity
        condition = F.one_hot(subj_idx, num_classes=self.num_subjects).float()
        # Concatenate latent with subject condition
        z_cond = torch.cat([z, condition], dim=1)
        recon = self.decoder(z_cond)
        return recon

    def forward(self, x, subj_idx):
        """
        Full forward pass through the conditional VAE.

        Args:
            x: Input fMRI data [batch_size, input_dim]
            subj_idx: Subject indices [batch_size]

        Returns:
            recon_x: Reconstructed input
            mu: Mean of latent distribution
            logvar: Log variance of latent distribution
            z: Sampled latent vector
        """
        mu_phi, logvar_phi = self.encode(x)
        z = self.reparameterize(mu_phi, logvar_phi)
        mu_theta = self.decode(z, subj_idx)
        return mu_theta, mu_phi, logvar_phi, z


# =============================================================================
# Training Loss
# =============================================================================

def cVAE_aligned_loss_function(recon_x, x, mu, logvar, all_mu_list, kl_weight=1.0, align_weight=1.0, recon_weight=1.0):
    """
    Compute cVAE loss with alignment regularization.

    Args:
        recon_x: Reconstructed input
        x: Original input
        mu: Mean of latent distribution
        logvar: Log variance of latent distribution
        all_mu_list: List of all subjects' latent means (for alignment)
        kl_weight: Weight for KL divergence term
        align_weight: Weight for alignment loss term
        recon_weight: Weight for reconstruction loss term

    Returns:
        total_loss: Combined reconstruction + KL + alignment loss
        kl_loss: KL divergence component
        recon_loss: Reconstruction loss component
        align_loss: Alignment loss component
    """
    recon_loss = F.mse_loss(recon_x, x, reduction='mean')
    kl_element = 1 + logvar - mu.pow(2) - logvar.exp()
    kl_loss = -0.5 * torch.sum(kl_element) / (x.size(0) * mu.size(1))

    # Alignment loss using structural and temporal alignment
    align_loss = structural_and_temporal_alignment_loss(all_mu_list)

    # Weight normalization for stable optimization
    weights_sum = recon_weight + kl_weight + align_weight
    recon_weight_norm = recon_weight / weights_sum
    kl_weight_norm = kl_weight / weights_sum
    align_weight_norm = align_weight / weights_sum

    total_loss = (recon_weight_norm * recon_loss) + (kl_weight_norm * kl_loss) + (align_weight_norm * align_loss)

    return total_loss, kl_loss, recon_loss, align_loss


# =============================================================================
# Training Loop
# =============================================================================

def cVAE_train_loop(dataloader, model, optimizer, device, kl_weight=1.0, align_weight=1.0, recon_weight=1.0):
    """
    Train a cVAE model for one epoch.

    Args:
        dataloader: DataLoader yielding batches of (data, subject_indices)
        model: cVAE model to train
        optimizer: Optimizer for model parameters
        device: Device to run on (CPU/GPU)
        kl_weight: Weight for KL divergence term
        align_weight: Weight for alignment loss term
        recon_weight: Weight for reconstruction loss term

    Returns:
        Dictionary with average loss values across epoch
    """
    model.train()

    running_loss = 0.0
    running_kld = 0.0
    running_recon = 0.0
    running_align = 0.0

    for batch_idx, (X, subj_idx) in enumerate(dataloader):
        X = X.to(device)
        subj_idx = subj_idx.to(device)
        optimizer.zero_grad()

        # Forward pass
        recon_x, mu, logvar, z = model(X, subj_idx)

        # Compute loss with alignment
        loss, kl_loss, recon_loss, align_loss = cVAE_aligned_loss_function(
            recon_x=recon_x,
            x=X,
            mu=mu,
            logvar=logvar,
            all_mu_list=[mu],  # Pass current subject's mu as a list
            kl_weight=kl_weight,
            align_weight=align_weight,
            recon_weight=recon_weight
        )

        # Backward pass
        loss.backward()
        optimizer.step()

        # Track metrics
        running_loss += loss.item()
        running_kld += kl_loss.item()
        running_recon += recon_loss.item()
        running_align += align_loss.item()

    num_batches = len(dataloader)

    return {
        'total': running_loss / num_batches,
        'kld': running_kld / num_batches,
        'recon': running_recon / num_batches,
        'align': running_align / num_batches
    }


# =============================================================================
# Inter-Subject Alignment Loss
# =============================================================================

def structural_and_temporal_alignment_loss(mu_list, eps=1e-6):
    """
    Enforces both Temporal Alignment (matching feature trajectories)
    and Structural Alignment (matching feature correlations/geometry).

    This loss has two components:
        1. Temporal Alignment: Each subject's trajectory should match
           the average trajectory of other subjects
        2. Structural Alignment: Each subject's feature correlations
           should match the average correlation structure

    Args:
        mu_list: List of latent means for each subject [S x [T, D]]
        eps: Small value for numerical stability

    Returns:
        total_loss: Combined temporal + structural alignment loss
    """
    # Stack into [S, T, D] tensor
    if isinstance(mu_list, (list, tuple)):
        stack = torch.stack(mu_list)
    else:
        stack = mu_list

    S, T, D = stack.shape

    # --- 1. Temporal Alignment Component ---
    mu_mean = stack.mean(dim=1, keepdim=True)
    mu_std = stack.std(dim=1, keepdim=True) + eps
    mu_z = (stack - mu_mean) / mu_std

    temporal_loss = 0.0
    for i in range(S):
        # Create the group template from everyone else and detach it
        template = ((stack.sum(dim=0) - stack[i]) / (S - 1)).detach()
        template_z = (template - template.mean(dim=0, keepdim=True)) / (template.std(dim=0, keepdim=True) + eps)

        # Enforces that feature trajectories match over time (live mu_z[i] vs fixed template_z)
        temporal_loss += F.mse_loss(mu_z[i], template_z)

    temporal_loss = temporal_loss / S

    # --- 2. Structural Alignment Component (Covariance Matching) ---
    structural_loss = 0.0
    for i in range(S):
        # Calculate the D x D Feature Covariance Matrix for Subject i
        cov_i = torch.matmul(mu_z[i].t(), mu_z[i]) / T

        # Calculate the D x D Feature Covariance Matrix for the Template
        template = ((stack.sum(dim=0) - stack[i]) / (S - 1)).detach()
        template_z = (template - template.mean(dim=0, keepdim=True)) / (template.std(dim=0, keepdim=True) + eps)
        cov_template = torch.matmul(template_z.t(), template_z) / T

        # Enforces that the geometric relationships between features are identical
        structural_loss += F.mse_loss(cov_i, cov_template)

    structural_loss = structural_loss / S

    # Combined Loss
    return temporal_loss + structural_loss
