"""
Subject-Conditional VAE (subj-cVAE) for Inter-Subject fMRI Brain Data Alignment
================================================================

This model uses:
    - subject-specific encoder heads
    - a shared latent space
    - subject-specific decoder tails

"""

import torch
from torch import nn
import torch.nn.functional as F


# =============================================================================
# Subject-Conditional VAE (subj-cVAE)
# =============================================================================

class subj_cVAE(nn.Module):
    """
    Subject-Conditional Variational Autoencoder 

    """

    def __init__(self, input_dim_list, hidden_dim, latent_dim):
        """
        Args:
            input_dim_list: list of input dimensions per subject
            hidden_dim: size of hidden layers
            latent_dim: size of shared latent representations
        """
        super().__init__()
        self.num_subjects = len(input_dim_list)
        self.hidden_dim = hidden_dim
        self.dropout = nn.Dropout(p=0.20)

        # Subject-specific encoder heads 
        self.encoder_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.LeakyReLU(0.1),
                self.dropout
            )
            for input_dim in input_dim_list
        ])

        # Direct projection to shared latent space (mu, logvar) 
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        # Decoder with subject conditioning (latent + one-hot subject ID)
        self.shared_decoder_core = nn.Linear(latent_dim + self.num_subjects, hidden_dim)
        self.decoder_tails = nn.ModuleList([
            nn.Linear(hidden_dim, input_dim)
            for input_dim in input_dim_list
        ])

    def encode(self, x, subj_idx):
        """
        Encode input for a specific subject.

        Args:
            x: Input fMRI data [batch_size, input_dim]
            subj_idx: Subject index

        Returns:
            mu: Mean of latent distribution
            logvar: Log variance of latent distribution
        """
        # Subject-specific head
        h_adapter = self.encoder_heads[subj_idx](x)
        # Direct projection to latent (bypass shared encoder)
        mu = self.fc_mu(h_adapter)
        logvar = self.fc_logvar(h_adapter)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        """Reparameterization trick for sampling from latent distribution."""
        var = torch.exp(0.5 * logvar)
        epsilon = torch.randn_like(var)
        return mu + var * epsilon

    def decode(self, z, subj_idx):
        """
        Decode latent representation for a specific subject.

        Args:
            z: Latent representation [batch_size, latent_dim]
            subj_idx: Subject index

        Returns:
            recon: Reconstructed fMRI data
        """
        batch_size = z.size(0)
        # Create one-hot subject vector
        condition = torch.zeros(batch_size, self.num_subjects).to(z.device)
        condition[:, subj_idx] = 1.0

        # Concatenate latent z with subject identity
        z_cond = torch.cat([z, condition], dim=1)

        h_shared = self.shared_decoder_core(z_cond)
        recon = self.decoder_tails[subj_idx](h_shared)
        return recon

    def forward(self, x, subj_idx):
        """
        Full forward pass for a specific subject.

        Args:
            x: Input fMRI data
            subj_idx: Subject index

        Returns:
            recon_x: Reconstructed input
            mu: Mean of latent distribution
            logvar: Log variance of latent distribution
            z: Sampled latent vector
        """
        mu_phi, logvar_phi = self.encode(x, subj_idx)
        z = self.reparameterize(mu_phi, logvar_phi)
        mu_theta = self.decode(z, subj_idx)
        return mu_theta, mu_phi, logvar_phi, z


# =============================================================================
# Training Loss Functions
# =============================================================================

def subj_cVAE_aligned_loss_function(recon_x, x, mu_phi, logvar_phi, all_mu_list, kl_weight=1.0, align_weight=1.0, recon_weight=1.0):
    """
    Compute subj-cVAE loss with alignment regularization.

    Args:
        recon_x: Reconstructed input
        x: Original input
        mu_phi: Mean of latent distribution for this subject
        logvar_phi: Log variance of latent distribution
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
    # 1. Reconstruction loss: averaged squared error per voxel
    # scaled by the number of voxels to be robust across all subjects
    recon_loss = F.mse_loss(recon_x, x, reduction='mean')

    # 2. KL Divergence (regularization): average bits of information per latent vector
    latent_dim = mu_phi.size(1)
    kl_loss = -0.5 * torch.sum(1 + logvar_phi - mu_phi.pow(2) - logvar_phi.exp())
    kl_loss = kl_loss / (x.size(0) * latent_dim)

    # 3. Alignment loss using structural and temporal alignment
    align_loss = structural_and_temporal_alignment_loss(all_mu_list)

    # Add weight normalization to have stable optimization
    weights_sum = recon_weight + kl_weight + align_weight
    recon_weight_norm = recon_weight / weights_sum
    kl_weight_norm = kl_weight / weights_sum
    align_weight_norm = align_weight / weights_sum

    total_loss = (recon_weight_norm * recon_loss) + (kl_weight_norm * kl_loss) + (align_weight_norm * align_loss)

    return total_loss, kl_loss, recon_loss, align_loss


# =============================================================================
# Inter-Subject Alignment Loss
# =============================================================================

def structural_and_temporal_alignment_loss(mu_list, eps=1e-6):
    """
    Enforces temporal alignment (matching feature trajectories over time)
    and structural alignment (matching feature correlations/geometry).

    This loss has two components:
        1. Temporal alignment: each subject's trajectory should match
           the average trajectory of other subjects
        2. Structural alignment: each subject's feature correlations
           should match the average correlation structure

    Args:
        mu_list: List of latent means for each subject [S x [T, D]]
        eps: Small value for numerical stability

    Returns:
        total_loss: Combined loss (temporal + structural alignment)
    """
    # Stack into [S, T, D] tensor
    if isinstance(mu_list, (list, tuple)):
        stack = torch.stack(mu_list)
    else:
        stack = mu_list

    S, T, D = stack.shape

    # 1. Temporal alignment component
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

    # 2. Structural alignment component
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

    # 3. Combined loss
    return temporal_loss + structural_loss
