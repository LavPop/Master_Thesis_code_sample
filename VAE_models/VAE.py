"""
VAE (variational autoencoder) model for inter-subject fMRI data alignment
======================================

This model is a standard variational autoencoder (Kingma & Welling, 2013) applied for fMRI brain imaging analysis, used as a baseline for comparison with more complex models like the cVAE and subj-cVAE (which were optimzied towards inter-subject alignment).

"""

import torch
from torch import nn
import torch.nn.functional as F


# =============================================================================
# VAE Model (Shallow Variant)
# =============================================================================

class VAE(nn.Module):
    """
    Architecture:
        Encoder: Input -> Hidden -> Latent (mu, logvar)
        Decoder: Latent -> Hidden -> Reconstruction

    """

    def __init__(self, input_dim, hidden_dim, latent_dim):
        """
        Args:
            input_dim: Number of input voxels (e.g., 21516)
            hidden_dim: Size of hidden layer
            latent_dim: Size of latent representation
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.dropout = nn.Dropout(p=0.20)

        # Shallow encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.1),
            self.dropout
        )
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        # Shallow decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim, input_dim)
        )

    def encode(self, x):
        """Encode input to latent distribution parameters."""
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        """
        Reparameterization trick: sample z = mu + std * epsilon

        This enables backpropagation through the sampling process.
        """
        std = torch.exp(0.5 * logvar)
        epsilon = torch.randn_like(std)
        return mu + std * epsilon

    def decode(self, z):
        """Decode latent sample to reconstruction."""
        return self.decoder(z)

    def forward(self, x):
        """
        Full forward pass.

        Returns:
            recon_x: Reconstructed input
            mu: Mean of latent distribution
            logvar: Log variance of latent distribution
            z: Sampled latent vector
        """
        mu_phi, logvar_phi = self.encode(x)
        z = self.reparameterize(mu_phi, logvar_phi)
        mu_theta = self.decode(z)
        return mu_theta, mu_phi, logvar_phi, z


# =============================================================================
# Loss Functions
# =============================================================================

def vae_loss_function(recon_x, x, mu, logvar, latent_dim, kl_weight=1.0):
    """
    Compute VAE loss: reconstruction loss + KL divergence.

    Args:
        recon_x: Reconstructed input
        x: Original input
        mu: Mean of latent distribution
        logvar: Log variance of latent distribution
        latent_dim: Dimensionality of latent space
        kl_weight: Weight for KL divergence term

    Returns:
        total_loss: Combined reconstruction + KL loss
        kl_loss: KL divergence component
        recon_loss: Reconstruction loss component
    """
    # Reconstruction loss (mean squared error)
    recon_loss = F.mse_loss(recon_x, x, reduction='mean')

    # KL divergence: encourages latent space to be close to N(0, I)
    kl_element = 1 + logvar - mu.pow(2) - logvar.exp()
    kl_loss = -0.5 * torch.sum(kl_element)

    # Normalize by batch size and latent dimensions
    kl_loss = kl_loss / (x.size(0) * latent_dim)

    total_loss = recon_loss + (kl_weight * kl_loss)
    return total_loss, kl_loss, recon_loss


# =============================================================================
# Training Loop
# =============================================================================

def vae_train_loop(dataloader, model, optimizer, device, latent_dim, kl_weight=1.0):
    """
    Train a VAE model for one epoch.

    Args:
        dataloader: DataLoader yielding batches of fMRI data
        model: VAE model to train
        optimizer: Optimizer for model parameters
        device: Device to run on (CPU/GPU)
        latent_dim: Dimensionality of latent space
        kl_weight: Weight for KL divergence term

    Returns:
        Dictionary with average loss values across epoch
    """
    model.train()

    running_loss = 0.0
    running_kld = 0.0
    running_recon = 0.0

    for batch_idx, (X,) in enumerate(dataloader):
        X = X.to(device)
        optimizer.zero_grad()

        # Forward pass
        recon_x, mu, logvar, z = model(X)

        # Compute loss
        loss, kl_loss, recon_loss = vae_loss_function(
            recon_x=recon_x,
            x=X,
            mu=mu,
            logvar=logvar,
            latent_dim=latent_dim,
            kl_weight=kl_weight
        )

        # Backward pass
        loss.backward()
        optimizer.step()

        # Track metrics
        running_loss += loss.item()
        running_kld += kl_loss.item()
        running_recon += recon_loss.item()

    num_batches = len(dataloader)

    return {
        'total': running_loss / num_batches,
        'kld': running_kld / num_batches,
        'recon': running_recon / num_batches
    }
