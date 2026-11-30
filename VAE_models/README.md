# VAE Models for Brain fMRI Alignment

This directory contains three implementations of the Variational Autoencoder (VAE) architecture used for inter-subject fMRI brain alignment.
The models were developed for a Master's thesis on non-linear functional alignment of fMRI data. 

## Models

### 1. VAE (`VAE.py`)

A standard variational autoencoder (Kingma & Welling, 2013)

**Architecture:**
```
Encoder: Input → Hidden (2048) → Latent (700)
Decoder: Latent → Hidden (2048) → Reconstruction
```

---

### 2. cVAE (`cVAE.py`) - Conditional VAE

An alignment-optimized conditional VAE: (1) conditions the decoder on subject identity to learn subject-agnostic features and (2) the optimization function includes a addtional alignment loss term.

**Architecture:**
```
Encoder (unconditioned): Input → Hidden (2048) → Latent (700)
Decoder (subject-conditioned): Latent + subject ID → Hidden (2048) → Reconstruction
```
---

### 3. subj-cVAE (`subj_cVAE.py`) - Subject-Conditional VAE

Extension of the cVAE with subject-specific embeddings. 

**Architecture:**
```
Encoder: Input → Subject-specific head (2048 per subject) →  shared latent space (700)
Decoder: shared latent (700) + subject ID → Subject-specific tail → Reconstruction
```
---

## Training

### Loss Functions

All models used a standard beta-VAE loss function mechanism, where the KL term is weighted by beta to encourage disentanglement:
```
Loss = Recon_Loss(x, recon_x) + β × KL(q(z|x) || N(0, I))
```

Where:
- **Recon_Loss**: Mean squared error between input and reconstruction
- **KL**: Measures how much the learned latent distribution diverges from N(0, I)


### cVAE and subj-cVAE Loss with Alignment

For cVAE and subj-cVAE, we add auxiliary alignment regularization, which encourages temporal and global geometrical similarity across subjects:

```
Loss = MSE + β × KL + λ_align × Alignment_Loss
```

---

## Requirements

```bash
torch>=2.0.0
numpy>=1.24.0
scipy>=1.11.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
seaborn>=0.12.0
```

---

## References

This code implements models from:

- **VAE**: Kingma & Welling (2013), "Auto-Encoding Variational Bayes" - [https://arxiv.org/abs/1312.6114](https://arxiv.org/abs/1312.6114)
- **beta-VAE**: Higgins et al. (2017), "beta-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework" - [https://openreview.net/forum?id=Sy2fzU9gl](https://openreview.net/forum?id=Sy2fzU9gl)
- **cVAE**: Sohn et al. (2015), "Learning Structured Output Representation using Deep Conditional Generative Models" - [https://papers.nips.cc/paper/5775-learning-structured-output-representation-using-deep-conditional-generative-models] (https://papers.nips.cc/paper/5775-learning-structured-output-representation-using-deep-conditional-generative-models)

---

## License
Shared currently only for evaluation review while the associated manuscript is in preparation. Please contact for use in other projects.