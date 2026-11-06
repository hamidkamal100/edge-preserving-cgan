# Edge-Preserving Conditional Generative Adversarial Networks (cGANs)

Official PyTorch implementation for sparse sketch-to-photo synthesis with high-fidelity boundary alignment.

## Features
- **Dual-Stream Generator:** Decouples structural edge features from surface appearance/texture generation.
- **Contour-Gradient Loss:** Explicit penalty ($\mathcal{L}_{grad}$) using Sobel operators to eliminate L1-induced boundary blurring.
- **Baseline Reproduction:** Full reimplementation and comparative benchmarks against Pix2Pix (Isola et al., CVPR 2017).

## Dataset
Trained on the **Berkeley Edges2Shoes** benchmark dataset (50,000 paired 256x256 images).
