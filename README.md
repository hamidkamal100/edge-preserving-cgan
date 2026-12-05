# Edge-Preserving Conditional Generative Adversarial Networks (cGANs)

**Author:** Hamid Kamal (Registration ID: 26i-7823)  
**Affiliation:** Department of Computer Science, FAST National University of Computer and Emerging Sciences (FAST-NUCES), Islamabad, Pakistan  

Official PyTorch implementation for **Edge-Preserving Conditional Generative Adversarial Networks for High-Fidelity Boundary Alignment in Sparse Sketch-to-Photo Synthesis**.

---

## Experimental Results (Berkeley Edges2Shoes, 256×256 — 200 Epochs)
Trained end-to-end on an NVIDIA Tesla T4 GPU (15 GB VRAM) with $\lambda_{L1} = 100$ and $\lambda_{\text{grad}} = 20$:

| Checkpoint / Evaluation Stage | Parameters (M) | GPU Latency (ms) | Mean SSIM ($\uparrow$) | Peak Val SSIM | Mean PSNR (dB) | Canny Edge Precision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Best Saved Checkpoint (Epoch 35)** | **0.51M** | **4.28 ms** | **0.6266** | — | **9.36 dB** | **22.67%** |
| **Peak Validation Epoch (Epoch 100)** | **0.51M** | — | — | **0.6392** | **9.16 dB** | — |
| **Terminal Checkpoint (Epoch 200)** | **0.51M** | **4.18 ms** | **0.1844** | — | **9.12 dB** | **14.87%** |

* **Ultra-Compact Architecture:** 0.51M generator parameters (>100× lighter than Pix2Pix's 54.4M).
* **Sub-5ms Real-Time Inference:** 4.28 ms single-image feedforward latency (~233 FPS on Tesla T4).
* **Checkpoint Convergence Finding:** Validation SSIM peaks between Epochs 35 and 100 (`0.6266–0.6392`) before late-epoch PatchGAN discriminator dominance ($\mathcal{L}_D \to 0$) induces adversarial oscillation toward Epoch 200.

---

## Qualitative Synthesis Results & Training Convergence
### Epoch 35 Optimal Checkpoint (Top: Sketch | Middle: Proposed cGAN | Bottom: Ground Truth)
![Epoch 35 Visual Results](results/visual_results_epoch_035.png)

### 200-Epoch Validation SSIM & Contour-Gradient Loss Curves
![Training Convergence Curves](results/training_convergence_curves.png)

---

## Repository Contents
* `Edge_Preserving_cGAN.ipynb` — Complete PyTorch 200-epoch training, auto-resume checkpointing, evaluation, and visualization notebook.
* `dataset.py` — PyTorch dataset loader for paired 1-bit edge sketches and RGB targets.
* `results/proposed_final_metrics.csv` — Full validation set evaluation metrics (`SSIM`, `PSNR`, `Canny Precision`, `Latency`, `Params`).
* `results/training_metrics_200epochs.csv` — Complete 200-epoch training & validation logs.
* `results/` — High-resolution visual comparison grids (`Epoch 35`, `Epoch 100`, `Epoch 200`) and convergence plots.
