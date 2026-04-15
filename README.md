# Quantum Transfer Learning with ResNet-18 & PennyLane

A hybrid classical-quantum neural network for binary image classification (Ants vs. Bees), combining a frozen ResNet-18 backbone with a Variational Quantum Circuit (VQC) built in PennyLane and PyTorch.

---

## Overview

This notebook demonstrates **Quantum Transfer Learning (QTL)** — an approach that replaces the traditional fully-connected classification head of a pre-trained CNN with a parameterized quantum circuit. The core idea is to leverage the rich feature representations learned by classical models on ImageNet while delegating the final classification step to a quantum processor.

### Architecture

```
Input Image (224×224×3)
        │
  ResNet-18 (frozen, pre-trained on ImageNet)
        │
  512-dim feature vector
        │
  Linear 512 → 4  (classical pre-processing)
        │
  VQC: 4 qubits, 6 layers  (AngleEmbedding + StronglyEntanglingLayers)
        │
  4 expectation values ⟨Z⟩
        │
  Linear 4 → 2  (classical post-processing)
        │
  Class prediction: Ant / Bee
```

## Notebook Structure

| Section | Description |
|---|---|
| **1–2. Theory & Math** | Background on classical transfer learning, QTL motivation, and the mathematical formulation of Variational Quantum Circuits (VQCs). |
| **3–4. Setup & Data** | Environment setup, dependency installation, and loading/augmenting the Hymenoptera dataset (ants vs. bees) from PyTorch. |
| **5–6. Classical Backbone** | Loading a pre-trained ResNet-18, freezing all layers, and replacing the final FC layer with an identity mapping to extract 512-d features. |
| **7–10. Quantum Circuit** | Defining the 4-qubit, 6-layer VQC using PennyLane's `AngleEmbedding` and `StronglyEntanglingLayers`, wrapped in a "Dressed Quantum Circuit" (`Linear → VQC → Linear`). |
| **11–14. Training & Evaluation** | Training both the hybrid quantum model and a classical baseline head (Linear → Tanh → Linear) with Adam optimizer, StepLR scheduler, and CrossEntropyLoss. Includes loss/accuracy curves, confusion matrix, and classification report. |
| **15. Conclusion** | Summary of results and key takeaways. |
| **16–17. Quantum Noise Study** | Simulation of depolarizing noise at varying probabilities to study robustness, with a comparative performance summary. |

## Key Technical Details

- **Qubits:** 4
- **Variational Layers:** 6
- **Trainable Parameters:** ~100 (quantum weights + two small linear layers)
- **Optimizer:** Adam (lr = 0.0004)
- **Scheduler:** StepLR (γ = 0.5, step = 10 epochs)
- **Gradient Method:** Parameter-Shift Rule (exact quantum gradients)
- **Precision:** float64 throughout (required by PennyLane)

## Dependencies

- Python 3.x
- PyTorch
- PennyLane + PennyLane-Lightning
- torchvision
- NumPy
- Matplotlib
- Seaborn
- scikit-learn

Install with:

```bash
pip install pennylane pennylane-lightning torch torchvision matplotlib seaborn scikit-learn
```

## Dataset

The notebook auto-downloads the [Hymenoptera dataset](https://download.pytorch.org/tutorial/hymenoptera_data.zip) (ants vs. bees) — a small subset of ImageNet commonly used for transfer learning tutorials.

## How to Run

1. Open `QTL.ipynb` in Jupyter Notebook, JupyterLab, or Google Colab.
2. Run all cells sequentially — dependencies are installed in-notebook.
3. A GPU is optional; the notebook detects CUDA automatically and falls back to CPU.

## Highlights

- **Competitive accuracy** with orders-of-magnitude fewer trainable parameters compared to a fully classical head.
- **Quantum noise analysis** quantifies how depolarizing noise degrades accuracy, providing insight into real-hardware feasibility.
- **Side-by-side comparison** of the quantum hybrid model vs. a classical baseline with matched architecture (512 → 4 → 2).
