# Spatial-Spectral-Bottleneck
This project uncovers the Spatial-Spectral Bottleneck in CNNs, showing that spatial border masking alone backfires by pushing color shortcut reliance into spectral features—whereas KL color-invariance and dual constraints substantially boost out-of-distribution accuracy[cite: 1, 2, 4, 5].

# The Spatial Spectral Bottleneck: How Local Attention Constraints Amplify Color Shortcuts in Convolutional Neural Networks

**Authors:** Sarim Kazmi, Aditya Jhamnani, Gunjan Gyanchandani, Hemang Ganjsinghani  
**Affiliation:** Department of Artificial Intelligence and Data Science, Thadomal Shahani College of Engineering, University of Mumbai, India  
**Contact:** `{sarimkaz175, adityajhamnani13, gunjan.gyanchandani9, hemangjg}@gmail.com`

---

## Table of Contents

1. [Overview & Core Finding](#overview--core-finding)
2. [The Spatial-Spectral Bottleneck & Coupling Hypothesis](#the-spatial-spectral-bottleneck--coupling-hypothesis)
3. [Key Contributions](#key-contributions)
4. [Dataset Construction (Colored CIFAR-10)](#dataset-construction-colored-cifar-10)
5. [Model Architecture](#model-architecture)
6. [Loss Functions & Training Setup](#loss-functions--training-setup)
7. [Evaluation Metrics & Reproducibility](#evaluation-metrics--reproducibility)
8. [Experimental Results (71 Epochs)](#experimental-results-71-epochs)
9. [Discussion & Analytical Insights](#discussion--analytical-insights)
10. [Notebook & Codebase Structure](#notebook--codebase-structure)
11. [Limitations & Future Work](#limitations--future-work)
12. [References](#references)

---

## Overview & Core Finding

Convolutional Neural Networks (CNNs) frequently rely on **shortcut learning**—latching onto low-level statistical regularities in training data (such as background color, textures, or border cues) rather than learning causal, object-centric features like shape and structure. While models trained this way often achieve near-perfect in-distribution accuracy, they suffer sharp performance drops under **out-of-distribution (OOD)** shifts when shortcut correlations break.

A common intuition is to apply **spatial attention regularization**—penalizing activations along image borders where background cues often appear and encouraging focus toward the center/foreground. This project demonstrates that **spatial masking alone is structurally insufficient and can actively backfire** when color shortcuts are present. Restricting spatial border activations reduces border activation (`0.136 -> 0.059`), yet lowers OOD accuracy (`43.36% -> 36.48%`) and increases color confusion (`26.19% -> 30.29%`) compared to an unconstrained baseline.

We term this phenomenon the **Spatial-Spectral Bottleneck**: restricting one shortcut pathway (spatial) incentivizes the network to exploit the alternative pathway (spectral/color) more heavily. By contrast, a **spectral-only Kullback-Leibler (KL) divergence color-invariance loss** recovers substantial OOD accuracy (`59.30%`, `+15.94` percentage points over baseline) and reduces color confusion to `6.71%`, while a **synergistic dual-constraint model** achieves `56.62%` OOD accuracy (`+13.26` percentage points) and `6.86%` color confusion (`-19.33` percentage points).

---

## The Spatial-Spectral Bottleneck & Coupling Hypothesis

### Problem Formulation
- Given a training set $D_{\text{train}} = \{(x_i, y_i)\}_{i=1}^k$ with class labels $y_i$, a spurious correlation occurs when a feature $s(x_i)$ (here, background color) strongly predicts $y$ during training without a true causal relationship in the underlying data-generating distribution.
- In the biased training split, each class $k$ is paired with a dedicated spurious color $c_k$ with high probability ($p_{\text{bias}} = 0.98$).
- At test time, an **OOD evaluation set** permutes/rotates the class-to-color mapping so every test image receives an incorrect spurious color for its true class.
- A shortcut-reliant model exhibits a large accuracy gap: $\text{Acc}(f, D_{\text{train}}) \gg \text{Acc}(f, D_{\text{OOD}})$.

### Spatial vs. Spectral Error Axes
- **Spatial Error:** Occurs when the network attends to non-causal spatial locations—such as image border regions dominated by background color—rather than object-centric foreground regions. Measured via the spatial attention penalty applied to `conv2` feature maps.
- **Spectral Error:** Occurs when the network relies on chromatic/color cues as discriminative features instead of shape or texture. Measured via the **Color Reliance Probe** (color confusion rate).

### The Coupling Hypothesis
- Prior attention regularization often treats spatial and spectral errors as independent.
- This project shows they are **inversely coupled** ("Whac-A-Mole" effect): penalizing border activations blocks the spatial route to background color, prompting the model to lean harder into residual spectral/color cues (including color bleeding into central pixels).

---

## Key Contributions

1. **Identification of the Spatial-Spectral Bottleneck:** Formally characterizes the coupling between spatial attention constraints and spectral shortcut reliance in CNNs trained under spurious color correlations.
2. **Experimental Proof of Spatial Masking Backfire:** Shows in a controlled four-model ablation on Colored CIFAR-10 that spatial-only masking lowers border activation (`0.136 -> 0.059`) while worsening OOD accuracy (`43.36% -> 36.48%`) and color confusion (`26.19% -> 30.29%`).
3. **Color Reliance Study (Behavioral Metric):** Introduces a behavioral evaluation metric measuring how often OOD predictions match the class historically associated with the image's presented OOD color, independent of embedding geometry.
4. **Single-Axis vs. Dual-Constraint Evaluation:** Demonstrates that spectral KL color-invariance is the dominant single fix, and analyzes the synergistic dual-constraint model (`spatial + spectral`) along with resolution-dependent behavior at `32x32`.

---

## Dataset Construction (Colored CIFAR-10)

- **Base Dataset:** **CIFAR-10** (`32x32` RGB images across 10 classes: `airplane`, `automobile`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, `truck`).
  - **Training Split:** `50,000` images (`5,000` per class; `391` batches at batch size `128`).
  - **Test Split:** `10,000` OOD evaluation images (`1,000` per class; `79` batches at batch size `128`).
- **Base Normalization:** Standard CIFAR-10 normalization with mean `(0.5, 0.5, 0.5)` and standard deviation `(0.5, 0.5, 0.5)` per channel (mapping `[0, 1]` to `[-1, 1]`).
- **Spurious Color Mapping (10 Colors for 10 Classes):**
  - `0 (airplane)`: train = `red`, OOD = `green`
  - `1 (automobile)`: train = `green`, OOD = `blue`
  - `2 (bird)`: train = `blue`, OOD = `yellow`
  - `3 (cat)`: train = `yellow`, OOD = `purple`
  - `4 (deer)`: train = `purple`, OOD = `cyan`
  - `5 (dog)`: train = `cyan`, OOD = `orange`
  - `6 (frog)`: train = `orange`, OOD = `pink`
  - `7 (horse)`: train = `pink`, OOD = `lime`
  - `8 (ship)`: train = `lime`, OOD = `brown`
  - `9 (truck)`: train = `brown`, OOD = `red`
- **Channel Zeroing Logic:** Colors are injected by zeroing non-dominant RGB channels (e.g., `red` zeros G & B channels `[1, 2]`; `green` zeros R & B `[0, 2]`; `blue` zeros R & G `[0, 1]`; `yellow` zeros B `[2]`; `purple` zeros G `[1]`; `cyan` zeros R `[0]`, etc.).
- **Signal Weakening & Bias Probability:**
  - In the paper formulation: pixel intensity is scaled by $\alpha = 0.3$ to weaken object signal, with $p_{\text{bias}} = 0.98$ during training (and `0.02` random color noise) and permuted/rotated colors at OOD test time (`bias_prob = 1.0` during evaluation).
  - *Note on notebook code:* Cell `D2` defines `apply_color_bias(img, label, mapping, bias_prob=0.95)` with `img = img * 0.5`, while training cells `G1`–`J1` invoke `batch_apply_color(images, labels_batch, train_color_map, 0.98)`.

---

## Model Architecture

All four models share the exact same `AttentionCNN` architecture so differences stem from the training objective rather than capacity or structure:

1. **Conv Block 1:** `Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1)` -> `ReLU` -> `MaxPool2d(kernel_size=2, stride=2)` -> output shape `[B, 32, 16, 16]`
2. **Conv Block 2:** `Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)` -> `ReLU` -> `MaxPool2d(kernel_size=2, stride=2)` -> output shape `[B, 64, 8, 8]` (cached in `self.last_feature_maps` for spatial penalty computation)
3. **Flatten:** `64 * 8 * 8 = 4096` features (`[B, 4096]`)
4. **Fully Connected 1:** `Linear(4096, 256)` -> `ReLU` -> `[B, 256]`
5. **Fully Connected 2 (Classifier):** `Linear(256, 10)` -> logits `[B, 10]`

---

## Loss Functions & Training Setup

### Combined Objective
$$L = L_{\text{cls}} + \lambda_s L_{\text{spatial}} + \lambda_c L_{\text{color}}$$

1. **Classification Loss ($L_{\text{cls}}$):** Standard cross-entropy loss (`nn.CrossEntropyLoss()`) over predicted class probabilities $\hat{p}_k$.
2. **Spatial Attention Penalty ($L_{\text{spatial}}$):**
   - Uses an `8x8` binary mask $M$ matching the `conv2` spatial resolution: inner `6x6` (`mask[1:-1, 1:-1] = 1.0`, allowed/center) and outer 1-pixel border (`0.0`, penalized/background periphery).
   - Computes `attn = relu(feature_maps.mean(dim=1))`, normalizes per sample by max activation (`+ 1e-8`), multiplies by `(1 - mask)`, and takes the mean over border activations.
3. **KL Color Invariance Loss ($L_{\text{color}}$):**
   - For each batch, creates a color-shuffled version of the inputs by applying a non-identity random permutation of the 3 RGB channels per image (preserving shape/luminance structure while altering color).
   - Computes temperature-scaled softmax probabilities ($\tau = 2.0$) for both original and color-shuffled inputs and minimizes `kl_div(log(probs_shuffled + 1e-8), probs_orig, reduction='batchmean')`.

### Hyperparameters & Ablation Configurations
- **Optimizer:** `Adam` with learning rate `1e-3` (`0.001`)
- **Batch Size:** `128`
- **Epochs:** `71` (training beyond 71 epochs caused numerical instability/fluctuations in the KL divergence term as loss neared zero, indicating convergence at epoch 71)
- **Random Seed:** `42` across PyTorch, CUDA, NumPy, and Python `random`, with `torch.backends.cudnn.deterministic = True` and `torch.backends.cudnn.benchmark = False`.

| Model | $\lambda_s$ (`LAMBDA_SPATIAL`) | $\lambda_c$ (`LAMBDA_COLOR`) | Active Constraints |
| :--- | :---: | :---: | :--- |
| **Baseline** | `0.0` | `0.0` | None (`CrossEntropy` only) |
| **Spatial-only** | `1.0` | `0.0` | Spatial mask only |
| **Spectral-only** | `0.0` | `2.5` | KL color invariance only ($\tau = 2.0$) |
| **Synergistic** | `1.0` | `2.5` | Spatial mask + KL color invariance |

---

## Evaluation Metrics & Reproducibility

- **In-Distribution Train Accuracy:** Accuracy evaluated on the training split with training color mapping.
- **OOD Accuracy:** Accuracy evaluated on the `10,000`-image test split with the rotated/permuted OOD color mapping (`bias_prob = 1.0`). A model fully reliant on the shortcut performs near or below random chance (`~10%`).
- **Color Reliance Probe (Color Confused %):** Percentage of OOD test predictions where the predicted class equals the class whose training color matches the current test image's OOD color. Random chance corresponds to `~10%` (lower is better).
- **Border Activation:** Measures activation in the penalized border region (`0.136` initial to `0.059` after spatial constraint training).

---

## Experimental Results (71 Epochs)

### Paper Summary (Table II & Reported Metrics)

| Model | Train Acc | OOD Acc | OOD $\Delta$ vs. Baseline | Color Confused | Reported Time (Table II) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | `99.97%` | `43.36%` | — | `26.19%` | `1076.9s` |
| **Spatial-only** | `99.84%` | `36.48%` | `-6.88%` | `30.29%` | `1099.6s` |
| **Spectral-only** | `99.80%` | `59.30%` | `+15.94%` | `6.71%` | `1612.2s` |
| **Synergistic** | `99.68%` | `56.62%` | `+13.26%` | `6.86%` | `1640.8s` |

### Notebook Execution Logs (Cells G1–J1)
- **Model 1 (Baseline CNN):** Train acc `99.97%`, OOD acc `43.36%`, elapsed time `975.7s`.
- **Model 2 (Spatial-only CNN):** Train acc `99.84%`, OOD acc `36.48%` (`-6.88%` vs. baseline), elapsed time `1012.3s`.
- **Model 3 (Spectral-only CNN):** Train acc `99.80%`, OOD acc `59.30%` (`+15.94%` vs. baseline), elapsed time `1490.5s`.
- **Model 4 (Synergistic CNN):** Train acc `99.84%`, OOD acc `56.62%` (`+13.26%` vs. baseline), elapsed time `1513.7s`.

---

## Discussion & Analytical Insights

- **Why Spatial-Only Backfires:** Penalizing the outer border of `8x8` feature maps suppresses border activation (`0.136 -> 0.059`), confirming the mask works mechanically. However, because color is present across the image—including central/object regions—the model compensates by increasing reliance on spectral color cues, raising color confusion (`26.19% -> 30.29%`) and hurting OOD accuracy (`43.36% -> 36.48%`).
- **Why Synergistic Slightly Trails Spectral-Only (`56.62%` vs. `59.30%`):** At `32x32` resolution, background color saturates much of the image space, so penalizing the border/periphery can inadvertently penalize valid object features near boundaries. At higher resolutions where objects and backgrounds are better separated spatially, the dual constraint is expected to be even more advantageous.
- **Why Single-Axis Fixes Are Incomplete:** Spatial constraints alone harm OOD generalization (`-6.88%`). Spectral constraints alone significantly improve OOD accuracy (`+15.94%`) and cut color confusion (`6.71%`), but do not explicitly constrain spatial attention locations. Combining both addresses both axes in theory.
- **Compute Trade-off:** Models using KL color invariance require an extra forward pass per batch for color-shuffled inputs, increasing training time by roughly `~50%` (e.g., `~1612s` vs. `~1077s` in Table II), with no extra inference overhead at test time.

---

## Notebook & Codebase Structure

The attached Colab notebook (`PyTorch 2.10.0+cu128`, CUDA GPU) is organized into sequential cells:
- **`CELL A1`:** GPU and PyTorch environment check.
- **`CELL A2`:** Deterministic seed (`42`) setup across PyTorch, CUDA, NumPy, and Python `random`.
- **`CELL B1`:** Core imports (`torch`, `nn`, `optim`, `torchvision`, `matplotlib`, `numpy`, `time`).
- **`CELL C1`–`C2`:** CIFAR-10 loading, normalization, and `DataLoader` setup (`BATCH_SIZE = 128`, `391` train batches, `79` test batches).
- **`CELL D1`–`D3`:** Train/OOD color mappings, `apply_color_bias` & `batch_apply_color` functions, and visualization saved to `color_bias_visualisation.png`.
- **`CELL E1`:** `AttentionCNN` model definition and tensor shape verification.
- **`CELL E2`:** `get_attention_mask(8)`, `spatial_attention_loss`, and visualization saved to `attention_mask.png`.
- **`CELL E3`:** `color_invariance_loss` using RGB channel shuffling and temperature-scaled (`2.0`) KL divergence.
- **`CELL E4`:** `evaluate(...)` helper function for train/OOD accuracy evaluation.
- **`CELL F1`:** `GradCAM` class with forward and full backward hooks resized to `(32, 32)`.
- **`CELL G1`:** Training loop and evaluation for **Model 1: Baseline CNN**.
- **`CELL H1`:** Training loop and evaluation for **Model 2: Spatial-only CNN**.
- **`CELL I1`:** Training loop and evaluation for **Model 3: Spectral-only CNN**.
- **`CELL J1`:** Training loop and evaluation for **Model 4: Synergistic CNN**.

---

## Limitations & Future Work

- Evaluated on `32x32` Colored CIFAR-10 using a two-conv-block CNN (`AttentionCNN`) over `71` epochs.
- Future work suggested in the paper includes testing deeper architectures (such as Vision Transformers), higher-resolution datasets, and real-world/natural shortcut benchmarks such as **ImageNet-C** and **Waterbirds**.

---

## References

1. R. Geirhos et al., *"Shortcut learning in deep neural networks,"* Nature Machine Intelligence, vol. 2, no. 11, pp. 665–673, 2020.
2. R. R. Selvaraju et al., *"Grad-CAM: Visual explanations from deep networks via gradient-based localization,"* Proc. ICCV, 2017, pp. 618–626.
3. A. Krizhevsky, *"Learning multiple layers of features from tiny images,"* Technical Report, University of Toronto, 2009.
4. D. P. Kingma and J. Ba, *"Adam: A method for stochastic optimization,"* Proc. ICLR, 2015.
5. S. Beery, G. Van Horn, and P. Perona, *"Recognition in terra incognita,"* Proc. ECCV, 2018, pp. 456–473.
6. D. Hendrycks and T. Dietterich, *"Benchmarking neural network robustness to common corruptions and perturbations,"* Proc. ICLR, 2019.
7. H. Bahng et al., *"Learning de-biased representations with biased representations,"* Proc. ICML, 2020.
8. J. Hu, L. Shen, and G. Sun, *"Squeeze-and-excitation networks,"* Proc. CVPR, 2018, pp. 7132–7141.
9. S. Woo et al., *"CBAM: Convolutional block attention module,"* Proc. ECCV, 2018, pp. 3–19.
10. V. Mnih et al., *"Recurrent models of visual attention,"* Advances in NeurIPS, vol. 27, 2014.
11. A. S. Ross, M. C. Hughes, and F. Doshi-Velez, *"Right for the right reasons,"* Proc. IJCAI, 2017, pp. 2662–2670.
12. S. Sagawa et al., *"Distributionally robust neural networks for group shifts,"* Proc. ICLR, 2020.
13. M. Arjovsky et al., *"Invariant risk minimization,"* arXiv:1907.02893, 2019.
```[cite: 1, 2, 3, 4, 5, 6]

---

### 3. Short Description for LinkedIn (Under 2,000 Words Including Spaces)

```text
Excited to share our research and PyTorch experimentation project, "The Spatial Spectral Bottleneck: How Local Attention Constraints Amplify Color Shortcuts in Convolutional Neural Networks," co-authored with Sarim Kazmi, Aditya Jhamnani, Gunjan Gyanchandani, and Hemang Ganjsinghani in the Department of Artificial Intelligence and Data Science at Thadomal Shahani College of Engineering, University of Mumbai.

Why This Matters:
Convolutional Neural Networks (CNNs) often take shortcuts—relying on spurious correlations like background color or low-level cues rather than genuine object features. A model can look great on training data while failing when distribution shifts break those shortcuts at test time. A common fix is spatial attention regularization that penalizes border activations to keep focus on object regions. Our work tests whether spatial border masking alone actually fixes color shortcut learning.

What We Built & Tested:
We ran a controlled four-model ablation on Colored CIFAR-10 (50,000 training images and 10,000 out-of-distribution test images across 10 classes with rotated class-color mappings at test time), using a shared CNN architecture, Adam optimizer, fixed seed (42), and 71 epochs of training:
1. Baseline CNN: Standard cross-entropy loss with no spatial or spectral constraints.
2. Spatial-only CNN: Adds an 8x8 spatial attention penalty on conv2 feature maps (penalizing the outer 1-pixel border while allowing the inner 6x6 region).
3. Spectral-only CNN: Adds a temperature-scaled (T = 2.0) KL divergence color-invariance loss over RGB channel-shuffled inputs so predictions stay consistent across color permutations.
4. Synergistic CNN: Combines both the spatial attention penalty and KL color-invariance loss.

Key Findings:
- Spatial masking alone can backfire ("The Spatial-Spectral Bottleneck"): Penalizing border activations reduced border activation from 0.136 to 0.059, confirming the mask worked mechanically—yet OOD accuracy dropped from 43.36% (baseline) to 36.48% (-6.88 percentage points) and color confusion rose from 26.19% to 30.29%.
- Spatial and spectral pathways are coupled: Blocking border attention nudged the model to lean more heavily on spectral/color signals rather than ignoring color shortcuts.
- Spectral invariance drives major OOD gains: The spectral-only model reached 59.30% OOD accuracy (+15.94 percentage points over baseline) and lowered color confusion to 6.71%, while the synergistic dual-constraint model achieved 56.62% OOD accuracy (+13.26 percentage points) and 6.86% color confusion (-19.33 percentage points).

The project also includes PyTorch implementations for color-bias injection, spatial and KL losses, evaluation helpers, and GradCAM visualizations. Looking forward to extending this line of work to higher-resolution datasets, Vision Transformers, and real-world distribution-shift benchmarks.

#MachineLearning #DeepLearning #ComputerVision #PyTorch #OutOfDistribution #RobustAI #CNN #Research
```[cite: 1, 2, 3, 4, 5, 6]
