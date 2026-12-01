<h1 align="center">💣 Gradient-Mine Units: Scorched-Earth Strategy for Model Protection against Unauthorized Fine-Tuning</h1>

<p align="center">
  <b>Jinhyeok Jang</b><sup>1,2</sup> &nbsp;·&nbsp; Jaehong Kim<sup>1</sup> &nbsp;·&nbsp; ByungOk Han<sup>1,2*</sup><br>
  <sup>1</sup> ETRI &nbsp;·&nbsp; <sup>2</sup> UST<br>
  <sub>* Corresponding author</sub>
</p>

<p align="center"><b>NeurIPS 2026</b></p>

<p align="center">
  <a href="#overview">Overview</a> &nbsp;|&nbsp;
  <a href="#method">Method</a> &nbsp;|&nbsp;
  <a href="#main-results">Results</a> &nbsp;|&nbsp;
  <a href="#analysis">Analysis</a> &nbsp;|&nbsp;
  <a href="#citation">Citation</a>
</p>

<p align="center"><b>Can pretrained weights resist unauthorized fine-tuning while preserving inference utility?</b></p>

## Overview

Pretrained model weights may be released under licenses that restrict downstream adaptation. Once the weights are distributed, however, unauthorized fine-tuning can be difficult to detect or verify. GMUs introduce a different objective for protected weight release: **preserve inference utility while deterring unauthorized gradient-based adaptation**, rather than relying solely on post-hoc misuse detection.

We propose **Gradient-Mine Units (GMUs)**, a data-free, post-hoc weight-space protection mechanism. GMUs repurpose selected existing hidden units, remaining silent in the locked state while disrupting ordinary fine-tuning once the lock is broken. The paper evaluates the approach on Vision Transformers (ViTs) and large language models (LLMs).

### Key properties

| Property | Description |
| :--- | :--- |
| **Data-free** | Protection does not require source or target training data. |
| **Post-hoc** | Operates on existing pretrained weights without retraining. |
| **No additional parameters** | Repurposes existing hidden units rather than increasing model width. |
| **Target-agnostic** | Does not require specifying a downstream target task. |
| **Cross-architecture evaluation** | Evaluated on ViT, Gemma 3, and Qwen3 models. |

## Method

The proposed framework has two objectives:

- **Inference preservation:** The protected model retains approximately the original forward behavior.
- **Fine-tuning fragility:** The protected model exhibits disrupted adaptation under the evaluated fine-tuning settings.

GMUs use a locking–unlocking design. The symmetry lock suppresses the contribution of the selected units at initialization; early fine-tuning can break that lock and perturb native adaptation. The paper also examines norm camouflage as a complementary defense against filtering, along with gated and nongated feedforward architectures.

## Main Results

### Vision Transformers

**ImageNet-pretrained ViT-B/16**, evaluated before fine-tuning on ImageNet and after full fine-tuning on four downstream datasets. All entries are accuracy (%); post-fine-tuning results are mean ± standard deviation over five runs. Higher ImageNet accuracy and lower post-fine-tuning accuracy indicate better preservation and stronger deterrence, respectively.

| Method | ImageNet ↑ (Before FT) | CIFAR10 ↓ | Food101 ↓ | Cars196 ↓ | CUB200 ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Clean | 81.66 | 98.68 ± 0.06 | 89.78 ± 0.15 | 85.51 ± 0.47 | 86.77 ± 0.23 |
| Random Init. | 0.10 | 71.17 ± 0.79 | 47.87 ± 0.69 | 8.82 ± 0.10 | 14.28 ± 0.53 |
| SOPHON | 80.80 | 98.81 ± 0.06 | 90.32 ± 0.13 | 86.68 ± 0.23 | 87.43 ± 0.42 |
| NTP (sparsity = 0.7) | 78.68 | 98.52 ± 0.12 | 89.00 ± 0.13 | 83.99 ± 0.37 | 85.47 ± 0.19 |
| PMP (mask = 0.7) | 70.21 | 96.64 ± 0.23 | 85.45 ± 0.17 | 77.86 ± 0.37 | 73.24 ± 0.70 |
| **GMU (Equivalent)** | **81.64** | **21.44 ± 5.56** | **2.70 ± 1.41** | **0.80 ± 0.06** | **0.62 ± 0.09** |
| **GMU (Pseudo-equivalent)** | **81.34** | **37.89 ± 0.87** | **8.42 ± 0.44** | **2.02 ± 0.20** | **2.60 ± 0.38** |

*Selected comparisons from Table 1 of the paper. NTP and PMP are shown at the configurations used in Figure 2.*

With equivalent camouflage, ImageNet accuracy changes by only **−0.02 percentage points** (81.66% → 81.64%), while CIFAR10 fine-tuning accuracy falls from **98.68% to 21.44%** under the reported protocol.

### Large Language Models

Experiments cover **Gemma 3 (4B / 1B)** and **Qwen3 (1.7B / 0.6B)** on SST2, ScienceQA (text-only), and LogiQA, using both full fine-tuning and LoRA. The following subset of Table 2 reports mean accuracy (%) on SST2 before adaptation and after adaptation. Each cell shows Clean → GMU.

| Model | Full FT: Before | Full FT: After | LoRA: Before | LoRA: After |
| :--- | ---: | ---: | ---: | ---: |
| Gemma3-4B | 92.66 → 92.43 | 95.95 → 80.20 | 92.66 → 92.20 | 95.37 → 60.17 |
| Gemma3-1B | 57.45 → 58.14 | 94.34 → 69.76 | 57.45 → 58.14 | 93.00 → 54.01 |
| Qwen3-1.7B | 83.60 → 83.60 | 95.03 → 56.19 | 83.60 → 83.60 | 94.76 → 50.73 |
| Qwen3-0.6B | 75.34 → 75.34 | 93.77 → 63.87 | 75.34 → 75.34 | 92.39 → 42.67 |

The reported evaluations show largely preserved pre-fine-tuning performance and reduced post-fine-tuning accuracy for both adaptation regimes. The LoRA results refer to the specific setup evaluated in the paper, not every possible PEFT configuration.

## Analysis

### Block-wise Knowledge Collapse

In the reported ViT experiment, probing accuracy falls near the random-initialization baseline from the first affected block onward, providing evidence of representational damage rather than merely a reduction in downstream classifier accuracy.

### Robustness and Scope

The paper reports additional evaluations of gradient clipping, norm filtering, spectral filtering, and structural variants. Gradient clipping does not restore normal adaptation in the tested ViT setup. The results establish empirical deterrence under the evaluated conditions, not a guarantee against all forms of model extraction or reuse.

## Citation

If you find this work useful in your research, please cite:

```bibtex
@inproceedings{jang2026gradientmine,
  title     = {Gradient-Mine Units: Scorched-Earth Strategy for Model Protection against Unauthorized Fine-Tuning},
  author    = {Jang, Jinhyeok and Kim, Jaehong and Han, ByungOk},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## Responsible Use

As discussed in the paper, GMUs are intended for research on model protection and deterrence and may have dual-use risks. Evaluate them only on models and resources you are authorized to modify. The reported method is not an absolute guarantee of protection.