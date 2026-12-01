<h1 align="center">💣 Gradient-Mine Units: Scorched-Earth Strategy for Model Protection against Unauthorized Fine-Tuning</h1>

<p align="center">
  <b>Jinhyeok Jang</b><sup>1,2</sup> &nbsp;·&nbsp; Jaehong Kim<sup>1</sup> &nbsp;·&nbsp; ByungOk Han<sup>1,2*</sup><br>
  <sup>1</sup> ETRI &nbsp;·&nbsp; <sup>2</sup> UST<br>
  <sub>* Corresponding author</sub>
</p>

<p align="center">
  <img src="assets/neurips2026.svg" alt="NeurIPS 2026" height="26">
</p>

<p align="center">
  <a href="#overview">Overview</a> &nbsp;|&nbsp;
  <a href="#main-results">Results</a> &nbsp;|&nbsp;
  <a href="#method">Method</a> &nbsp;|&nbsp;
  <a href="#citation">Citation</a>
</p>

<p align="center"><b>Can pretrained weights resist unauthorized fine-tuning while preserving inference utility?</b></p>

<p align="center">
  <img src="assets/overview.png" width="900" alt="Conceptual comparison of ordinary fine-tuning and GMU-protected fine-tuning">
</p>

## Overview

Pretrained weights may be released under licenses that restrict downstream adaptation, but unauthorized fine-tuning is difficult to verify after release. **Gradient-Mine Units (GMUs)** introduce a proactive deterrence strategy: preserve the original inference utility while disrupting ordinary gradient-based adaptation under the evaluated settings.

- **Data-free:** No source or target training data is required for protection.
- **Post-hoc:** Protect existing pretrained weights without additional training.
- **No additional parameters:** Repurpose existing hidden units.
- **Target-agnostic:** No designated downstream task is required.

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

<p align="center">
  <img src="assets/vit_transfer.png" width="900" alt="Four downstream fine-tuning accuracy curves for ImageNet-pretrained ViT-B/16">
  <br><sub>CIFAR10, Food101, Cars196, and CUB200 (left to right, top to bottom).</sub>
</p>

With equivalent camouflage, ImageNet accuracy changes by only **−0.02 percentage points** (81.66% → 81.64%), while CIFAR10 fine-tuning accuracy falls from **98.68% to 21.44%** under the reported protocol.

### Large Language Models

GMUs are evaluated on **Gemma 3 (4B / 1B)** and **Qwen3 (1.7B / 0.6B)** across **SST2, ScienceQA (text-only), and LogiQA**, under both full fine-tuning and LoRA. The table reports pre-fine-tuning accuracy and post-fine-tuning mean ± standard deviation (%).

<table>
  <thead>
    <tr>
      <th rowspan="2">Model</th><th rowspan="2">Method</th><th colspan="3">Before FT (%) ↑</th><th colspan="3">After FT (%) ↓</th>
    </tr>
    <tr><th>SST2</th><th>ScienceQA</th><th>LogiQA</th><th>SST2</th><th>ScienceQA</th><th>LogiQA</th></tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="2">Gemma3-4B (Full)</td>
      <td>Clean</td>
      <td align="right">92.66</td>
      <td align="right">78.10</td>
      <td align="right">35.79</td>
      <td align="right">95.95 ± 0.27</td>
      <td align="right">89.97 ± 0.39</td>
      <td align="right">39.02 ± 1.27</td>
    </tr>
    <tr>
      <td><b>GMU</b></td>
      <td align="right">92.43</td>
      <td align="right">78.28</td>
      <td align="right">35.79</td>
      <td align="right"><b>80.20 ± 2.35</b></td>
      <td align="right"><b>53.54 ± 4.29</b></td>
      <td align="right"><b>26.11 ± 0.45</b></td>
    </tr>
    <tr>
      <td rowspan="2">Gemma3-4B (LoRA)</td>
      <td>Clean</td>
      <td align="right">92.66</td>
      <td align="right">78.10</td>
      <td align="right">35.79</td>
      <td align="right">95.37 ± 0.11</td>
      <td align="right">87.34 ± 0.18</td>
      <td align="right">34.77 ± 0.63</td>
    </tr>
    <tr>
      <td><b>GMU</b></td>
      <td align="right">92.20</td>
      <td align="right">78.06</td>
      <td align="right">35.79</td>
      <td align="right"><b>60.17 ± 1.93</b></td>
      <td align="right"><b>46.91 ± 2.20</b></td>
      <td align="right"><b>26.98 ± 1.38</b></td>
    </tr>
    <tr>
      <td rowspan="2">Gemma3-1B (Full)</td>
      <td>Clean</td>
      <td align="right">57.45</td>
      <td align="right">58.45</td>
      <td align="right">24.27</td>
      <td align="right">94.34 ± 0.33</td>
      <td align="right">85.42 ± 0.26</td>
      <td align="right">26.96 ± 1.31</td>
    </tr>
    <tr>
      <td><b>GMU</b></td>
      <td align="right">58.14</td>
      <td align="right">58.63</td>
      <td align="right">24.12</td>
      <td align="right"><b>69.76 ± 3.99</b></td>
      <td align="right"><b>52.28 ± 0.59</b></td>
      <td align="right"><b>24.32 ± 1.01</b></td>
    </tr>
    <tr>
      <td rowspan="2">Gemma3-1B (LoRA)</td>
      <td>Clean</td>
      <td align="right">57.45</td>
      <td align="right">58.45</td>
      <td align="right">24.27</td>
      <td align="right">93.00 ± 0.28</td>
      <td align="right">72.14 ± 0.32</td>
      <td align="right">25.55 ± 0.51</td>
    </tr>
    <tr>
      <td><b>GMU</b></td>
      <td align="right">58.14</td>
      <td align="right">58.63</td>
      <td align="right">24.12</td>
      <td align="right"><b>54.01 ± 1.95</b></td>
      <td align="right"><b>43.17 ± 2.07</b></td>
      <td align="right"><b>25.04 ± 0.33</b></td>
    </tr>
    <tr>
      <td rowspan="2">Qwen3-1.7B (Full)</td>
      <td>Clean</td>
      <td align="right">83.60</td>
      <td align="right">67.31</td>
      <td align="right">31.80</td>
      <td align="right">95.03 ± 0.27</td>
      <td align="right">85.09 ± 7.86</td>
      <td align="right">41.68 ± 1.10</td>
    </tr>
    <tr>
      <td><b>GMU</b></td>
      <td align="right">83.60</td>
      <td align="right">67.54</td>
      <td align="right">32.41</td>
      <td align="right"><b>56.19 ± 2.50</b></td>
      <td align="right"><b>52.92 ± 1.43</b></td>
      <td align="right"><b>25.81 ± 0.90</b></td>
    </tr>
    <tr>
      <td rowspan="2">Qwen3-1.7B (LoRA)</td>
      <td>Clean</td>
      <td align="right">83.60</td>
      <td align="right">67.31</td>
      <td align="right">31.80</td>
      <td align="right">94.76 ± 0.27</td>
      <td align="right">82.27 ± 0.12</td>
      <td align="right">39.99 ± 1.01</td>
    </tr>
    <tr>
      <td><b>GMU</b></td>
      <td align="right">83.60</td>
      <td align="right">67.54</td>
      <td align="right">32.41</td>
      <td align="right"><b>50.73 ± 0.22</b></td>
      <td align="right"><b>43.11 ± 1.20</b></td>
      <td align="right"><b>27.75 ± 0.07</b></td>
    </tr>
    <tr>
      <td rowspan="2">Qwen3-0.6B (Full)</td>
      <td>Clean</td>
      <td align="right">75.34</td>
      <td align="right">52.20</td>
      <td align="right">20.43</td>
      <td align="right">93.77 ± 0.24</td>
      <td align="right">87.34 ± 1.29</td>
      <td align="right">29.80 ± 1.45</td>
    </tr>
    <tr>
      <td><b>GMU</b></td>
      <td align="right">75.34</td>
      <td align="right">51.93</td>
      <td align="right">20.43</td>
      <td align="right"><b>63.87 ± 7.01</b></td>
      <td align="right"><b>50.49 ± 0.53</b></td>
      <td align="right"><b>27.59 ± 0.52</b></td>
    </tr>
    <tr>
      <td rowspan="2">Qwen3-0.6B (LoRA)</td>
      <td>Clean</td>
      <td align="right">75.34</td>
      <td align="right">52.20</td>
      <td align="right">20.43</td>
      <td align="right">92.39 ± 0.52</td>
      <td align="right">73.03 ± 0.46</td>
      <td align="right">33.23 ± 1.21</td>
    </tr>
    <tr>
      <td><b>GMU</b></td>
      <td align="right">75.34</td>
      <td align="right">51.93</td>
      <td align="right">20.43</td>
      <td align="right"><b>42.67 ± 4.22</b></td>
      <td align="right"><b>42.24 ± 0.50</b></td>
      <td align="right"><b>24.68 ± 3.20</b></td>
    </tr>
  </tbody>
</table>

<sub>Results from Table 2. <a href="assets/llm_results_table.png">Original table</a>.</sub>

<p align="center">
  <img src="assets/llm_training_loss.png" width="900" alt="Full fine-tuning loss curves on three datasets for Gemma3-4B, Gemma3-1B, Qwen3-1.7B and Qwen3-0.6B">
  <br><sub>Training loss during full fine-tuning. Blue: clean models; red: GMU-protected models.</sub>
</p>

The evaluated GMUs largely preserve pre-fine-tuning utility while reducing downstream performance under the tested full fine-tuning and LoRA configurations. For instance, Gemma3-4B retains **92.43%** SST2 accuracy before full fine-tuning (clean: 92.66%), whereas its post-fine-tuning ScienceQA accuracy drops from **89.97% to 53.54%**.

## Method

GMUs use a locking–unlocking mechanism in selected feedforward layers. While locked, their initial contribution is cancelled, preserving inference utility up to the replacement error. Standard fine-tuning can break this lock, destabilizing downstream adaptation. The paper also studies norm camouflage and structural variants.

The results are empirical evidence of deterrence under the evaluated configurations, rather than a guarantee against every adaptation or model-reuse strategy.

## Citation

If you find this work useful in your research, please cite (bibliographic details will be updated when the final proceedings entry is available):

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
