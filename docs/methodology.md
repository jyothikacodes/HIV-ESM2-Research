# Methodology: EXP-401 Joint Multi-Drug Architecture

## 1. Scientific Rationale

HIV-1 drug resistance exhibits strong cross-resistance structure within and across antiretroviral classes:

- **Protease Inhibitors (`PI`, 99 aa Protease):** `ATV`, `DRV`, `FPV`, `IDV`, `LPV`, `NFV`, `SQV`, `TPV` (8 drugs) share protease active-site and compensatory mutation pathways.
- **Nucleoside Reverse Transcriptase Inhibitors (`NRTI`, 240 aa RT):** `3TC`, `ABC`, `AZT`, `D4T`, `DDI`, `TDF` (6 drugs) share TAMs, `M184V`, `K65R`, and `Q151M` resistance signatures.
- **Non-Nucleoside Reverse Transcriptase Inhibitors (`NNRTI`, 240 aa RT):** `EFV`, `ETR`, `NVP`, `RPV` (4 drugs) share NNRTI-binding-pocket mutations (`K103N`, `Y181C`, `G190A`, `E138K`).

Training 18 independent per-drug models (`M01_Matched`) forces scarce drugs such as **RPV** ($n=302$, $116$ resistant), **ETR** ($n=914$, $265$ resistant), **TDF** ($n=1{,}416$, $159$ resistant), and **DDI** ($n=1{,}696$, $150$ resistant) to learn sequence-resistance representations nearly from scratch. **EXP-401** solves this by combining a single shared PR/RT protein encoder with hierarchical class/drug query conditioning and rarity-aware residue cross-attention (`JointMultidrugModel`, **`1,915,011` trainable parameters**).

## 2. Protein Sequence Representations (ESM-2)

For each Stanford HIVDB sequence $x_i$ of protein $g_i \in \{\text{PR } (99\text{ aa}), \text{RT } (240\text{ aa})\}$, we extract frozen per-residue embeddings $\mathbf{E}_i \in \mathbb{R}^{L \times 1280}$ from `esm2_t33_650M_UR50D` alongside the wild-type subtype B consensus reference embedding $\mathbf{E}_{\text{ref}}^{(g_i)} \in \mathbb{R}^{L \times 1280}$ and residue-level difference representation:

$$\Delta \mathbf{E}_i = \mathbf{E}_i - \mathbf{E}_{\text{ref}}^{(g_i)}$$

Because PI sequences have length $L=99$ and RT sequences have length $L=240$, all PI tensors are padded to $L_{\max}=240$ with explicit boolean `residue_mask` so padding positions are excluded from self-attention keys, mean pooling, and cross-attention softmax normalization.

## 3. Rare-Mutation-Aware Feature Modulation

Within each outer CV fold strictly using **training-split sequences only** (avoiding validation/test frequency leakage), empirical non-reference residue frequencies $f(p, a)$ are computed at every position $p$ and standard amino acid $a$:

$$r_{i,p} = \begin{cases} \dfrac{1}{f(p, x_{i,p}) + \epsilon}, & x_{i,p} \neq x^{\text{ref}}_p \text{ and } x_{i,p} \in \mathcal{A} \\ 1.0, & \text{otherwise} \end{cases}$$

with $\epsilon = 10^{-6}$ and non-reference mutation indicator $m_{i,p} \in \{0, 1\}$.

## 4. `JointMultidrugModel` (`src/models/joint_multidrug.py`)

| Stage | Component | Mathematical / Tensor Operation | Dimension |
| --- | --- | --- | --- |
| **Input Projections** | `SharedSequenceEncoder` | $W_{\text{pat}}\mathbf{E} + W_{\text{diff}}\Delta\mathbf{E} + W_{\text{mut}}m + \mathbf{e}_{\text{gene}} + \mathbf{PE}_{\text{sin}}$ | $B \times L \times 256$ |
| **Contextualization** | Masked Self-Attention + Post-LN FFN | 4-head MHA with `key_padding_mask=~residue_mask` + GELU FFN | $B \times L \times 256$ |
| **Global Pooling** | Masked Mean Pool | $\mathbf{h}_{\text{global}} = \frac{\sum_p \mathbf{h}_p \cdot \text{mask}_p}{\sum_p \text{mask}_p}$ | $B \times 256$ |
| **Hierarchical Query** | Class + Drug Embeddings | $\mathbf{q}_d = \mathbf{e}_{\text{drug}}(d) + \mathbf{e}_{\text{class}}(c(d))$ ($d=0\dots 17$) | $B \times 18 \times 256$ |
| **Rarity Cross-Attn** | Drug-Conditioned Residue Attention | $a_{d,p} = \text{softmax}_p\!\left(\frac{\mathbf{q}_d^\top \mathbf{k}_p}{\sqrt{256}} + \gamma \log(\text{clip}(r_p, 1, 50)) m_p + \text{mask}_p\right)$ | $B \times 18 \times 256$ |
| **Adaptive Gate** | Query-Context Fusion | $\mathbf{g}_d = \sigma(\text{MLP}([\mathbf{z}_d, \mathbf{h}_{\text{global}}, \mathbf{q}_d]))$, $\mathbf{u}_d = \mathbf{g}_d \odot \mathbf{z}_d + (1-\mathbf{g}_d)\odot\mathbf{h}_{\text{global}}$ | $B \times 18 \times 256$ |
| **Multitask Readout** | Binary + Continuous Heads | $\text{trunk}([\mathbf{u}_d, \mathbf{q}_d]) \to (\hat{y}^{\text{logit}}_d, \hat{y}^{\log_{10}\text{FC}}_d)$ | $B \times 18$ |

## 5. Masked Multi-Task Objective & Training Protocol

Each panel only carries fold-change (FC) measurements for drugs tested on that panel (`28,164` finite labels out of $5{,}846 \times 18 = 105{,}228$ cross-panel slots, i.e., `26.76%` observed / `73.24%` sparse; within the `35,156` panel-eligible slots, coverage is `80.1%`). The masked multi-task loss (`masked_multitask_loss`) averages uniformly across **observed tasks per batch** while guaranteeing **exact zero gradients on unobserved entries**:

$$\mathcal{L} = \frac{1}{|D_{\text{active}}|}\sum_{d \in D_{\text{active}}} \text{BCEWithLogits}_d + 0.5 \cdot \frac{1}{|D_{\text{active}}|}\sum_{d \in D_{\text{active}}} \text{SmoothL1}_{\beta=0.5}\!\left(\hat{y}^{\log_{10}\text{FC}}_d, \log_{10}(\max(\text{FC}_d, 0.01))\right)$$

Binary resistance ground truth follows the Stanford HIVDB threshold $\text{FC} \ge 3.0$.

## 6. Mechanistic Ablation: Separating Shared Backbone from Drug Conditioning

To avoid over-attributing gains to individual components, EXP-401 compares three matched architectures under identical unified splits:

1. **`M01_Matched` (`1,558,788` params/drug × 18 = `28.06M` total):** Separate per-drug `AdaptiveFusionESM2Matched` models.
2. **`JointSharedNoDrugControl` (`1,260,068` params):** Uses the **exact same** `SharedSequenceEncoder` and masked global pooling across all 5,846 panels, followed by a shared trunk and 18 linear readout heads — with **no drug embeddings, no class embeddings, and no rarity-modulated drug cross-attention**.
3. **`EXP401_Joint` (`1,915,011` params):** Adds class+drug queries and rarity cross-attention on top of `SharedSequenceEncoder`.

Empirical Track B 5-Seed Mean decomposition shows both mechanisms contribute significantly:
- Shared-backbone representation learning contributes **`+0.00363` AUROC** (`0.94798 - 0.94435`) and explains almost all of the **RPV** gain (`+0.03912` shared-backbone effect vs `-0.00130` drug-conditioning effect).
- Drug-conditioning + rarity cross-attention adds a further **`+0.00521` AUROC** ($95\%$ CI $[+0.00311, +0.00745]$, $p_{\text{Holm}} = 0.0008$), cuts multi-seed variance by **~34% SD** (`0.00245` vs `0.00371`), and drives statistically significant gains on **DDI** (`+0.04304`, $p_{\text{Holm}}=0.0036$) and **AZT** (`+0.00718`, $p_{\text{Holm}}=0.0036$).
