# ICLAS — System Architecture

**Lakshya Gupta | April 2026**

*Architecture Documentation*

---

## Table of Contents

1. [System Overview](about:blank#1-system-overview)
2. [Architecture Diagram — Full Pipeline](about:blank#2-architecture-diagram--full-pipeline)
3. [Stage 0 — Input and Preprocessing](about:blank#3-stage-0--input-and-preprocessing)
4. [Stage 1 — Baseline Feature Extractor (ECAPA-TDNN)](about:blank#4-stage-1--baseline-feature-extractor-ecapa-tdnn)
5. [Stage 2 — Personalized Anomaly Detection](about:blank#5-stage-2--personalized-anomaly-detection)
6. [Stage 3 — Gated Continual Updating](about:blank#6-stage-3--gated-continual-updating)
7. [Stage 4 — Longitudinal Deviation Tracking](about:blank#7-stage-4--longitudinal-deviation-tracking)
8. [Training Datasets and Their Roles](about:blank#8-training-datasets-and-their-roles)
9. [What Is Trained vs. What Is Pretrained](about:blank#9-what-is-trained-vs-what-is-pretrained)
10. [Design Decisions and Justifications](about:blank#10-design-decisions-and-justifications)

---

## 1. System Overview

ICLAS monitors how an **individual infant’s cry evolves over time** and flags cries that deviate significantly from that specific infant’s own established acoustic pattern. It is **non-diagnostic** — it does not claim to identify diseases. It surfaces early-warning signals for caregiver attention, analogous to how a fitness tracker alerts you when your resting heart rate is unusually high.

**Core design principle:** Instead of classifying cries into universal categories (hunger, pain, discomfort) using a shared model, ICLAS builds a personalized acoustic profile per infant and tracks longitudinal drift in that profile.

---

## 2. Architecture Diagram — Full Pipeline

```mermaid
flowchart TD
    RAW(["Raw cry audio .wav"])

    subgraph S0["Stage 0 — Preprocessing"]
        direction TB
        P1["Resample to 16 kHz · Mono · Normalize"]
        P2["STFT — 25 ms window, 10 ms hop"]
        P3["80-dim log Mel filterbank  T × 80"]
        P4["Segment — 3-sec windows, 1-sec stride"]
        P1 --> P2 --> P3 --> P4
    end

    subgraph S1["Stage 1 — ECAPA-TDNN Feature Extractor"]
        direction TB
        S1A["Conv1D + SE-Res2Block 1 + SE-Res2Block 2   FROZEN"]
        S1B["SE-Res2Block 3 + Multi-Scale Aggregation + Attentive Pooling   FINE-TUNED"]
        S1C["FC + BatchNorm → 192-dim L2-normalised embedding   FINE-TUNED"]
        S1A --> S1B --> S1C
    end

    AVG["Session Averaging<br/>e_ik = 1/N × Σ e_ijk<br/>One 192-dim vector per infant per session"]

    subgraph S2T["Stage 2 — Anomaly Model Training  baseline sessions"]
        direction LR
        T1["Autoencoder<br/>192→64→32→64→192<br/>Loss: MSE · AdamW"]
        T2["One-Class SVM<br/>RBF kernel<br/>ν boundary"]
        T3["GMM<br/>K components<br/>EM fit"]
    end

    subgraph S2I["Stage 2 — Inference  new sessions"]
        direction TB
        I1["e_new → trained anomaly model"]
        I2["Anomaly score  s"]
        I1 --> I2
    end

    subgraph S3["Stage 3 — Gated Continual Updating"]
        direction TB
        G1{"backbone confidence<br/>low-distress > θ_gate?"}
        G2["ACCEPT<br/>Add to baseline · retrain model<br/>Recalibrate θ_alert"]
        G3["REJECT<br/>Log score + timestamp<br/>Model unchanged"]
        G1 -->|"Yes — developmental drift"| G2
        G1 -->|"No — illness / distress"| G3
    end

    subgraph S4["Stage 4 — Longitudinal Deviation Tracking"]
        direction TB
        L1["Per-clip score  s_t > θ_clip → soft flag"]
        L2["24–48 h rolling mean  μ_t"]
        L3{"M = 3 consecutive windows<br/>μ_t > θ_alert?"}
        L4["CAREGIVER ALERT"]
        L5["Continue monitoring"]
        L1 --> L2 --> L3
        L3 -->|"Yes"| L4
        L3 -->|"No"| L5
    end

    RAW --> S0 --> S1 --> AVG
    AVG -->|"First N sessions — baseline building"| S2T
    AVG -->|"Subsequent sessions — inference"| S2I
    S2T --> S3
    S2I --> S3
    S3 --> S4
```

---

## 3. Stage 0 — Input and Preprocessing

**Purpose:** Convert raw audio into the exact input format ECAPA-TDNN was trained on.

| Step | Operation | Output |
| --- | --- | --- |
| 1 | Resample to 16,000 Hz | 16kHz waveform |
| 2 | Convert to mono (average channels) | 1-channel waveform |
| 3 | Amplitude normalize (÷ max abs value) | Waveform ∈ [−1, 1] |
| 4 | STFT — 25ms Hann window, 10ms hop | Magnitude spectrogram |
| 5 | 80 Mel triangular filterbanks (20Hz–8000Hz) | [T × 80] |
| 6 | Log compression | Log Mel filterbank features |
| 7 | Segment into 3-second windows (1-sec stride) | Multiple [300 × 80] windows |

**Tools:** `torchaudio`, `librosa`

```mermaid
flowchart LR
    IN(["Raw .wav"])
    R["Resample\n16,000 Hz"]
    M["Mono\naverage channels"]
    N["Amplitude\nnormalize"]
    ST["STFT\n25 ms window\n10 ms hop"]
    MEL["80 Mel\nfilterbanks\n20 Hz–8 kHz"]
    LOG["Log\ncompression"]
    SEG["Segment\n3-sec windows\n1-sec stride"]
    OUT(["Multiple\n300 × 80\nwindows"])

    IN --> R --> M --> N --> ST --> MEL --> LOG --> SEG --> OUT
```

---

## 4. Stage 1 — Baseline Feature Extractor (ECAPA-TDNN)

### 4.1 What ECAPA-TDNN Is

ECAPA-TDNN (Emphasized Channel Attention, Propagation and Aggregation Time-Delay Neural Network) is a speaker verification architecture developed by Desplanques et al. (2020). It was designed to produce compact, discriminative embeddings that encode speaker acoustic identity rather than linguistic content.

### 4.2 Model Initialization and Fine-Tuning

| Property | Value |
| --- | --- |
| Initialization | `speechbrain/spkrec-ecapa-voxceleb` (VoxCeleb1 + VoxCeleb2, ~7000 adult speakers) |
| Fine-tuning dataset | CryCeleb2023 (586 single-session infants) + Baby Chillanto + Donate-a-Cry |
| Fine-tuning task | Speaker verification on infant cries — same infants’ recordings as positives |
| Training loss | **Contrastive — NT-Xent (SimCLR) or GE2E loss** |
| Optimizer | AdamW — lr = 1e-5, weight_decay = 1e-4 |
| Fine-tuning strategy | Partial: lower SE-Res2Blocks frozen; upper block + pooling + FC head updated |
| Output dimensionality | 192-dimensional L2-normalized embedding |

```python
from speechbrain.pretrained import EncoderClassifier
import torch

model = EncoderClassifier.from_hparams(
    source='speechbrain/spkrec-ecapa-voxceleb'
)

# Freeze lower layers — preserve general acoustic features
for name, param in model.named_parameters():
    if 'res2block.0' in name or 'res2block.1' in name or 'conv' in name:
        param.requires_grad = False

optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=1e-5,
    weight_decay=1e-4
)

# Contrastive training loss — NT-Xent (SimCLR) or GE2E
# Positive pairs: two recordings from the same infant
# Negative pairs: recordings from different infants
# loss = NT_Xent_Loss(embeddings, labels)  OR  GE2E_Loss(embeddings)
```

### 4.3 Critical Data Split — Preventing Leakage

This is the most important constraint in the entire pipeline. CryCeleb2023 must be split before any fine-tuning occurs:

```
Fine-tuning corpus (no overlap with evaluation set)
  ├── CryCeleb2023 — 586 single-session infants  ──►  ECAPA fine-tuning
  ├── Baby Chillanto — ~370 recordings            ──►  ECAPA fine-tuning
  └── Donate-a-Cry Corpus — ~500 recordings       ──►  ECAPA fine-tuning

CryCeleb2023 — 200 paired infants (birth + discharge)
  HELD OUT from all fine-tuning
  ├── Birth session embeddings   →  Stage 2: per-infant anomaly model training
  ├── Discharge session embeds   →  Stage 4: first longitudinal data point
  └── Both sessions              →  CADS: MANOVA validation
```

**Why this split is non-negotiable:** If ECAPA is fine-tuned on the same 200 infants whose embeddings are used to train and evaluate Stage 2, the anomaly models are evaluating embeddings the backbone has already overfit to. Results would be meaningless.

The structural convenience here: the 586 single-session infants can’t be used for MANOVA anyway (MANOVA requires both sessions), so they are naturally available for ECAPA fine-tuning without sacrificing any evaluation data.

### 4.4 ECAPA-TDNN Internal Architecture

```mermaid
flowchart TD
    IN(["T × 80  Log Mel spectrogram\nT ≈ 300 frames per 3-sec window"])

    subgraph FROZEN["FROZEN — preserved VoxCeleb pretraining"]
        direction TB
        C1["Conv1D\n512 channels"]
        B1["SE-Res2Block 1\nRes2Net branches + Squeeze-Excitation"]
        B2["SE-Res2Block 2\nRes2Net branches + Squeeze-Excitation"]
        C1 --> B1 --> B2
    end

    subgraph TUNED["FINE-TUNED — adapted to infant cry domain"]
        direction TB
        B3["SE-Res2Block 3\nRes2Net branches + Squeeze-Excitation"]
        AGG["Multi-Scale Feature Aggregation\nconcatenate all block outputs → 1536-dim"]
        POOL["Attentive Statistics Pooling\nlearned per-frame attention weights\nweighted mean + weighted std → 3072-dim"]
        FC["FC + BatchNorm → 192-dim embedding"]
        B3 --> AGG --> POOL --> FC
    end

    OUT(["e ∈ ℝ¹⁹²\none L2-normalised vector per audio window"])

    IN --> FROZEN --> TUNED --> OUT
```

### 4.5 Why ECAPA-TDNN for ICLAS

| ECAPA Innovation | Why It Matters for Infant Cry |
| --- | --- |
| SE-Res2Blocks: multi-scale frequency analysis | Infant cries span multiple frequency scales; Res2Net captures them jointly |
| Channel attention (SE) | Emphasizes acoustically informative channels; suppresses noise |
| Multi-scale feature aggregation | Aggregates both local and global temporal patterns within a cry |
| Attentive statistics pooling | Down-weights noisy frames; up-weights cry-rich frames automatically |
| 192-dim compact embedding | Small enough for per-infant online anomaly detection; rich enough to discriminate identity |
| Speaker-identity geometry | Embedding space organizes by acoustic identity — directly useful for detecting *who has changed* |

### 4.6 Why Fine-Tune Rather Than Freeze

| Concern | Response |
| --- | --- |
| VoxCeleb is adult speech; infant cries have higher F0, different spectral structure | Fine-tuning corrects this domain mismatch, shifting embedding geometry toward infant cry acoustics |
| Small dataset (6.5 hours vs. 2000 hours for VoxCeleb) | Partial fine-tuning (freeze lower blocks) and AdamW weight decay together prevent overfitting |
| Risk of catastrophic forgetting | Freezing the first two SE-Res2Blocks preserves general low-level acoustic features |
| Why not train from scratch? | Insufficient data — speaker verification models need large-scale corpora |

---

## 5. Stage 2 — Personalized Anomaly Detection

This stage is the core of ICLAS’s personalization. Three architecturally distinct options are evaluated and compared:

```mermaid
flowchart TD
    EMB(["192-dim ECAPA embedding  e\ntrained on infant’s own baseline sessions only"])

    subgraph AE_BOX["Option A — Autoencoder  Primary"]
        direction TB
        AE_E["Encoder\n192 → 128 → 64 → 32  ReLU"]
        AE_B["Bottleneck\n32-dim latent"]
        AE_D["Decoder\n32 → 64 → 128 → 192"]
        AE_S["Anomaly Score = MSE e, ê"]
        AE_E --> AE_B --> AE_D --> AE_S
    end

    subgraph SVM_BOX["Option B — One-Class SVM"]
        direction TB
        SVM_T["RBF hypersphere boundary\nν = 0.05–0.1  γ = scale"]
        SVM_S["Anomaly Score = signed distance from boundary\nnegative = outside boundary = anomalous"]
        SVM_T --> SVM_S
    end

    subgraph GMM_BOX["Option C — Gaussian Mixture Model"]
        direction TB
        GMM_F["K = 2–5 components\nfitted by EM  K chosen by BIC"]
        GMM_S["Anomaly Score = −log p e given GMM"]
        GMM_F --> GMM_S
    end

    THR["Threshold θ\n95th–99th percentile of training errors"]

    EMB --> AE_BOX & SVM_BOX & GMM_BOX
    AE_BOX & SVM_BOX & GMM_BOX --> THR
```

### 5.1 Option A — Autoencoder (AE)

**Architecture:**

```mermaid
flowchart LR
    IN(["e ∈ ℝ¹⁹²\nECAPA embedding"])

    subgraph ENC["Encoder"]
        direction TB
        E1["FC 192 → 128 + ReLU"]
        E2["FC 128 → 64 + ReLU"]
        E3["FC 64 → 32  bottleneck"]
        E1 --> E2 --> E3
    end

    subgraph DEC["Decoder"]
        direction TB
        D1["FC 32 → 64 + ReLU"]
        D2["FC 64 → 128 + ReLU"]
        D3["FC 128 → 192  reconstruction ê"]
        D1 --> D2 --> D3
    end

    SCORE(["Anomaly Score\nMSE e, ê"])

    IN --> ENC --> DEC --> SCORE
```

**Training protocol (per infant):**

- Trained exclusively on that infant’s own baseline session embeddings
- Optimizer: **AdamW**, lr = 1e-3, weight_decay = 1e-3
- Loss: Mean Squared Error (MSE)
- Epochs: until convergence on validation split of baseline embeddings
- Threshold θ: set at 95th or 99th percentile of reconstruction errors on training data

```python
optimizer = torch.optim.AdamW(
    autoencoder.parameters(),
    lr=1e-3,
    weight_decay=1e-3   # tune between 1e-4 and 1e-2 per infant
)
```

**Why AdamW over Adam:** Each infant’s autoencoder is trained on a tiny dataset (10–50 embeddings). AdamW’s decoupled weight decay applies L2 regularization independently of the adaptive learning rate per parameter, preventing memorization of the small training set. In standard Adam, weight decay gets absorbed into the gradient scaling and becomes effectively weaker on high-gradient parameters — exactly where you need regularization most.

**Inference:**

- New embedding e_new passed through trained encoder + decoder
- Anomaly score = MSE(e_new, ê_new)
- Flag if score > θ

### 5.2 Option B — One-Class SVM (OC-SVM)

**Configuration:**

| Parameter | Value | Rationale |
| --- | --- | --- |
| Kernel | RBF (Radial Basis Function) | Handles non-linear boundaries in 192-dim space |
| ν (nu) | 0.05–0.1 | Controls fraction of training points treated as outliers |
| γ (gamma) | ‘scale’ (1 / n_features × var) | Auto-scales to embedding variance |
| Input | 192-dim ECAPA embeddings | Operates in full embedding space |

**Training protocol (per infant):**

- Trained on that infant’s baseline session embeddings only
- Learns a hypersphere / boundary enclosing the normal distribution
- Points outside the boundary → anomalous

**Inference:**

- decision_function(e_new) → signed distance from boundary
- Negative value → outside boundary → anomalous
- |distance| → anomaly score magnitude

### 5.3 Option C — Gaussian Mixture Model (GMM)

**Motivation:** Infants exhibit multiple acoustically distinct cry modes even when healthy — e.g., calm crying vs. intense crying. A unimodal model (OC-SVM) may flag intense-but-healthy cries as anomalous. GMM explicitly models a multimodal normal distribution, making it the most expressive of the three options for capturing the true shape of an infant’s cry distribution.

**Configuration:**

| Parameter | Value | Rationale |
| --- | --- | --- |
| Components K | 2–5 (tuned per infant) | Captures distinct normal cry modes |
| Fitting algorithm | Expectation-Maximization (EM) | Standard for GMM fitting |
| Input | 192-dim ECAPA embeddings | Operates in full embedding space |
| Anomaly score | −log p(e | GMM) | Negative log-likelihood under fitted mixture |

**Training protocol (per infant):**

- Fit on that infant’s baseline session embeddings only
- K selected by BIC (Bayesian Information Criterion) on held-out baseline clips
- Threshold: set at 95th percentile of −log p scores on training data

**Inference:**

- Compute −log p(e_new | GMM) using fitted mixture parameters
- High negative log-likelihood → embedding falls outside all learned modes → anomalous

### 5.4 Comparison: AE vs OC-SVM vs GMM

| Criterion | Autoencoder | One-Class SVM | GMM |
| --- | --- | --- | --- |
| Data required | More (≥ 20–50 samples) | Less (≥ 10–20 samples) | Moderate (≥ 15–30 samples) |
| Interpretability | Reconstruction visualization | Decision boundary geometry | Mixture component visualization |
| Multimodal distribution | Limited (single reconstruction target) | Limited (single boundary) | Explicit — designed for this |
| Online update | Fine-tune decoder incrementally with AdamW | Re-fit on updated set | Re-fit EM on updated set |
| Sensitivity tuning | Reconstruction threshold θ | ν parameter | K components + likelihood threshold |
| Preferred when | Sufficient baseline data; complex distribution | Limited baseline data | Multiple distinct normal cry modes |
| Anomaly score | MSE(e, ê) | Distance from boundary | −log p(e | GMM) |
| Primary candidate | ✓ (DCASE-aligned; online-update-friendly) | Baseline | If bimodal normal distribution observed |

**The autoencoder is the primary candidate** because reconstruction error is interpretable, scales naturally to online updating, and aligns with the DCASE industrial anomaly detection literature where it is the established baseline.

**All three operate on ECAPA embeddings, not raw audio. They are not alternatives to ECAPA — they are the layer above it.**

---

## 6. Stage 3 — Gated Continual Updating

**Problem:** Infant cries naturally change over time as the infant develops. A static baseline built from birth-session data will become stale and generate excessive false positives. But naive online updating is dangerous: if the infant is ill and all cries during the illness episode are absorbed into the baseline, the anomalous period becomes “normal” and the alert is permanently silenced.

**Key design insight:** The gate must distinguish *developmental drift* from *illness-related change*. Using the anomaly score alone fails here — a gradual illness would produce scores just above the update threshold, allowing it to contaminate the baseline incrementally. Instead, the gate checks the backbone’s confidence that the cry is low-distress, which is a different signal from the anomaly detector’s score.

**Gating mechanism:**

```mermaid
flowchart TD
    NEW(["New cry embedding  $$\text{ }e_{new}\text{ }$$"])
    QUERY["Query backbone
    confidence that$$\text{ }e_{new}\text{ }$$ is low-distress
    not the anomaly score"]
    GATE{"$$\text{confidence} > θ_{gate}$$?"}

    subgraph ACC["Accept Path — developmental maturation"]
        direction TB
        A1["Add $$\text{ }e_{new}\text{ }$$ to infant profile"]
        A2["Incremental retrain or replay-buffer update
        of anomaly model"]
        A3["Recalibrate $$\text{ }θ_{alert}\text{ }$$ from updated distribution"]
        A1 --> A2 --> A3
    end

    subgraph REJ["Reject Path — illness or high distress"]
        direction TB
        R1["Do NOT update baseline
        illness-related embeddings structurally excluded"]
        R2["Log  timestamp + anomaly score
        to deviation timeline"]
        R1 --> R2
    end

    NEW --> QUERY --> GATE
    GATE -->|"Yes — low-distress"| ACC
    GATE -->|"No — high-distress or uncertain"| REJ
```

**Why distress confidence, not anomaly score:**

The backbone’s distress confidence and the anomaly detector’s score are complementary signals. A cry can be:
- Low-distress + low anomaly score → normal maturation → ACCEPT
- Low-distress + high anomaly score → sudden acoustic change without distress → flag and REJECT
- High-distress + any anomaly score → illness or extreme state → always REJECT from update

Using only the anomaly score would let gradual illness (rising but below θ_update) contaminate the baseline. The distress confidence check is a harder structural gate.

**Threshold hierarchy:**

```mermaid
flowchart LR
    GATE_SIG["Backbone distress confidence
    signal from Stage 1"]
    ANOM_SIG["Anomaly reconstruction error
    signal from Stage 2"]

    subgraph T1["$$θ_{gate}$$"]
        G["Controls what enters the baseline
        tuned by grid search on simulated streams"]
    end

    subgraph T2["$$θ_{alert}$$"]
        A["Controls what triggers caregiver alert
        set at 95th–99th percentile of baseline errors"]
    end

    GATE_SIG --> T1
    ANOM_SIG --> T2
    T1 -. "independent signals" .- T2
```

**Calibration:** θ_gate is tuned via grid search on simulated longitudinal streams with known illness injection points, selecting the value that maximizes F1 of correct update exclusion — i.e., correctly rejecting illness-related cries while accepting genuine developmental drift.

**Adapted from:** pyCLAD continual anomaly detection framework (Faber et al., 2024) — selective memory replay concept.

---

## 7. Stage 4 — Longitudinal Deviation Tracking

**Output format:** A per-infant time-series of anomaly scores aggregated across sessions.

```
Infant ID: INF_007
─────────────────────────────────────────────────────────────
Session  │ Date    │ Clip Score │ 24h Rolling Mean │ Status
─────────────────────────────────────────────────────────────
  1      │ Day 0   │  0.12      │  —               │ Baseline
  2      │ Day 3   │  0.18      │  0.15            │ Normal
  3      │ Day 6   │  0.21      │  0.17            │ Normal
  4      │ Day 9   │  0.34      │  0.24            │ Elevated (window 1)
  5      │ Day 12  │  0.58      │  0.41            │ Elevated (window 2)
  6      │ Day 15  │  0.63      │  0.52            │ ⚠ ALERT — window 3
─────────────────────────────────────────────────────────────
Alert fires after M=3 consecutive windows above θ_alert
```

**Two-level alert logic:**

The system deliberately requires both temporal persistence and rolling aggregation before firing an alert. A single high-deviation score — from a noisy recording, an unusually intense tantrum, or a one-off environmental artifact — does not trigger an alert.

```mermaid
flowchart TD
    SCORE(["Anomaly score $$\text{ }s_t\text{ }$$
    from Stage 2 per recording"])

    L1{"$$s_t > θ_{clip}$$?"}
    L1Y["Soft flag — elevated clip"]
    L1N["Normal clip"]

    ROLL["24–48 h rolling mean
    $$\text{ }\mu_t\text{ }$$ = mean of recent scores"]

    L3{"$$\mu_t > θ_{alert}$$ for M = 3 consecutive rolling windows?"}

    ALERT(["CAREGIVER ALERT
    Sustained deviation from personal baseline"])
    CONT["Continue monitoring
    Update deviation timeline"]

    SCORE --> L1
    L1 -->|"Yes"| L1Y --> ROLL
    L1 -->|"No"| L1N --> ROLL
    ROLL --> L3
    L3 -->|"Yes"| ALERT
    L3 -->|"No"| CONT
    CONT -->|"Next recording"| SCORE
```

1. **Per-clip scoring:** Each new embedding scored by the anomaly model → scalar s_t
2. **Rolling window aggregation:** Mean of s_t over N = 24–48 hours → rolling mean μ_t
3. **Persistence check:** Alert fires only if μ_t > θ_alert for M = 3 consecutive windows (i.e., approximately 3 consecutive days showing sustained elevation)

**Why these specific parameters:**

- N = 24–48 hours: long enough to smooth single noisy events; short enough to detect multi-day trends within a clinically relevant window
- M = 3 consecutive windows: prevents transient illnesses (e.g., a one-day fever) from triggering alerts; targets sustained trends more consistent with developing conditions

**Evaluation methodology:**

Because no dataset provides continuous per-infant cry data alongside confirmed health status, evaluation uses **injected distribution shifts** as proxy anomalies:
- Perturbation: librosa `pitch_shift` applied at a known time step to simulate acoustic change
- Known onset time and magnitude allow computation of detection latency and false positive rate
- Evaluation metrics: detection latency (sessions from injection to alert), FPR under normal variation, sensitivity to injected shifts

**Important:** ICLAS never claims a diagnosis. The alert signal means: *“this infant’s cry acoustics have deviated from their personal baseline — a caregiver should assess the infant.”*

---

## 8. Training Datasets and Their Roles

### 8.1 Dataset Overview

| Dataset | Infants | Labels | Sessions | Used For |
| --- | --- | --- | --- | --- |
| CryCeleb2023 | 786 (200 with 2 sessions) | Infant ID + session (birth/discharge) | Birth, Discharge | Stage 1 fine-tuning (586 infants); Stage 2 training + CADS MANOVA (200 paired infants) |
| Baby Chillanto | ~370 recordings | Cry type (pain, hunger, etc.) — NO infant ID | Single | Stage 1 fine-tuning (cry audio diversity); preprocessing testing |
| Donate-a-Cry Corpus | ~500 recordings | App UUID (not infant identity) | Variable | Stage 1 fine-tuning (augmentation); cross-dataset robustness testing |

### 8.2 Why CryCeleb2023 Is the Primary Dataset

CryCeleb2023 is the only dataset with:
- Verified infant identity labels (not cry-type labels)
- Multiple sessions per infant (birth + discharge)
- Sufficient scale (200 infants with paired sessions)

These properties are required for both building per-infant anomaly models and for the CADS MANOVA study (which tests whether infants are statistically separable in embedding space).

### 8.3 Dataset × Stage Mapping

```mermaid
flowchart TD
    subgraph FT["ECAPA Fine-Tuning Corpus — no overlap with evaluation set"]
        direction TB
        CC586["CryCeleb2023<br/>586 single-session infants"]
        BC["Baby Chillanto<br/>~370 recordings"]
        DC["Donate-a-Cry Corpus<br/>~500 recordings"]
    end

    ECAPA(["ECAPA-TDNN<br/>Stage 1 backbone<br/>contrastive fine-tuning"])

    subgraph HELD["CryCeleb2023 — 200 paired infants — HELD OUT from all fine-tuning"]
        direction TB
        BIRTH["Birth session embeddings"]
        DISC["Discharge session embeddings"]
        BOTH["Both sessions"]
    end

    S2(["Stage 2<br/>Per-infant anomaly model<br/>trained on birth session"])
    S4(["Stage 4<br/>Longitudinal tracking<br/>first post-baseline data point"])
    CADS(["CADS<br/>MANOVA validation<br/>personalization assumption"])

    CC586 & BC & DC --> ECAPA
    BIRTH --> S2
    DISC --> S4
    BOTH --> CADS
```

---

## 9. What Is Trained vs. What Is Pretrained

```mermaid
flowchart TD
    subgraph PRE["Initialized from Pretrained — Partially Fine-Tuned"]
        direction TB
        P1["ECAPA-TDNN backbone"]
        P2["Init: speechbrain/spkrec-ecapa-voxceleb<br/>VoxCeleb1 + VoxCeleb2"]
        P3["Fine-tuned on CryCeleb2023 (586 single-session)<br/>+ Baby Chillanto + Donate-a-Cry"]
        P4["Loss: Contrastive — NT-Xent or GE2E<br/>same-infant recordings = positives"]
        P5["Optimizer: AdamW  lr=1e-5  weight_decay=1e-4"]
        P6["Lower blocks: FROZEN<br/>Upper block + pooling + FC: UPDATED"]
        P7(["Role: Domain-adapted feature extractor<br/>maps infant cries to ℝ¹⁹²"])
        P1 --> P2 --> P3 --> P4 --> P5 --> P6 --> P7
    end

    subgraph PER["Trained Per Infant — by ICLAS at deployment time"]
        direction TB
        Q1["Anomaly model: Autoencoder (primary) / OC-SVM / GMM"]
        Q2["Trained on: that infant's own baseline ECAPA embeddings only"]
        Q3["Training data: CryCeleb2023 — 200 paired infants, birth session<br/>HELD OUT from ECAPA fine-tuning"]
        Q4["AE: AdamW  lr=1e-3  weight_decay=1e-3<br/>OC-SVM: convex QP  ·  GMM: EM algorithm"]
        Q5["Weights updated via Stage 3 distress-confidence gating"]
        Q6(["Role: Personalized normality model<br/>defines 'normal' for this specific infant"])
        Q1 --> Q2 --> Q3 --> Q4 --> Q5 --> Q6
    end
```

### 9.1 Why Partial Fine-Tuning Rather Than Full Fine-Tuning or Freezing

| Option | Problem | Decision |
| --- | --- | --- |
| Fully freeze ECAPA | VoxCeleb adult speech geometry may not optimally represent infant cry variation | Rejected |
| Fully fine-tune ECAPA | 6.5 hours of data vs. 2000 hours VoxCeleb; catastrophic forgetting risk | Rejected |
| Partial fine-tune (chosen) | Freeze low-level acoustic layers; adapt upper identity-encoding layers to infant domain | Adopted |
| Train from scratch | Completely insufficient data for speaker verification training | Rejected |

---

## 10. Design Decisions and Justifications

| Decision | Rationale |
| --- | --- |
| ECAPA-TDNN as backbone | Speaker-identity geometry in embedding space is exactly what’s needed for detecting intra-infant acoustic drift |
| Contrastive fine-tuning (NT-Xent / GE2E) | Directly optimizes the embedding space to separate infant identities — the right objective for a personalization system |
| Fine-tune on all three datasets | CryCeleb (identity labels) + Chillanto + Donate-a-Cry increases acoustic diversity; no overlap with evaluation set |
| 192-dim embeddings | Compact enough for per-infant online training; rich enough to discriminate identity |
| Three Stage 2 candidates (AE, OC-SVM, GMM) | Each suited to different data regimes; AE is primary (DCASE-aligned, online-update-friendly); GMM handles multimodal normal distributions |
| One-class (not two-class) anomaly detection | At deployment, we have only the infant’s own cry data — no “pathological cry” examples to train against |
| Distress-confidence gate (not anomaly score gate) | Anomaly score alone fails for gradual illness; distress confidence structurally excludes high-distress cries from contaminating the baseline |
| N=24–48h rolling window, M=3 consecutive windows | Eliminates single-event false positives; targets sustained multi-day trends clinically consistent with developing conditions |
| Session averaging before MANOVA | Satisfies independence assumption; each infant contributes one vector per session |
| Non-diagnostic framing | Ethical requirement — ICLAS cannot make clinical claims; it alerts caregivers who then seek professional assessment |
| CryCeleb2023 (200 paired infants) as evaluation set | Only dataset with verified infant identity + multiple sessions per infant; strict holdout from fine-tuning prevents leakage |

---

## Architecture Summary — One-Line per Stage

```mermaid
flowchart LR
    S0["Stage 0\nPreprocessing\nRaw .wav\n→ T×80 log Mel"]
    S1["Stage 1\nECAPA-TDNN\nT×80\n→ 192-dim embedding\ncontrastive fine-tuned"]
    S2["Stage 2\nAnomaly Model\n192-dim → score\nAE / OC-SVM / GMM\nper infant"]
    S3["Stage 3\nGated Update\ndistress confidence\naccept or reject\nbaseline update"]
    S4["Stage 4\nLongitudinal Tracking\n24–48h rolling window\nM=3 persistence\n→ alert signal"]

    S0 --> S1 --> S2 --> S3 --> S4
```

---

*ICLAS — Infant Cry Longitudinal Analysis SystemPlaksha University | Lakshya Gupta | April 2026*