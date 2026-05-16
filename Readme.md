# **Infant Cry Longitudinal Analysis System (ICLAS)**
Contributors: Lakshya Gupta, Aditya Tomar, Apurv Bhushan

## **Problem Statement**

Early detection of infant health issues remains challenging outside clinical environments. While caregivers rely primarily on visible symptoms and subjective interpretation of crying, subtle physiological or neurological changes may manifest first as **small but persistent deviations in an infant’s crying patterns**. Existing baby monitoring systems and mobile applications focus mainly on *instantaneous cry classification* (e.g., hunger, discomfort), offering limited insight into **long-term behavioral changes** that could indicate emerging medical concerns. There is currently a lack of scalable, passive, and personalized systems that continuously monitor infant crying over time to identify atypical patterns that may warrant early medical attention.

---

## **Proposed Solution**

We propose a machine learning–based infant cry monitoring system that focuses on **personalized baseline modeling and longitudinal deviation detection** rather than single-instance cry classification. Using audio captured passively via microphones integrated into smart home baby monitoring devices (e.g., baby cameras), the system learns an individual infant’s normal crying characteristics over an initial observation period.

Key elements of the proposed system include:

- **Personalized Baseline Learning:**
    
    The system models each infant’s typical crying patterns using acoustic features such as pitch, intensity, spectral characteristics, temporal structure, and frequency of crying episodes.
    
- **Longitudinal Monitoring:**
    
    Cry data is analyzed over extended periods (days to weeks) to capture trends rather than isolated events.
    
- **Deviation and Anomaly Detection:**
    
    Machine learning models detect statistically significant deviations from the established baseline, including changes in cry duration, pitch variability, intensity, or temporal rhythm.
    
- **Early Risk Signaling (Non-Diagnostic):**
    
    When sustained or unusual deviations are detected, the system flags these patterns as *potential indicators of atypical distress or developmental change*, prompting caregivers to seek further observation or professional evaluation.
    

The system is explicitly designed to function as a **decision-support and early-warning tool**, not as a diagnostic system, and can operate on-device or in privacy-preserving environments.

---

## **Original Aspects of the Approach**

1. **Personalized Baseline Modeling**
    
    Unlike existing cry classification systems that rely on population-level labels, this approach emphasizes learning a **baby-specific baseline**, allowing the system to adapt to natural individual variability in crying behavior.
    
2. **Deviation-Focused Analysis Instead of Cry Labeling**
    
    The system prioritizes detecting *changes over time* rather than assigning predefined cry categories, making it more suitable for identifying subtle and gradual shifts in behavior.
    
3. **Longitudinal, Passive Monitoring in Real-World Environments**
    
    The proposed solution operates continuously in natural home settings using existing baby monitoring hardware, addressing a gap between controlled clinical research and real-world deployment.
    
4. **Early Risk Flagging Without Medical Overclaiming**
    
    By framing outputs as alerts for atypical patterns rather than diagnoses, the system aligns with ethical constraints while still providing meaningful early signals.
    
5. **Scalable and Extensible Framework**
    
    The architecture allows future integration of additional non-invasive signals (e.g., movement or sleep patterns) to enhance robustness without altering the core baseline-deviation paradigm.
    

---

## **System Architecture Overview**

**Detailed ICLAS Architecture**: [ICLAS — System Architecture.md](ICLAS%20—%20System%20Architecture.md)

ICLAS monitors how an **individual infant’s cry evolves over time** and flags cries that deviate significantly from that infant’s own established acoustic pattern. It is **non-diagnostic** — it surfaces early-warning signals for caregiver attention, not clinical conclusions.

### **Full Pipeline Diagram**

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        RAW INPUT LAYER                                  │
│                                                                         │
│   Raw cry audio (.wav)  ──►  16kHz mono PCM waveform                    │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    STAGE 0 — PREPROCESSING                              │
│                                                                         │
│  Resample → Mono → Amplitude normalize                                  │
│  → STFT (25ms window, 10ms hop)                                         │
│  → 80-dim log Mel filterbank features  [T × 80]                         │
│  → Segment into 3-second windows (1-second stride)                      │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │
                                     │  [T × 80] Mel spectrogram windows
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│           STAGE 1 — FEATURE EXTRACTION  (ECAPA-TDNN)                    │
│                                                                         │
│   ┌─────────────────────────────────────────────────────────────┐       │
│   │  INIT: speechbrain/spkrec-ecapa-voxceleb (VoxCeleb1+2)      │       │
│   │  FINE-TUNED on: CryCeleb2023 (586 single-session infants)   │       │
│   │                 + Baby Chillanto + Donate-a-Cry             │       │
│   │  LOSS: Contrastive — NT-Xent (SimCLR) or GE2E               │       │
│   │        same-infant recordings = positives                   │       │
│   │  OPTIMIZER: AdamW  lr=1e-5,  weight_decay=1e-4              │       │
│   │  LAYERS: Lower SE-Res2Blocks FROZEN; upper layers + pooling │       │
│   │          + FC head fine-tuned (partial fine-tuning)         │       │
│   │                                                             │       │
│   │  Conv1D input layer          [FROZEN]                       │       │
│   │       ↓                                                     │       │
│   │  SE-Res2Block 1              [FROZEN]                       │       │
│   │       ↓                                                     │       │
│   │  SE-Res2Block 2              [FROZEN]                       │       │
│   │       ↓                                                     │       │
│   │  SE-Res2Block 3              [FINE-TUNED]                   │       │
│   │       ↓                                                     │       │
│   │  Multi-Scale Feature Aggregation  [FINE-TUNED]              │       │
│   │       ↓                                                     │       │
│   │  Attentive Statistics Pooling     [FINE-TUNED]              │       │
│   │       ↓                                                     │       │
│   │  FC + BatchNorm → 192-dimensional embedding  [FINE-TUNED]   │       │
│   └─────────────────────────────────────────────────────────────┘       │
│                                                                         │
│   Output: e ∈ ℝ¹⁹²  per 3-second window                                 │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │
                                     │  192-dim embedding vectors
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│           SESSION AVERAGING (Independence preparation)                  │
│                                                                         │
│   e_ik = (1/N_ik) × Σⱼ e_ijk                                            │
│   → One 192-dim mean embedding per infant per session                   │
└──────────────┬──────────────────────────────────────┬───────────────────┘
               │                                      │
        FIRST N sessions                        Subsequent sessions
        (Baseline building)                     (Inference mode)
               │                                      │
               ▼                                      ▼
┌──────────────────────────┐              ┌───────────────────────────────┐
│  STAGE 2 — PERSONALIZED  │              │  STAGE 2 — INFERENCE          │
│  ANOMALY MODEL TRAINING  │              │                               │
│                          │              │  New embedding e_new          │
│  Per-infant, trained on  │              │  passed into infant’s trained │
│  infant’s OWN baseline   │              │  anomaly model                │
│  embeddings only         │              │       ↓                       │
│                          │              │  Reconstruction error (AE) OR │
│  Option A: Autoencoder   │              │  Distance to boundary (OC-SVM)│
│    Encoder: 192→64→32    │              │  Neg. log-likelihood (GMM)    │
│    Decoder: 32→64→192    │              │       ↓                       │
│    Loss: MSE             │              │  Anomaly Score s ∈ [0, ∞)     │
│    Optim: AdamW          │              └───────────────┬───────────────┘
│    lr=1e-3, wd=1e-3      │                              │
│                          │                              │
│  Option B: One-Class SVM │                              │
│    Kernel: RBF           │                              │
│    ν: soft boundary      │                              │
│    Input: 192-dim embed  │                              │
│                          │                              │
│  Option C: GMM           │                              │
│    K mixture components  │                              │
│    Score: -log p(e|GMM)  │                              │
│    Fit: EM algorithm     │                              │
└──────────────────────────┘                              │
               │                                          │
               │ Trained model                            │
               └──────────────────────────────────────────┘
                                     │
                              Anomaly score s
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│              STAGE 3 — GATED CONTINUAL UPDATING                         │
│                                                                         │
│   Gate condition: backbone distress confidence check (not anomaly score)│
│                                                                         │
│   IF backbone confidence(low-distress) > θ_gate:                        │
│      → Embedding is developmentally normal — ACCEPT                     │
│      → Add e_new into infant’s profile                                  │
│      → Retrain / fine-tune anomaly model (online update)                │
│      → Recalibrate θ_alert from updated distribution                    │
│                                                                         │
│   IF backbone confidence(low-distress) ≤ θ_gate:                        │
│      → High-distress or high-uncertainty cry — REJECT from update       │
│      → Do NOT contaminate baseline with illness-related embeddings      │
│      → Log (timestamp, score) to deviation timeline                     │
│      → Model remains unchanged                                          │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │
                              (s, timestamp)
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│              STAGE 4 — LONGITUDINAL DEVIATION TRACKING                  │
│                                                                         │
│   Time-series record: {(t₁, s₁), (t₂, s₂), ..., (tₙ, sₙ)}                │
│                                                                         │
│   Level 1 — Per-clip score:  s_t  > θ_clip  →  soft flag                │
│   Level 2 — Rolling mean:    mean(s over N=24–48h window)               │
│   Level 3 — Persistence:     M=3 consecutive windows above θ_alert      │
│                               → CAREGIVER ALERT TRIGGERED               │
│                                                                         │
│   Design intent: single noisy cries do NOT trigger alerts.              │
│   Only sustained multi-day elevation across all three levels fires.     │
│                                                                         │
│   Output: Per-infant deviation timeline + caregiver alert signal        │
└─────────────────────────────────────────────────────────────────────────┘
```

---

### **Stage 0: Preprocessing**

Raw `.wav` audio is resampled to 16 kHz mono, amplitude-normalized, and transformed into 80-dim log Mel filterbank features via STFT (25 ms window, 10 ms hop). The spectrogram is segmented into overlapping 3-second windows with a 1-second stride.

---

### **Stage 1: Universal Cry Representation (Offline Training)**

An **ECAPA-TDNN** backbone is initialized from `speechbrain/spkrec-ecapa-voxceleb` (pretrained on adult speech) and fine-tuned contrastively on infant cry datasets — CryCeleb2023 (586 single-session infants), Baby Chillanto, and Donate-a-Cry. The fine-tuning uses NT-Xent (SimCLR) or GE2E loss, treating same-infant recordings as positives. Lower SE-Res2Blocks are frozen to prevent catastrophic forgetting; upper layers, pooling, and the FC head are updated. Output is a **192-dimensional L2-normalized cry embedding** per audio window. This backbone is frozen after training and shared across all infants at deployment.

---

### **Stage 2: Personalized Baseline Adaptation (Online, Per-Infant)**

A lightweight **personal anomaly model** is trained exclusively on a single infant’s own baseline embeddings. Three architectures are evaluated:

- **Autoencoder (primary):** 192→64→32→64→192, trained with AdamW + MSE loss. Anomaly score = reconstruction error. Preferred for its interpretability and online-update compatibility.
- **One-Class SVM:** RBF kernel, learns a decision boundary around the baseline distribution. Best when baseline data is limited.
- **Gaussian Mixture Model:** K-component mixture fit via EM. Preferred when the infant shows multiple acoustically distinct healthy cry modes.

All three operate on ECAPA embeddings — they are not alternatives to the backbone, but the personalization layer above it.

---

### **Stage 3: Gated Continual Updating**

As the infant develops, the baseline must evolve. However, naive online updating risks absorbing illness-related cries and silencing future alerts. Updates are gated by the backbone’s **distress confidence score** (not the anomaly score): only low-distress embeddings are added to the baseline and used to retrain the anomaly model. High-distress or high-uncertainty cries are rejected from the update and logged to the deviation timeline. θ_gate is tuned via grid search on simulated longitudinal streams.

---

### **Stage 4: Longitudinal Deviation Detection**

Anomaly scores are tracked as a time series per infant. Alerts fire only after **three-level persistence**:

1. **Per-clip score** exceeds θ_clip (soft flag)
2. **24–48 h rolling mean** exceeds θ_alert
3. **M = 3 consecutive rolling windows** all exceed θ_alert → caregiver alert triggered

Single noisy recordings or one-day spikes do not trigger alerts. Only sustained multi-day elevation does.

---

### **Architecture Summary**

```
Stage 0 (Preprocessing)  :  Raw .wav  →  [T × 80] log Mel windows
Stage 1 (ECAPA-TDNN)     :  [T × 80]  →  192-dim embedding  [contrastive fine-tuned on infant cries]
Stage 2 (Anomaly Model)  :  192-dim   →  anomaly score  [AE primary / OC-SVM / GMM, trained per infant]
Stage 3 (Gated Update)   :  distress confidence check  →  accept (maturation) or reject (illness) from baseline
Stage 4 (Tracking)       :  rolling 24–48h window, M=3 persistence  →  alert signal + longitudinal timeline
```

---

## **Running the System**

### **Prerequisites**

- Python 3.9+
- CUDA-capable GPU (recommended; CPU supported but slow for backbone training)
- CryCeleb2023 dataset ([download link](https://huggingface.co/datasets/Ubenwa/CryCeleb2023))

### **Installation**

```bash
git clone https://github.com/la-dev05/ICLAS-Infant-Cry-Longitudinal-Analysis-System.git
cd ICLAS-Infant-Cry-Longitudinal-Analysis-System
pip install -r requirements.txt
```

Two dataset options are supported: **CryCeleb2023** (default) and the **OSF EnesBabyCries dataset** (Lockhart-Bouron et al.), which provides 4 longitudinal sessions per infant at 15 days, 1.5, 2.5, and 3.5 months post-birth.

### **Step 1 — Train the ECAPA-TDNN Backbone**

Fine-tunes the universal cry representation model. Use `--dataset osf` to train on the OSF bouts (24 infants, all sessions). The OSF infant split (train/val/test) is done automatically by infant ID.

```bash
# CryCeleb (default)
python train_backbone.py \
    --data_root "path/to/CryCeleb dataset (26k)/audio" \
    --epochs 50 --device cuda

# OSF EnesBabyCries
python train_backbone.py \
    --dataset osf \
    --osf_dir "OSF Dataset/audio_EnesBabyCries1A_bouts" \
    --epochs 50 --device cuda
```

### **Step 2 — Extract Cry Embeddings**

Runs the frozen backbone over all audio files and saves 192-dim embeddings as `.npz`.

```bash
python extract_embeddings.py \
    --checkpoint checkpoints/frozen_backbone.pt \
    --input_dir "path/to/audio" \
    --output_file embeddings/cry_embeddings.npz
```

### **Step 3 — Train the Distress Gate**

Trains a binary MLP classifier (cry vs. non-cry/distress) used to gate baseline updates in Stage 3.

```bash
python scripts/train_infant_gate.py \
    --backbone checkpoints/frozen_backbone.pt \
    --pos_embeddings embeddings/train_cry_embs.npz embeddings/dev_cry_embs.npz \
    --output checkpoints/gate/gate.pt \
    --device cuda
```

### **Step 4 — Train Per-Infant Autoencoders**

Builds a personalized anomaly model from each infant's **baseline session recordings**.

For OSF: session 1 (15-days post-birth) is the baseline by default. Sessions 2–4 are reserved for monitoring evaluation.

```bash
# CryCeleb
python scripts/train_autoencoder.py \
    --backbone checkpoints/frozen_backbone.pt \
    --data_dir "path/to/CryCeleb dataset (26k)/audio" \
    --splits train dev \
    --output_dir checkpoints/autoencoders \
    --epochs 50 --percentile 95 --device cuda

# OSF — session 1 (15 days) as baseline
python scripts/train_autoencoder.py \
    --dataset osf \
    --backbone checkpoints/frozen_backbone.pt \
    --osf_dir "OSF Dataset/audio_EnesBabyCries1A_bouts" \
    --osf_baseline_sessions 1 \
    --output_dir checkpoints/autoencoders_osf \
    --epochs 50 --min_samples 5 --percentile 95 --device cuda
```

### **Step 5 — Evaluate Anomaly Detection**

Measures per-infant anomaly detection performance (ROC/PR curves, AUC) using synthetic anomaly injection against monitoring-session recordings.

```bash
# CryCeleb
python scripts/evaluate_anomaly.py \
    --backbone checkpoints/frozen_backbone.pt \
    --autoencoder_dir checkpoints/autoencoders \
    --data_dir "path/to/CryCeleb dataset (26k)/audio" \
    --eval_split test \
    --output_dir evaluation/anomaly --device cuda

# OSF — evaluate against sessions 2, 3, 4
python scripts/evaluate_anomaly.py \
    --dataset osf \
    --backbone checkpoints/frozen_backbone.pt \
    --autoencoder_dir checkpoints/autoencoders_osf \
    --osf_dir "OSF Dataset/audio_EnesBabyCries1A_bouts" \
    --osf_eval_sessions 2 3 4 \
    --output_dir evaluation/anomaly_osf --device cuda
```

### **Step 6 — Evaluate End-to-End Continuous Monitoring**

Simulates full longitudinal deployment. For OSF, the evaluation uses the **real session structure** — no artificial splits. Session 1 builds the baseline; sessions 2, 3, 4 are the monitoring timeline. Per-session mean anomaly scores are printed alongside overall metrics.

```bash
# CryCeleb — fraction-based split
python scripts/evaluate_continuous.py \
    --backbone checkpoints/frozen_backbone.pt \
    --gate checkpoints/gate/gate.pt \
    --data_dir "path/to/CryCeleb dataset (26k)/audio" \
    --eval_split test \
    --initial_fraction 0.6 --gate_threshold 0.5 \
    --output_dir evaluation/continuous --device cuda

# OSF — natural session-based longitudinal evaluation
python scripts/evaluate_continuous.py \
    --dataset osf \
    --backbone checkpoints/frozen_backbone.pt \
    --gate checkpoints/gate/gate.pt \
    --osf_dir "OSF Dataset/audio_EnesBabyCries1A_bouts" \
    --osf_baseline_sessions 1 \
    --osf_monitor_sessions 2 3 4 \
    --gate_threshold 0.5 \
    --output_dir evaluation/continuous_osf --device cuda
```

---

## **Copyright**

© 2026 Lakshya Gupta. All rights reserved.
