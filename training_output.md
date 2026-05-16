> **Embeddings extracted on CryCeleb full dataset**
```PS
PS D:\Plaksha Stuff\Semester 4\MLPR\ICLAS-Infant-Cry-Longitudinal-Analysis-System> python extract_embeddings.py --checkpoint checkpoints/frozen_backbone.pt --input_dir '.\CryCeleb dataset (26k)\audio' --output_file embeddings/cry_embeddings.npz
Loading backbone from checkpoints/frozen_backbone.pt...
  Model loaded (192-d embeddings)
  Found 26093 WAV files in CryCeleb dataset (26k)\audio
  Extracted embeddings: (26093, 192)
  Saved to embeddings/cry_embeddings.np
```
## Trained Gate:
```PS
PS D:\Plaksha Stuff\Semester 4\MLPR\ICLAS-Infant-Cry-Longitudinal-Analysis-System> python scripts/train_infant_gate.py --backbone checkpoints/frozen_backbone.pt --pos_embeddings embeddings/cry_embeddings.npz --output checkpoints/gate/gate.pt --device cuda
Device: cuda

Loading backbone from checkpoints/frozen_backbone.pt...
  Loaded (192-d embeddings)
  Loaded 26093 positives from embeddings/cry_embeddings.npz
Total positives: 26093

Generating 5000 synthetic noise waveforms...
  Embedding noise through backbone...
  Noise embeddings: torch.Size([5000, 192])

Loading 4000 ICSD non-cry waveforms...
  Embedding ICSD through backbone...
  ICSD embeddings: torch.Size([4000, 192])

Total negatives: 9000
Positive/negative ratio: 1:0.3

Gate parameters: 14,465
Training for 30 epochs...

  Epoch   1/30 | Train loss: 0.2139 | Val loss: 0.0659 | Val AUC: 0.9943
  Epoch   5/30 | Train loss: 0.0115 | Val loss: 0.0072 | Val AUC: 0.9998
  Epoch  10/30 | Train loss: 0.0062 | Val loss: 0.0045 | Val AUC: 0.9998
  Epoch  15/30 | Train loss: 0.0047 | Val loss: 0.0039 | Val AUC: 0.9999
  Epoch  20/30 | Train loss: 0.0045 | Val loss: 0.0036 | Val AUC: 0.9999
  Epoch  25/30 | Train loss: 0.0040 | Val loss: 0.0033 | Val AUC: 0.9999
  Epoch  30/30 | Train loss: 0.0035 | Val loss: 0.0033 | Val AUC: 0.9999

  Best val AUC: 0.9999

Gate saved to checkpoints\gate\gate.pt
Best val AUC: 0.9999
```
## Train per-infant autoencoder:
```PS
PS D:\Plaksha Stuff\Semester 4\MLPR\ICLAS-Infant-Cry-Longitudinal-Analysis-System> python scripts/train_autoencoder.py --dataset osf --backbone checkpoints/frozen_backbone.pt --osf_dir "OSF Dataset/audio_EnesBabyCries1A_bouts" --osf_baseline_sessions 1 --output_dir checkpoints/autoencoders_osf --epochs 50 --min_samples 5 --percentile 95 --device cuda
Device: cuda

Loading backbone from checkpoints/frozen_backbone.pt...
  Loaded

Scanning OSF directory OSF Dataset/audio_EnesBabyCries1A_bouts (baseline sessions: [1])...
  Warning: 1 files had unparseable filenames (skipped)
  Found 17 infants (using session(s) [1] as baseline — sessions 2-4 reserved for monitoring)
  Eligible (>= 5 recordings): 17

Training autoencoders for 17 infants...

[   1/17] BR07 (13 recs) | train_loss=0.00201 | threshold=0.7366
[   2/17] BR15 (7 recs) | train_loss=0.00373 | threshold=0.9499
[   3/17] BS03 (9 recs) | train_loss=0.00286 | threshold=0.8926
[   4/17] CA12 (12 recs) | train_loss=0.00202 | threshold=0.7341
[   5/17] GL13 (11 recs) | train_loss=0.00291 | threshold=0.7881
[   6/17] KA02 (9 recs) | train_loss=0.00188 | threshold=0.6723
[   7/17] LC10 (9 recs) | train_loss=0.00155 | threshold=0.6101
[   8/17] LC26 (21 recs) | train_loss=0.00180 | threshold=0.6959
[   9/17] MR30 (16 recs) | train_loss=0.00357 | threshold=0.8883
[  10/17] PA08 (8 recs) | train_loss=0.00258 | threshold=0.8807
[  11/17] PA27 (7 recs) | train_loss=0.00208 | threshold=0.7471
[  12/17] PJ14 (10 recs) | train_loss=0.00296 | threshold=0.9955
[  13/17] RB01 (12 recs) | train_loss=0.00295 | threshold=0.8249
[  14/17] SA20 (10 recs) | train_loss=0.00302 | threshold=0.8772
[  15/17] SB23 (10 recs) | train_loss=0.00357 | threshold=0.8771
[  16/17] TA05 (11 recs) | train_loss=0.00333 | threshold=0.8206
[  17/17] TM04 (6 recs) | train_loss=0.00201 | threshold=0.7523

============================================================
Done in 131.0s
  Trained:          17
  Skipped existing: 0
  Failed:           0
  Models saved to:  checkpoints/autoencoders_osf
```
Anomaly Detection Output:
```PS
Found 17 trained infant models
  Warning: 1 files had unparseable filenames (skipped)
OSF eval sessions [2, 3, 4]: 24 infants
Infants with both a trained model and eval data: 17

Evaluating 17 infants...

      Infant  N_recs     AUC      AP      F1   Recall      FPR
--------------------------------------------------------------
        BR07      15   0.923   0.964   0.937    0.900    0.067
        BR15      18   0.908   0.960   0.818    0.720    0.111
        BS03       8   0.885   0.976   0.903    0.840    0.125
        CA12      35   0.902   0.927   0.797    0.980    0.686
        GL13      22   0.894   0.942   0.847    1.000    0.818
        KA02      15   0.925   0.978   0.935    1.000    0.467
        LC10      16   0.919   0.944   0.952    1.000    0.312
        LC26      29   0.956   0.971   0.916    0.980    0.276
        MR30      36   0.966   0.976   0.949    0.940    0.056
        PA08      11   0.771   0.926   0.880    0.880    0.545
        PA27       9   0.969   0.995   0.943    1.000    0.667
        PJ14      11   0.891   0.973   0.571    0.400    0.000
        RB01      38   0.899   0.925   0.842    0.960    0.421
        SA20      28   0.940   0.963   0.884    0.840    0.107
        SB23       9   0.931   0.987   0.931    0.940    0.444
        TA05      23   0.909   0.948   0.840    1.000    0.826
        TM04      27   0.807   0.881   0.875    0.980    0.481

==============================================================
Aggregate over 17 infants:
  Mean ROC AUC:  0.9055 ± 0.0495
  Mean AP:       0.9550 ± 0.0277
  Mean F1:       0.8719 ± 0.0887
Plots saved to evaluation\anomaly_osf/
Results saved to evaluation\anomaly_osf/anomaly_results.npy
```
## Continuous evaluation:
```PS
PS D:\Plaksha Stuff\Semester 4\MLPR\ICLAS-Infant-Cry-Longitudinal-Analysis-System> python scripts/evaluate_continuous.py --dataset osf --backbone checkpoints/frozen_backbone.pt --gate checkpoints/gate/gate.pt --osf_dir "OSF Dataset/audio_EnesBabyCries1A_bouts" --osf_baseline_sessions 1 --osf_monitor_sessions 2 3 4 --gate_threshold 0.5 --output_dir evaluation/continuous_osf --device cudaMLPR\ICLAS-Infant-Cry-Longitudinal-Analysis-System>
Device: cuda

Loading backbone from checkpoints/frozen_backbone.pt...
Loading gate from checkpoints/gate/gate.pt...

OSF mode — baseline: sessions [1] (15 days)
           monitor:  sessions [2, 3, 4] (1.5 months 2.5 months 3.5 months)
  Warning: 1 files had unparseable filenames (skipped)

Found 24 infants in OSF Dataset/audio_EnesBabyCries1A_bouts

Running OSF longitudinal pipeline for 24 infants...

        Infant  N_base  N_mon  Gate%     AUC      AP      F1
------------------------------------------------------------
          BM29  — skipped (too few recordings)
          BR07      13     15    67%   0.910   0.936   0.762
  Session 2 (1.5 months):   10 recordings,    5 passed gate, mean score=1.0065
  Session 3 (2.5 months):    5 recordings,    5 passed gate, mean score=1.0075
          BR15       7     18    67%   0.950   0.942   0.857
  Session 2 (1.5 months):    6 recordings,    3 passed gate, mean score=0.9390
  Session 3 (2.5 months):   12 recordings,    9 passed gate, mean score=0.9721
          BS03       9      8    75%   0.604   0.769   0.762
  Session 3 (2.5 months):    6 recordings,    4 passed gate, mean score=1.0426
  Session 4 (3.5 months):    2 recordings,    2 passed gate, mean score=1.0730
          CA12      12     35    86%   0.833   0.674   0.514
  Session 2 (1.5 months):   17 recordings,   14 passed gate, mean score=0.9442
  Session 3 (2.5 months):   10 recordings,    8 passed gate, mean score=0.9478
  Session 4 (3.5 months):    8 recordings,    8 passed gate, mean score=0.9579
          GL13      11     22    50%   0.818   0.843   0.714
  Session 2 (1.5 months):    4 recordings,    3 passed gate, mean score=1.0045
  Session 3 (2.5 months):   11 recordings,    4 passed gate, mean score=1.1064
  Session 4 (3.5 months):    7 recordings,    4 passed gate, mean score=0.9919
          HA22  — skipped (too few recordings)
          KA02  — skipped (too few recordings)
          LC10       9     16    56%   0.922   0.906   0.909
  Session 2 (1.5 months):   11 recordings,    7 passed gate, mean score=0.9853
  Session 3 (2.5 months):    5 recordings,    2 passed gate, mean score=1.0710
          LC26      21     29    83%   0.900   0.774   0.696
  Session 2 (1.5 months):   15 recordings,   12 passed gate, mean score=0.9420
  Session 3 (2.5 months):   14 recordings,   12 passed gate, mean score=0.9618
          ML21  — skipped (too few recordings)
          MR30      16     36    78%   0.889   0.815   0.571
  Session 2 (1.5 months):   18 recordings,   15 passed gate, mean score=1.0123
  Session 3 (2.5 months):   18 recordings,   13 passed gate, mean score=1.0196
          PA08       8     11    55%   0.567   0.662   0.727
  Session 2 (1.5 months):    7 recordings,    4 passed gate, mean score=1.0050
  Session 3 (2.5 months):    4 recordings,    2 passed gate, mean score=1.1568
          PA27  — skipped (too few recordings)
          PB24  — skipped (too few recordings)
          PE18  — skipped (too few recordings)
          PJ14      10     11    82%   0.767   0.772   0.741
  Session 2 (1.5 months):    8 recordings,    6 passed gate, mean score=1.0314
  Session 3 (2.5 months):    3 recordings,    3 passed gate, mean score=1.0673
          RB01  — skipped (too few recordings)
          SA20      10     28    50%   0.929   0.914   0.783
  Session 2 (1.5 months):   13 recordings,    6 passed gate, mean score=1.0089
  Session 3 (2.5 months):    9 recordings,    6 passed gate, mean score=0.9757
  Session 4 (3.5 months):    6 recordings,    2 passed gate, mean score=1.0177
          SB23      10      9    56%   0.889   0.946   0.842
  Session 2 (1.5 months):    7 recordings,    4 passed gate, mean score=1.0235
  Session 3 (2.5 months):    2 recordings,    1 passed gate, mean score=1.0528
          TA05      11     23    61%   0.864   0.805   0.667
  Session 2 (1.5 months):    9 recordings,    7 passed gate, mean score=0.9745
  Session 3 (2.5 months):    8 recordings,    4 passed gate, mean score=1.0009
  Session 4 (3.5 months):    6 recordings,    3 passed gate, mean score=1.0139
          TL16  — skipped (too few recordings)
          TM04  — skipped (too few recordings)
          XM17  — skipped (too few recordings)

============================================================
Continuous monitoring summary (13 infants):
  Mean ROC AUC:  0.8340 ± 0.1165
  Mean AP:       0.8276 ± 0.0935
  Mean F1:       0.7342 ± 0.1047
Sample timelines saved to evaluation\continuous_osf/
Summary plot saved to evaluation\continuous_osf/continuous_summary.png
Results saved to evaluation\continuous_osf/continuous_results.npy
```