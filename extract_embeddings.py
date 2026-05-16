#!/usr/bin/env python3
"""
ICLAS Stage 1 — Inference / Embedding Extraction

Load a frozen backbone and extract 192-d cry embeddings from WAV files.
This is what Stage 2 (personalized baseline) will consume.

Usage:
    python extract_embeddings.py --checkpoint PATH --input_dir DIR --output_file PATH
"""

import argparse
import json
from pathlib import Path

import torch
import numpy as np

from models.ecapa_tdnn import ECAPATDNN
from audio import load_audio, center_crop_or_pad, extract_fbank
from configs.config import ModelConfig


@torch.no_grad()
def extract_embeddings(
    model,
    wav_paths: list,
    sample_rate: int,
    clip_samples: int,
    feature_config: dict,
    device: str = "cuda",
    batch_size: int = 32,
) -> np.ndarray:
    """
    Extract embeddings for a list of WAV files.

    Returns:
        embeddings: (N, emb_dim) numpy array
    """
    model.eval()
    all_embs = []

    for i in range(0, len(wav_paths), batch_size):
        batch_paths = wav_paths[i : i + batch_size]
        fbanks = []

        for path in batch_paths:
            waveform = load_audio(str(path), target_sr=sample_rate)
            waveform = center_crop_or_pad(waveform, clip_samples)
            fbank = extract_fbank(
                waveform,
                sample_rate=sample_rate,
                n_mels=feature_config["n_fbank"],
                n_fft=feature_config["n_fft"],
                win_length=feature_config["win_length"],
                hop_length=feature_config["hop_length"],
            )
            fbanks.append(fbank)

        fbanks = torch.stack(fbanks, dim=0).to(device)
        embs = model(fbanks, normalize=True)
        all_embs.append(embs.cpu().numpy())

    return np.concatenate(all_embs, axis=0)


def main():
    parser = argparse.ArgumentParser(description="Extract cry embeddings")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to frozen_backbone.pt")
    parser.add_argument("--input_dir", type=str, required=True,
                        help="Directory of WAV files")
    parser.add_argument("--output_file", type=str, required=True,
                        help="Output .npz file for embeddings")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    # Load checkpoint
    print(f"Loading backbone from {args.checkpoint}...")
    ckpt = torch.load(args.checkpoint, map_location=args.device)

    model_cfg = ModelConfig(**ckpt["config"])
    model = ECAPATDNN(model_cfg).to(args.device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"  Model loaded ({model_cfg.emb_dim}-d embeddings)")

    feat_cfg = ckpt["feature_config"]
    sample_rate = feat_cfg["sample_rate"]
    clip_samples = sample_rate * 3  # 3 seconds

    # Find WAV files (strip trailing separator in case the shell passed one)
    input_dir = Path(args.input_dir.rstrip("/\\"))
    wav_files = sorted(input_dir.rglob("*.wav"))
    print(f"  Found {len(wav_files)} WAV files in {input_dir}")

    # Extract
    embeddings = extract_embeddings(
        model, wav_files, sample_rate, clip_samples,
        feat_cfg, args.device, args.batch_size,
    )
    print(f"  Extracted embeddings: {embeddings.shape}")

    # Save
    filenames = [str(f.relative_to(input_dir)) for f in wav_files]
    np.savez(
        args.output_file,
        embeddings=embeddings,
        filenames=np.array(filenames),
    )
    print(f"  Saved to {args.output_file}")


if __name__ == "__main__":
    main()
