# Supervised Fine-Tuning Stages (Stage 1, Stage 2a, Stage 2b Cold-Start)

All SFT stages share the same frozen Stage 0 object tokenizer (`t2d2k2048`), the same 4,098-token mask vocabulary (`<|mt_start|>`, `<|mt_0000|>`..`<|mt_4095|>`, `<|mt_end|>`), and keyed TFRecord image pools read via `tfd-utils>=1.3.0` (`docs/conventions.md`).

## Stage 1: Mid-Training (`jobs/sft/stage1.sh`)

- **Data mixture**: ~11.2M SA-1B dense grounded captions + ~106K COCO dense grounded captions (`jobs/data/build_dgc.py`) + ~969K general VQA samples from Honey-Data-1M (`jobs/data/build_honey.py`), 1 pass without oversampling. Evaluation benchmark images listed in `datalib/exclusions/` are excluded automatically.
- **Optimization**: Megatron-Bridge packed SFT (`modeling/sft.py`), max packed length 5,120 tokens, global batch 256 packs (~23K steps / ~30B packed tokens), lr `1e-5`, 500 warmup steps, cosine decay, vision encoder and projector frozen, mask-token embeddings norm-matched (`jobs/sft/add_mask_tokens.py`).
- **MoE (`35b-a3b`)**: Expert-specialized fine-tuning (ESFT) with lr `5e-5` and global batch 512 (~11K steps). On a single 8-GPU node, pass `--tp 1 --ep 8 --optimizer-cpu-offload --recompute` (and `--no-save-optim` to save weights only).
- **Output**: Hugging Face exports under `$OUT/checkpoints/iter_*/hf`. The Stage 1 checkpoint also serves directly as the **DGC Expert** for Stage 2b MOPD.

## Stage 2a: Joint SFT & Expert-SFT (`jobs/sft/stage2_joint.sh`)

Two runs branch from the Stage 1 checkpoint:
- **Joint SFT**: trains on the full ~3.4M multi-task mixture (262K RES x2, 207K GRES x4, 1M MRRS, 150K REGC, 411K crop-REGC, 200K VQA, 106K COCO DGC, 200K SA-1B DGC) to initialize the Stage 2b student.
- **Expert-SFT**: task-focused SFT from the same Stage 1 checkpoint that initializes RL for the **RES Expert** (`docs/rl.md`).

Paper dense hyperparameters: LoRA `r=256` / `alpha=512` on LM linear layers + trainable newly added mask-token vocabulary rows, vision encoder / projector / original vocabulary frozen, BF16, lr `2e-5`, warmup ratio `0.05`, global batch `64`, packed to ~8,192 tokens, 1 epoch.

```bash
STAGE1_MODEL="$OUT_DIR/stage1_4b/checkpoints/iter_23000/hf" \
TRAIN_DATA="$DATA_DIR/stage2_joint.jsonl" \
IMAGE_GLOBS="$DATA_DIR/images/*.tfrecord" \
OUT="$OUT_DIR/stage2a_joint_4b" SIZE=4b \
    bash jobs/sft/stage2_joint.sh --dry-run
```

This launcher runs packed Megatron-Bridge SFT (`modeling/sft.py`) directly on `tfd-utils` TFRecord image pools.

## Stage 2b: Cold-Start SFT (`jobs/sft/stage2_coldstart.sh`)

Fine-tunes the Stage-2a Joint SFT checkpoint on ~80K expert-generated responses (~20K from each of the 4 experts) prior to MOPD (`docs/mopd.md`).

Paper dense hyperparameters: LoRA `r=128` / `alpha=256`, lr `1e-5`, cosine schedule with warmup ratio `0.05`, global batch `64`, max length `12,288` without sequence packing, 1 epoch, only the final assistant response and `<|im_end|>` supervised. Merge LoRA weights into a full Hugging Face checkpoint before launching MOPD.

```bash
JOINT_MODEL="$OUT_DIR/stage2a_joint_4b/hf" \
TRAIN_DATA="$DATA_DIR/coldstart_80k.jsonl" \
IMAGE_GLOBS="$DATA_DIR/images/*.tfrecord" \
OUT="$OUT_DIR/stage2b_coldstart_4b" SIZE=4b \
    bash jobs/sft/stage2_coldstart.sh --dry-run
```
