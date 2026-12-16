# Keep the Silences: Source Isolation for Selective Video-to-Audio Generation

Code for the ICASSP 2027 submission *Keep the Silences: Source Isolation for Selective
Video-to-Audio Generation* (Insung Lee\*, Haejun Yoo\*, Gwangwoong Park, Du-Seong Chang†,
Myoung-Wan Koo†, Sogang University).

- **Demo:** https://inseong00.github.io/keep-the-silences/ (served from the `main` branch of this repository)
- **Checkpoint:** https://huggingface.co/inseong00/keep-the-silences
- **Code:** this branch (`code`)

Text-conditioned V2A models can be told *which* sound to generate, but not to generate that
sound *alone*: asked for the footsteps in a forest, they also fill the silences between steps
with forest ambience. We fine-tune [Foley-Omni](https://github.com/NJU-Speech/Foley-Omni) on
human-curated single-source stems with a two-stage flow-matching recipe:

| Stage | Transport | Objective | Inference |
|---|---|---|---|
| 1 — separation | x<sub>mix</sub> → x<sub>single</sub> | ‖u<sub>θ</sub>(x<sub>mix</sub>, 0 \| v, c) + x<sub>single</sub>‖² | one forward pass, needs the mixture |
| 2 — generation | ε → x<sub>single</sub> | standard flow matching, stem as clean endpoint | 50-step UniPC, CFG 5 |

Both stages replace Foley-Omni's vanilla Synchformer features with SelVA's
text-conditioned Synchformer (TextSynch), so the timing signal is tied to the requested source.
We also propose **ΔdB<sub>act-inact</sub>**: the median frame level (peak-relative, 10 ms hop)
inside annotated activity intervals minus the median outside them.

## Results reported in the paper (Table 1, 82-track test split)

| Model | ΔdB<sub>act-inact</sub> ↑ | FD<sub>VGG</sub> ↓ | FD<sub>PANNs</sub> ↓ | KL<sub>PaSST</sub> ↓ | CLAP ↑ |
|---|---|---|---|---|---|
| Ground-truth stem | 37.7 | – | – | – | 17.74 |
| SelVA (pre-trained) | 0.4 | 11.33 | 51.64 | 2.94 | 20.01 |
| Foley-Omni (pre-trained) | 1.2 | 7.98 | 53.82 | 3.36 | 9.77 |
| Foley-Omni, Stage 2 only (text, 2k) | 13.1 | 2.93 | 34.81 | 2.45 | 15.00 |
| **Ours**: Stage 1 (2k) → Stage 2 (1k), text sync | **17.5** | 2.97 | 37.01 | 2.42 | 14.72 |

The released checkpoint is a retrain of the *Ours* recipe and produced the demo-page samples.

## Repository layout

This branch is an **overlay** on pinned upstream commits; `setup.sh` assembles a workspace.

```
setup.sh                    clone upstreams at pinned commits, copy overlay/, optionally download weights
envs/                       conda env recipes (two envs: their dependency pins conflict)
overlay/                    copied onto the Foley-Omni root
  infer/
    run_example.sh          one-command inference (runs both envs)
    extract_textsynch.py    step 1: text-conditioned sync features   [foley-avbench env]
    infer.py                step 2: generate the stem                 [foley-omni env]
  train/
    configs/stage1_sep.yaml Stage 1 (separation)
    configs/stage2_gen.yaml Stage 2 (generation, initialised from Stage 1 EMA)
    train.py                FSDP trainer (both stages; task chosen by task.sep_prob)
    prepare_data.py         offline features: VAE latents, umT5 text, CLIP, Synchformer
    extract_selva_sync.py   per-track TextSynch features for training data
    synthesize_ema.py       post-hoc EMA synthesis (Karras et al., 2024)
    batch_eval.py           test-set generation from precomputed features
    build_gt_cache.py, evaluate_avbench.py, avbench_compat.py   av-benchmark metrics
    delta_db.py             ΔdB_act-inact (paper Eq. 3)
```

| Upstream | Commit | Role |
|---|---|---|
| [NJU-Speech/Foley-Omni](https://github.com/NJU-Speech/Foley-Omni) | `8a1e05b` | backbone, VAE, feature extractors |
| [jnwnlee/selva](https://github.com/jnwnlee/selva) | `d7d40a9` | TextSynch (text-conditioned Synchformer) |
| [hkchengrex/av-benchmark](https://github.com/hkchengrex/av-benchmark) | `f351b9a` | FD / KL / CLAP metrics |

## Setup

```bash
git clone -b code https://github.com/inseong00/keep-the-silences.git
cd keep-the-silences
bash setup.sh ../kts-workspace --download     # upstreams + overlay + base assets + our checkpoint
bash envs/setup_foley_omni_env.sh ../kts-workspace
bash envs/setup_avbench_env.sh   ../kts-workspace
```

| env | used for |
|---|---|
| `foley-omni` (py3.10, torch 2.6 cu124, flash-attn 2.7.4) | training, feature extraction, generation |
| `foley-avbench` (py3.10, torch 2.6, `transformers==4.51.3`) | TextSynch features, av-benchmark metrics |

`--download` fetches the Foley-Omni base assets (`CocoBro/Foley-Omni`), SelVA's TextSynch
weights (`jnwnlee/SelVA`, `weights/video_enc_sup_5.pth`) and our checkpoint
(`keep-the-silences-stage2-text.safetensors`, 11 GB, bf16) into `Foley-Omni/ckpts/keep-the-silences/`.

## Inference

From `kts-workspace/Foley-Omni`:

```bash
bash infer/run_example.sh path/to/video.mp4 "Golf swing and impact" outputs/infer
# -> outputs/infer/video.wav  (16 kHz mono, ≤10 s)  and  outputs/infer/video.mp4 (muxed)
```

The prompt describes the **target source**, not the whole scene. Videos are read from t = 0 for at
most 10 s. Step 1 must use the same video and prompt as step 2, because TextSynch features depend on
the text. The checkpoint was trained with text-conditioned sync features (`sync_feature: selva_sync`).
Feeding it vanilla Synchformer features runs without error but gives wrong outputs.

Options of `infer/infer.py`: `--seed`, `--sample_steps` (50), `--guidance_scale` (5.0),
`--negative_prompt`, `--checkpoint` (`.safetensors` or `.pth`).

## Training on your own stems

The curated dataset is not released. To train on your own data, prepare a JSONL with one line per stem:

```json
{"id": "clip0001_stem_01", "video": "/abs/clip0001.mp4", "single_audio": "/abs/clip0001_stem_01.wav",
 "group_id": "clip0001", "split": "train", "prompt": "[AUDIO_CAPTION]Dog barking[END_AUDIO_CAPTION]"}
```

`mixed_audio` defaults to the video's own audio track. Stems of the same clip share a `group_id`.

```bash
# features (foley-omni env), then per-track TextSynch (foley-avbench env)
python train/prepare_data.py --manifest raw.jsonl --out_dir data/stems --gpu_ids 0,1,2,3,4,5,6,7
for i in 0 1 2 3 4 5 6 7; do CUDA_VISIBLE_DEVICES=$i $AVBENCH_PYTHON train/extract_selva_sync.py \
  --raw_manifest raw.jsonl --out_dir data/stems/features --gpu_id $i --num_gpus 8 & done; wait
# then add "selva_sync": "features/<id>.selva_sync.npy" to each row of data/stems/manifest.jsonl

# Stage 1: 2k steps, then post-hoc EMA (sigma_rel 0.05)
torchrun --nproc_per_node=8 -m train.train --config train/configs/stage1_sep.yaml
python train/synthesize_ema.py --exp_id outputs/stage1_sep_text --sigma_rel 0.05 --step 2000 \
  --output outputs/stage1_sep_text/model_ema_step2000.pth

# Stage 2: 1k steps from the Stage 1 EMA
torchrun --nproc_per_node=8 -m train.train --config train/configs/stage2_gen.yaml max_steps=1000
#   (constant LR after warmup: identical to the first 1000 steps of a 2000-step run)
python train/synthesize_ema.py --exp_id outputs/stage2_gen_text --sigma_rel 0.05 --step 1000 \
  --output outputs/stage2_gen_text/model_ema_step1000.pth
```

Paper settings: AdamW, lr 1e-5, global batch 64 on 8×A100 (`batch_size_per_gpu: 8`).
On 4 GPUs pass `grad_accum_steps=2`. Each full-model EMA snapshot is about 22 GB per `sigma_rel`.
The trainer's periodic av-benchmark evaluation runs in the `foley-avbench` env (`export AVBENCH_PYTHON=...`).
It needs a GT cache from `train/build_gt_cache.py`.

## Evaluation

```bash
# generate the test split from precomputed features (one process per GPU)
for i in 0 1 2 3 4 5 6 7; do CUDA_VISIBLE_DEVICES=$i python train/batch_eval.py \
  --checkpoint ckpts/keep-the-silences/keep-the-silences-stage2-text.safetensors \
  --data_dir data/stems --split test --subset gen --sync_feature selva_sync \
  --output_dir outputs/eval_test/ours --gpu_id $i --num_gpus 8 & done; wait

# ΔdB_act-inact against activity intervals
python train/delta_db.py --pred_dir outputs/eval_test/ours/gen/audio --intervals intervals_test.json
```

`intervals_test.json` maps each track id to `{"role": "onset"|"span"|"ambience", "duration": s,
"intervals": [[start, end], ...]}`. Ambience tracks are excluded, because their interval spans the whole clip.

Generation noise is seeded per shard as `seed*1000 + gpu_id`, so outputs depend on `--num_gpus`.
Keep it fixed when comparing models.

## Citation

```bibtex
@inproceedings{lee2027keepthesilences,
  title     = {Keep the Silences: Source Isolation for Selective Video-to-Audio Generation},
  author    = {Lee, Insung and Yoo, Haejun and Park, Gwangwoong and Chang, Du-Seong and Koo, Myoung-Wan},
  booktitle = {Submitted to ICASSP 2027},
  year      = {2027}
}
```

## License

MIT (see `LICENSE`), following Foley-Omni. SelVA and av-benchmark are used as external
dependencies under their own terms.
