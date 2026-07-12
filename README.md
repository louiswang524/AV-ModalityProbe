# AV-ModalityProbe

Code release for **AV-ModalityProbe**, a lightweight diagnostic and fusion toolkit for studying modality preservation in audio-video contrastive retrieval.

The scripts evaluate whether retrieval scores are carried by audio evidence, visual evidence, or both. They include CLIP/CLAP baselines, late fusion, temporal audio fusion, counterfactual audio/visual swaps, QKV-style fusion, residual QKV fusion, and unified-model baselines such as LanguageBind, Wav2CLIP, and ImageBind.

## Repository Contents

```text
scripts/
  build_avcaps_manifest.py          Build caption manifests from AVCaps JSON.
  audit_avcaps_media.py             Check media availability.
  clip_visual_eval.py               CLIP first-frame text-video retrieval.
  clap_audio_eval.py                CLAP text-audio retrieval.
  late_fusion_eval.py               CLIP+CLAP late-fusion sweep.
  counterfactual_swap_eval.py       Audio/visual score swap diagnostics.
  temporal_audio_fusion.py          Temporal CLAP window aggregation.
  qkv_av_fusion.py                  Unconstrained QKV fusion baseline.
  residual_qkv_fusion.py            Residual QKV fusion method.
  languagebind_eval.py              LanguageBind video/audio baseline.
  languagebind_residual_fusion.py   Residual QKV + LanguageBind hybrid.
  wav2clip_unified_eval.py          Wav2CLIP baseline.
  imagebind_eval.py                 ImageBind baseline.
```

## Expected Data Layout

The scripts expect the following local paths:

```text
data/
  avcaps/
    train_captions.json
    val_captions.json
    test_captions.json
  videos_eval/
    train_videos/*.mp4
    val_videos/*.mp4
    test_videos/*.mp4
```

Outputs are written to `data/results/<experiment_name>/`. Large datasets, generated features, checkpoints, and result logs are intentionally not tracked in this repository.

## Installation

```bash
pip install -r requirements.txt
```

Some baselines require additional model packages that are not always available through a single pip install:

- `languagebind` for `languagebind_eval.py` and `languagebind_residual_fusion.py`
- `imagebind` for `imagebind_eval.py`
- `wav2clip` for `wav2clip_unified_eval.py`

## Typical Workflow

Run the core decomposable CLIP+CLAP evaluation:

```bash
python scripts/clip_visual_eval.py
python scripts/clap_audio_eval.py
python scripts/late_fusion_eval.py
python scripts/counterfactual_swap_eval.py
```

Run the proposed repair/fusion modules:

```bash
python scripts/temporal_audio_fusion.py
python scripts/qkv_av_fusion.py --epochs 20
python scripts/residual_qkv_fusion.py --epochs 20
```

Run unified-model baselines and hybrid integration:

```bash
python scripts/languagebind_eval.py
python scripts/languagebind_residual_fusion.py
```

## Notes

- The code is research-oriented and assumes local access to AVCaps-style captions and videos.
- Most scripts cache intermediate features under `data/results/` or `data/cache/`.
- `qkv_av_fusion.py` is an intentionally high-capacity baseline; `residual_qkv_fusion.py` is the constrained residual version used for the main method.
- `languagebind_residual_fusion.py` combines the residual score with a validation-selected LanguageBind audio/video prior.

