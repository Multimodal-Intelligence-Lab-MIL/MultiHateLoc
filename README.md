# MultiHateLoc

Official code for **MultiHateLoc: Towards Temporal Localisation of Multimodal Hate Content in Online Videos** (WWW 2026).

[[Paper]](https://arxiv.org/abs/2512.10408)

MultiHateLoc localises hateful segments in videos using only video-level labels (weak supervision). It combines visual, audio and text features with multimodal fusion and a multiple-instance learning (MIL) objective, and produces frame-level predictions. It is evaluated on HateMM and MultiHateClip.

## Setup

```bash
pip install -r requirements.txt
```

## Data

Pre-extracted features are expected under `data/`:

```
data/
├── HateMM/
│   ├── extracted_video_features_ViT_noPadding/
│   ├── extracted_audio_features_vggish/
│   ├── extracted_text_frame_features_bert/
│   ├── label.txt
│   ├── video_frame_level_labels.npy
│   └── folds/                 # 5-fold splits (included)
└── MultiHateClip/English_data/
    ├── ...
    └── folds/{train,val,test}.txt
```

Features are extracted with ViT (video, 768-d), VGGish (audio, 128-d) and BERT (text, 768-d). Paths can be changed in `configs/base/training.yaml` and `configs/base/training_mhc.yaml`.

## Training

HateMM:

```bash
python src/train.py --config configs/base/training.yaml \
  --model_type CBranch --modality multi_modal --loss_fn mil \
  --fold 1 --lr 1e-4 --epochs 300 --hidden_dims 256
```

MultiHateClip:

```bash
python src/train_mhc.py --config configs/base/training_mhc.yaml
```

Experiment scripts are in `src/scripts/HateMM` and `src/scripts/MultiHateCLIP`. Outputs are written to `work_dirs/`.

## Citation

```bibtex
@inproceedings{sun2026multihateloc,
  title     = {MultiHateLoc: Towards Temporal Localisation of Multimodal Hate Content in Online Videos},
  author    = {Sun, Qiyue and Chen, Tailin and Zhang, Yinghui and Zhang, Yuchen and Yue, Jiangbei and Jiao, Jianbo and Fu, Zeyu},
  booktitle = {Proceedings of the ACM Web Conference 2026},
  year      = {2026}
}
```

## License

MIT
