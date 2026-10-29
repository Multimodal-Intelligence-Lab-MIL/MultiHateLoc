import torch
from torch.utils.data import Dataset
import numpy as np
import os
from torch.nn.utils.rnn import pad_sequence
from omegaconf import OmegaConf
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
import logging


logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def align_features_to_labels(features, frame_labels, video_name):
    feat_len = len(features)
    label_len = len(frame_labels)

    if feat_len != label_len:
        if feat_len < label_len:
            pad_len = label_len - feat_len
            if isinstance(features, torch.Tensor):
                padding = torch.zeros(pad_len, features.shape[1], dtype=features.dtype, device=features.device)
                aligned_features = torch.cat([features, padding], dim=0)
            else:
                padding = np.zeros((pad_len, features.shape[1]), dtype=features.dtype)
                aligned_features = np.concatenate([features, padding], axis=0)

        else:
            aligned_features = features[:label_len]

        return aligned_features

    return features

class HateMMDatasetMultiModal(Dataset):
    def __init__(self, config, split='train'):
        self.config = config
        self.split = split
        self.modalities = config.dataset.modalities
        self.video_ids = self._load_video_ids(split)
        self.labels = self._load_labels(split)
        self.frame_labels = self._load_frame_labels()

    def _load_video_ids(self, split):
        label_file = getattr(self.config.dataset.dataset_splits, split)
        video_ids = []
        with open(label_file, 'r') as f:
            for line in f:
                video_id = line.strip().split(',')[0].replace('_vit', '')
                video_ids.append(video_id)
        return video_ids

    def _load_labels(self, split):
        label_file = getattr(self.config.dataset.dataset_splits, split)
        labels = {}
        with open(label_file, 'r') as f:
            for line in f:
                video_id, label = line.strip().split(',')
                labels[video_id.replace('_vit', '')] = int(label)
        return labels

    def _load_frame_labels(self):
        if hasattr(self.config.dataset.labels, 'frame_labels'):
            return np.load(self.config.dataset.labels.frame_labels, allow_pickle=True).item()
        return None

    def _load_feature(self, video_id, modality):
        if modality == 'video':
            feature_path = os.path.join(self.modalities.video.dir, f"{video_id}_vit.npy")
        elif modality == 'audio':
            subdir = 'hate_videos' if video_id.startswith('hate') else 'non_hate_videos'
            feature_path = os.path.join(self.modalities.audio.dir, subdir, f"{video_id}_vggish.npy")
        elif modality == 'text':
            feature_path = os.path.join(self.modalities.text.dir, f"{video_id}_text_frame_features.npy")
        else:
            raise ValueError(f"Unsupported modality: {modality}")

        try:
            features = np.load(feature_path)
        except FileNotFoundError:
            logging.warning(f"特征文件不存在 ({modality}): {feature_path}, 使用全零替代")
            feature_dim = self.modalities[modality].feature_dim
            features = np.zeros((100, feature_dim))
        return torch.tensor(features, dtype=torch.float32)

    def __getitem__(self, idx):
        video_id = self.video_ids[idx]

        video_features = self._load_feature(video_id, 'video')
        audio_features = self._load_feature(video_id, 'audio')
        text_features = self._load_feature(video_id, 'text')

        frame_labels = None
        if self.frame_labels and video_id in self.frame_labels:
            frame_labels = torch.tensor(self.frame_labels[video_id], dtype=torch.float32)
            video_features = align_features_to_labels(video_features, frame_labels, video_id)
            audio_features = align_features_to_labels(audio_features, frame_labels, video_id)
            text_features = align_features_to_labels(text_features, frame_labels, video_id)

        fused_features = torch.cat([video_features, audio_features, text_features], dim=-1)

        label = torch.tensor(self.labels[video_id], dtype=torch.float32)

        return {
            'fused_features': fused_features,
            'label': label,
            'frame_level_label': frame_labels,
            'video_name': video_id,
            'video_features': video_features,
            'audio_features': audio_features,
            'text_features': text_features
            }

    def __len__(self):
        return len(self.video_ids)


def collate_fn_batch_padding_multimodal(batch):
    fused_features = [item['fused_features'] for item in batch]
    video_features = [item['video_features'] for item in batch]
    audio_features = [item['audio_features'] for item in batch]
    text_features = [item['text_features'] for item in batch]

    labels = torch.tensor([item['label'] for item in batch], dtype=torch.float32)

    frame_level_labels = [item['frame_level_label'] for item in batch]
    padded_frame_level_labels = pad_sequence(frame_level_labels, batch_first=True)
    mask_frame_level_labels = torch.tensor([[1] * len(f) + [0] * (padded_frame_level_labels.size(1) - len(f)) for f in fused_features], dtype=torch.bool)

    padded_fused_features = pad_sequence(fused_features, batch_first=True)
    padded_video_features = pad_sequence(video_features, batch_first=True)
    padded_audio_features = pad_sequence(audio_features, batch_first=True)
    padded_text_features = pad_sequence(text_features, batch_first=True)

    mask = torch.tensor([[1] * len(f) + [0] * (padded_fused_features.size(1) - len(f)) for f in fused_features], dtype=torch.bool)
    video_ids = [item['video_name'] for item in batch]

    assert mask.shape == mask_frame_level_labels.shape

    return padded_fused_features, mask, labels, padded_frame_level_labels, video_ids, padded_video_features, padded_audio_features, padded_text_features


def analyze_dataset_features(config):
    train_videos = []
    val_videos = []
    test_videos = []

    for split, video_list in [('train', train_videos),
                            ('val', val_videos),
                            ('test', test_videos)]:
        if split == 'train':
            label_file = config.dataset.dataset_splits.train
        elif split == 'val':
            label_file = config.dataset.dataset_splits.val
        else:
            label_file = config.dataset.dataset_splits.test

        with open(label_file, 'r') as f:
            for line in f:
                video_id = line.strip().split(',')[0].replace('_vit','')
                video_list.append(video_id)
        print(split, len(video_list))

    modalities = ['video', 'audio', 'text']
    for modality in modalities:
        print(f"\n=== {modality.upper()} 模态特征文件分析 ===")

        for split, videos in [('训练集', train_videos),
                            ('验证集', val_videos),
                            ('测试集', test_videos)]:
            missing_files = []

            for video_id in videos:
                if modality == 'video':
                    video_id = video_id + '_vit'
                    feature_path = os.path.join(config.dataset.modalities[modality].dir, f"{video_id}.npy")
                elif modality == 'audio':
                    audio_id = video_id + '_vggish'
                    if video_id.startswith('hate'):
                        feature_path = os.path.join(config.dataset.modalities[modality].dir, 'hate_videos', f"{audio_id}.npy")
                    else:
                        feature_path = os.path.join(config.dataset.modalities[modality].dir, 'non_hate_videos', f"{audio_id}.npy")
                elif modality == 'text':
                    text_id = video_id + '_text_frame_features'
                    feature_path = os.path.join(config.dataset.modalities[modality].dir, f"{text_id}.npy")
                else:
                    raise ValueError(f"Unsupported modality: {modality}")

                if not os.path.exists(feature_path):
                    missing_files.append(video_id)

            total = len(videos)
            missing = len(missing_files)
            available = total - missing

            print(f"\n{split}:")
            print(f"- 总视频数: {total}")
            print(f"- 有特征文件: {available} ({available/total*100:.1f}%)")
            print(f"- 缺失特征文件: {missing} ({missing/total*100:.1f}%)")

            if missing > 0:
                print("\n缺失的前5个视频ID:")
                for video_id in missing_files[:5]:
                    print(f"- {video_id}")


def analyze_dataset(dataset, split_name):
        print(f"\n=== {split_name} 数据集分析 ===")
        print(f"样本总数: {len(dataset)}")

        lengths = []
        feature_dims = set()
        labels_dist = {0: 0, 1: 0}

        for i in range(len(dataset)):
            sample = dataset[i]
            features = sample['fused_features']
            label = sample['label']

            lengths.append(features.shape[0])
            feature_dims.add(features.shape[1])
            labels_dist[int(label)] += 1

            if i < 3:
                print(f"\n样本 {i}:")
                print(f"视频ID: {sample['video_name']}")
                print(f"特征形状: {features.shape}")
                print(f"标签值: {label}")
                print(f"特征值范围: [{features.min():.4f}, {features.max():.4f}]")

        print("\n统计信息:")
        print(f"序列长度: 最小={min(lengths)}, 最大={max(lengths)}, 平均={sum(lengths)/len(lengths):.2f}")
        print(f"特征维度: {list(feature_dims)[0]}")
        print(f"标签分布: 负样本({0})={labels_dist[0]}, 正样本({1})={labels_dist[1]}")

        min_idx = lengths.index(min(lengths))
        max_idx = lengths.index(max(lengths))
        print(f"\n最短序列视频: {dataset[min_idx]['video_name']} (长度={min(lengths)})")
        print(f"最长序列视频: {dataset[max_idx]['video_name']} (长度={max(lengths)})")

        return lengths
