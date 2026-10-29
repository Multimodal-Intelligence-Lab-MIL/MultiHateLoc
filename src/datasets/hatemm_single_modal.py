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

class HateMMDataset(Dataset):
    def __init__(self, config, split='train'):
        self.config = config
        self.split = split
        self.modality = config.model.modality

        logging.info(f"=== Initializing HateMM Dataset for {split} split ===")

        if config.dataset.modalities.video.enabled:
            self.video_features_dir = config.dataset.modalities.video.dir
            logging.info(f"✓ Video modality enabled - Features dir: {self.video_features_dir}")
            logging.info(f"  - Feature dimension: {config.dataset.modalities.video.feature_dim}")
        else:
            logging.info("✗ Video modality disabled")

        if config.dataset.modalities.audio.enabled:
            self.audio_features_dir = config.dataset.modalities.audio.dir
            logging.info(f"✓ Audio modality enabled - Features dir: {self.audio_features_dir}")
            logging.info(f"  - Feature dimension: {config.dataset.modalities.audio.feature_dim}")
        else:
            logging.info("✗ Audio modality disabled")

        if config.dataset.modalities.text.enabled:
            self.text_features_dir = config.dataset.modalities.text.dir
            logging.info(f"✓ Text modality enabled - Features dir: {self.text_features_dir}")
            logging.info(f"  - Feature dimension: {config.dataset.modalities.text.feature_dim}")
        else:
            logging.info("✗ Text modality disabled")

        if split == 'train':
            label_file = config.dataset.dataset_splits.train
        elif split == 'val':
            label_file = config.dataset.dataset_splits.val
        elif split == 'test':
            label_file = config.dataset.dataset_splits.test
        else:
            raise ValueError(f"Unsupported split: {split}")

        self.labels = {}
        with open(label_file, 'r') as f:
            for line in f:
                video_id, label = line.strip().split(',')
                video_id_cleaned = video_id.replace('_vit', '')
                self.labels[video_id_cleaned] = int(label)

        self.video_ids = list(self.labels.keys())

        self._validate_and_record_missing_features()

        self.frame_labels = None
        if hasattr(config.dataset.labels, 'frame_labels'):
            self.frame_labels = np.load(config.dataset.labels.frame_labels, allow_pickle=True).item()

    def _get_feature_filepath_by_id_and_modality(self, video_id, modality):
        if modality == 'video':
            video_feature_id = video_id + '_vit'
            feature_path = os.path.join(self.video_features_dir, f"{video_feature_id}.npy")

        elif modality == 'audio':
            audio_feature_id = video_id + '_vggish'
            if video_id.startswith('hate'):
                feature_path = os.path.join(self.audio_features_dir, 'hate_videos', f"{audio_feature_id}.npy")
            else:
                feature_path = os.path.join(self.audio_features_dir, 'non_hate_videos', f"{audio_feature_id}.npy")

        elif modality == 'text':
            text_feature_id = video_id + '_text_frame_features'
            feature_path = os.path.join(self.text_features_dir, f"{text_feature_id}.npy")

        else:
            raise ValueError(f"Unsupported modality: {modality}")

        return feature_path

    def _validate_and_filter_videos(self):
        valid_video_ids = []
        for video_id in self.video_ids:
            feature_path = self._get_feature_filepath_by_id_and_modality(video_id, self.modality)

            if os.path.exists(feature_path):
                valid_video_ids.append(video_id)
            else:
                logging.warning(f"特征文件不存在，跳过: {feature_path}")

        original_count = len(self.video_ids)
        self.video_ids = valid_video_ids
        filtered_count = len(self.video_ids)

        if filtered_count < original_count:
            logging.warning(f"{self.split}数据集: 总共{original_count}个视频，"
                          f"过滤掉{original_count - filtered_count}个无效视频，"
                          f"剩余{filtered_count}个有效视频")

    def _validate_and_record_missing_features(self):
        logging.info("验证特征文件是否存在，并记录不存在的文件")
        missing_features = []
        for video_id in self.video_ids:
            try:
                feature_path = self._get_feature_filepath_by_id_and_modality(video_id, self.modality)

                if not os.path.exists(feature_path):
                    missing_features.append(
                        {'video_id': video_id,
                        'modality': self.modality,
                        'feature_path': feature_path}
                    )
                    logging.warning(f"特征文件不存在: {feature_path}")
            except Exception as e:
                logging.error(f"检查 {video_id} 时发生错误: {e}")

        if missing_features:
            missing_vids = []
            for entry in missing_features:
                missing_vids.append(entry['video_id'])
            logging.warning(
                f"{self.split}数据集: "
                f"总共{len(self.video_ids)}个视频，"
                f"缺失{len(missing_features)}个特征文件"
                f"分别是：{missing_vids}"
            )

        self.missing_features = missing_features

    def __len__(self):
        return len(self.video_ids)

    def __getitem__(self, idx):
        try:
            video_id = self.video_ids[idx]

            try:
                feature_path = self._get_feature_filepath_by_id_and_modality(video_id, self.modality)
                features = np.load(feature_path)
            except FileNotFoundError as e:
                logging.warning(f"无法为 {video_id} 加载{self.modality}特征，返回全零特征")
                if self.modality == 'video':
                    features = np.zeros((100,768))
                elif self.modality == 'audio':
                    features = np.zeros((100,128))
                elif self.modality == 'text':
                    features = np.zeros((100,768))
                else:
                    raise ValueError(f"Unsupported modality: {self.modality}")

            features = torch.tensor(features, dtype=torch.float32)

            label = torch.tensor(self.labels[video_id], dtype=torch.float32)

            frame_level_label = None
            if self.frame_labels is not None:
                video_id_clean = video_id
                frame_level_label = self.frame_labels.get(video_id_clean, None)
                if frame_level_label is not None:
                    frame_level_label = torch.tensor(frame_level_label, dtype=torch.float32)

            if frame_level_label is not None:
                feature_length = len(features)
                frame_label_length = len(frame_level_label)

                if feature_length != frame_label_length:
                    features = align_features_to_labels(features, frame_level_label, video_id)

            return {
                'features': features,
                'label': label,
                'frame_level_label': frame_level_label,
                'video_name': video_id
            }

        except Exception as e:
            logging.error(f"处理索引 {idx} 时发生严重错误: {e}")
            raise


def collate_fn_batch_padding(batch):
    features = [item['features'] for item in batch]

    labels = torch.tensor([item['label'] for item in batch], dtype=torch.float32)

    padded_features = pad_sequence(features, batch_first=True)
    mask = torch.tensor([[1] * len(f) + [0] * (padded_features.size(1) - len(f)) for f in features], dtype=torch.bool)

    frame_level_labels = [item['frame_level_label'] for item in batch]
    padded_frame_level_labels = pad_sequence(frame_level_labels, batch_first=True)
    mask_frame_level_labels = torch.tensor([[1] * len(f) + [0] * (padded_frame_level_labels.size(1) - len(f)) for f in features], dtype=torch.bool)

    video_name = [item['video_name'] for item in batch]

    assert mask.shape == mask_frame_level_labels.shape

    return padded_features, mask, labels, padded_frame_level_labels, video_name

def collate_fn_batch_no_padding(batch):
    features = [item['features'] for item in batch]
    labels = torch.tensor([item['label'] for item in batch], dtype=torch.float32)
    padded_features = pad_sequence(features, batch_first=True)
    mask = torch.tensor([[1] * len(f) + [0] * (padded_features.size(1) - len(f)) for f in features], dtype=torch.bool)
    frame_level_labels = [item['frame_level_label'] for item in batch]
    padded_frame_level_labels = pad_sequence(frame_level_labels, batch_first=True)
    mask_frame_level_labels = torch.tensor([[1] * len(f) + [0] * (padded_frame_level_labels.size(1) - len(f)) for f in features], dtype=torch.bool)

    video_name = [item['video_name'] for item in batch]

    assert torch.equal(features[0], padded_features[0])
    assert len(batch) == 1

    return padded_features, mask, labels, padded_frame_level_labels, video_name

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
            features = sample['features']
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
