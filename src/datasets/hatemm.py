import torch
from torch.utils.data import Dataset
import numpy as np
import os
from torch.nn.utils.rnn import pad_sequence
from omegaconf import OmegaConf
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
import logging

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

        self.video_features_dir = config.dataset.features.video.dir
        self.audio_features_dir = config.dataset.features.audio.dir

        if split == 'train':
            label_file = config.dataset.labels.splits.train
        elif split == 'val':
            label_file = config.dataset.labels.splits.val
        else:
            label_file = config.dataset.labels.splits.test

        self.labels = {}
        with open(label_file, 'r') as f:
            for line in f:
                video_id, label = line.strip().split(',')
                self.labels[video_id] = int(label)

        self.video_ids = list(self.labels.keys())

        self.frame_labels = None
        if hasattr(config.dataset.labels, 'frame_labels'):
            self.frame_labels = np.load(config.dataset.labels.frame_labels, allow_pickle=True).item()

    def __len__(self):
        return len(self.video_ids)

    def __getitem__(self, idx):
        video_id = self.video_ids[idx]

        video_features = np.load(os.path.join(self.video_features_dir, f"{video_id}.npy"))
        video_features = torch.tensor(video_features, dtype=torch.float32)

        label = torch.tensor(self.labels[video_id], dtype=torch.float32)

        frame_level_label = None
        if self.frame_labels is not None:
            video_id_clean = video_id.replace('_vit', '')
            frame_level_label = self.frame_labels.get(video_id_clean, None)
            if frame_level_label is not None:
                frame_level_label = torch.tensor(frame_level_label, dtype=torch.float32)

        if frame_level_label is not None:
            feature_length = len(video_features)
            frame_label_length = len(frame_level_label)

            if feature_length != frame_label_length:
                video_features = align_features_to_labels(video_features, frame_level_label, video_id)

        return {
            'features': video_features,
            'label': label,
            'frame_level_label': frame_level_label,
            'video_name': video_id
        }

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
