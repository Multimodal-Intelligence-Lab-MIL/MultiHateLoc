import os
import glob
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import umap
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import json
from pathlib import Path
from typing import Dict, List, Optional, Union
from tqdm import tqdm


class MultimodalFeatureAnalyzer:
    def __init__(self, work_dir):
        self.work_dir = work_dir
        self.viz_output_dir = os.path.join(work_dir, 'visualizations')
        os.makedirs(self.viz_output_dir, exist_ok=True)

        self.num_samples = 10
        self.random_seed = 42

    def analyze_features(self, epoch_list, splits=['train', 'val']):
        print(f"将分析以下epoch: {epoch_list}")
        print(f"数据集划分: {splits}")

        for epoch in tqdm(epoch_list, desc="处理epoch"):
            for split in splits:
                print(f"\n分析 {split} 数据集 (Epoch {epoch})")
                features_data = self._load_epoch_features(epoch, split)

                selected_features_data = self._select_fixed_samples(features_data, num_samples=self.num_samples)

                self._analyze_temporal_patterns(selected_features_data, epoch, split)

                if 'attention_weights' in features_data:
                    self._analyze_attention_patterns(features_data, epoch, split)

                self._analyze_error_cases(features_data, epoch, split)

                selected_data_for_localisation_analysis = self._select_fixed_samples(features_data, num_samples=-1)
                self._analyze_localisation_cases(selected_data_for_localisation_analysis, epoch, split)

    def _load_epoch_features(self, epoch: int, split: str) -> Dict:
        features_path = os.path.join(
            self.work_dir,
            'viz_data',
            f'epoch_{epoch}',
            split,
            'features.pt'
        )

        if not os.path.exists(features_path):
            raise FileNotFoundError(f"特征文件不存在: {features_path}")

        features_dict = torch.load(features_path)

        processed_dict = {}
        for key, value in features_dict.items():
            if isinstance(value, torch.Tensor):
                processed_dict[key] = value.cpu().numpy()
            elif isinstance(value, list):
                if len(value) > 0 and isinstance(value[0], torch.Tensor):
                    processed_dict[key] = [v.cpu().numpy() for v in value]
                else:
                    processed_dict[key] = value
            else:
                processed_dict[key] = value
        return processed_dict

    def _select_fixed_samples(self, features_data, num_samples=10):
        print("  选择固定样本...")

        np.random.seed(self.random_seed)

        video_names = features_data['video_names']
        sequence_lengths = features_data['sequence_lengths']
        num_videos = len(video_names)
        print(f"  总视频数: {num_videos}")

        if num_samples == -1:
            num_samples = num_videos
        else:
            num_samples = min(num_samples, num_videos)
        selected_indices = np.random.choice(num_videos, num_samples, replace=False)
        selected_indices.sort()
        print(f"  选择的样本索引: {selected_indices}")

        selected_data = {}

        selected_data['video_names'] = [video_names[i] for i in selected_indices]
        selected_data['sequence_lengths'] = [sequence_lengths[i] for i in selected_indices]
        if 'labels' in features_data and features_data['labels'] is not None:
            selected_data['labels'] = features_data['labels'][selected_indices]

        frame_level_keys = [
            'predictions', 'frame_labels'
        ]

        for key in frame_level_keys:
            if key not in features_data or features_data[key] is None:
                continue

            if isinstance(features_data[key], list):
                selected_frames = [features_data[key][i] for i in selected_indices]
                selected_data[key] = np.concatenate(selected_frames, axis=0)

        model_output_keys = [k for k in features_data.keys() if k.startswith('model_outputs_')]
        for key in model_output_keys:
            if isinstance(features_data[key], list):
                selected_frames = [features_data[key][i] for i in selected_indices]
                selected_data[key] = np.concatenate(selected_frames, axis=0)

        print("\n选中的视频:")
        for i, idx in enumerate(selected_indices):
            print(f"  {i+1}. {video_names[idx]} (长度: {sequence_lengths[idx]}帧)")

        return selected_data

    def _visualize_feature_distribution(self, features_data, epoch, split):
        print(f"  开始生成特征分布图 (split={split}, epoch={epoch})")

        feature_dims = {
            'video_features': 768,
            'audio_features': 128,
            'text_features': 768
        }

        for feature_name, dim in feature_dims.items():
            print(f"    处理{feature_name}...")
            try:
                features = features_data.get(feature_name)
                if features is None:
                    print(f"    警告: {feature_name}不存在或为空")
                    continue

                if len(features.shape) != 2:
                    print(f"    警告: {feature_name}的形状不是2D: {features.shape}")
                    continue

                pca = PCA(n_components=2)
                features_2d = pca.fit_transform(features)

                plt.figure(figsize=(10, 8))
                plt.scatter(features_2d[:, 0], features_2d[:, 1], alpha=0.5)
                plt.title(f'{feature_name} Distribution (PCA)')
                plt.xlabel('First Principal Component')
                plt.ylabel('Second Principal Component')

                save_dir = os.path.join(self.viz_output_dir, f'epoch_{epoch}', split, 'feature_distribution')
                os.makedirs(save_dir, exist_ok=True)
                plt.savefig(os.path.join(save_dir, f'{feature_name}_distribution.png'))
                plt.close()

            except Exception as e:
                print(f"    错误: 生成特征分布图失败 - {str(e)}")
                continue

    def _analyze_modality_contribution(self, features_data: Dict, epoch: int, split: str):
        print("\n分析模态贡献...")

        modality_features = {
            'video': features_data.get('video_features'),
            'audio': features_data.get('audio_features'),
            'text': features_data.get('text_features')
        }

        attention_weights = features_data.get('model_outputs_attention_weights')

        if all(feat is None for feat in modality_features.values()):
            print("  缺少模态特征数据，跳过模态贡献分析")
            return

        save_dir = os.path.join(self.viz_output_dir, f'epoch_{epoch}', split, 'modality_contribution')
        os.makedirs(save_dir, exist_ok=True)

        feature_norms = {}
        for modality, features in modality_features.items():
            if features is None:
                continue

            feature_norms[modality] = np.linalg.norm(features, axis=1)

        if feature_norms:
            plt.figure(figsize=(10, 6))
            for modality, norms in feature_norms.items():
                sns.kdeplot(norms, label=modality.capitalize())

            plt.title('Feature Norm Distribution by Modality')
            plt.xlabel('Feature Norm')
            plt.ylabel('Density')
            plt.legend()
            plt.grid(True, alpha=0.3)

            save_path = os.path.join(save_dir, 'feature_norm_distribution.png')
            plt.savefig(save_path)
            plt.close()

        if attention_weights is not None:
            plt.figure(figsize=(10, 6))

            attention_mean = attention_weights.mean(axis=0)
            attention_std = attention_weights.std(axis=0)

            modalities = ['Video', 'Audio', 'Text']
            x = np.arange(len(modalities))

            plt.bar(x, attention_mean, yerr=attention_std, capsize=5)
            plt.xticks(x, modalities)
            plt.title('Average Modality Attention Weights')
            plt.xlabel('Modality')
            plt.ylabel('Attention Weight')
            plt.grid(True, alpha=0.3)

            save_path = os.path.join(save_dir, 'modality_attention_weights.png')
            plt.savefig(save_path)
            plt.close()

        feature_correlations = {}
        for mod1, feat1 in modality_features.items():
            if feat1 is None:
                continue

            for mod2, feat2 in modality_features.items():
                if feat2 is None or mod1 >= mod2:
                    continue

                corr = np.corrcoef(
                    feat1.reshape(len(feat1), -1),
                    feat2.reshape(len(feat2), -1)
                )[0, 1]

                feature_correlations[f'{mod1}-{mod2}'] = corr

        if feature_correlations:
            plt.figure(figsize=(8, 6))

            corr_matrix = np.zeros((3, 3))
            modalities = ['video', 'audio', 'text']
            for i, mod1 in enumerate(modalities):
                for j, mod2 in enumerate(modalities):
                    if i == j:
                        corr_matrix[i, j] = 1.0
                    elif f'{mod1}-{mod2}' in feature_correlations:
                        corr_matrix[i, j] = feature_correlations[f'{mod1}-{mod2}']
                        corr_matrix[j, i] = corr_matrix[i, j]

            sns.heatmap(
                corr_matrix,
                annot=True,
                fmt='.2f',
                xticklabels=[m.capitalize() for m in modalities],
                yticklabels=[m.capitalize() for m in modalities],
                cmap='RdBu',
                vmin=-1,
                vmax=1,
                center=0
            )

            plt.title('Feature Correlation between Modalities')

            save_path = os.path.join(save_dir, 'modality_correlations.png')
            plt.savefig(save_path)
            plt.close()

        print(f"  模态贡献分析完成，结果保存在: {save_dir}")

    def _analyze_temporal_patterns(self, features_data, epoch, split):
        print("\n分析时序模式...")

        if 'predictions' not in features_data or 'frame_labels' not in features_data:
            print("  缺少必要的数据，跳过时序分析")
            return

        predictions = features_data['predictions']
        video_labels = features_data['labels']
        frame_labels = features_data['frame_labels']
        sequence_lengths = features_data['sequence_lengths']
        video_names = features_data['video_names']

        save_dir = os.path.join(self.viz_output_dir, f'epoch_{epoch}', split, 'temporal_patterns')
        os.makedirs(save_dir, exist_ok=True)

        start_indices = np.zeros(len(sequence_lengths), dtype=int)
        for i in range(1, len(sequence_lengths)):
            start_indices[i] = start_indices[i-1] + sequence_lengths[i-1]

        for i, (video_name, seq_len) in enumerate(zip(video_names, sequence_lengths)):
            start_idx = start_indices[i]
            end_idx = start_idx + seq_len

            frame_labels_video = frame_labels[start_idx:end_idx]
            video_predictions = predictions[start_idx:end_idx]
            video_label = video_labels[i]

            plt.figure(figsize=(12, 4))

            start_hate = None
            for j, label in enumerate(frame_labels_video):
                if label == 1 and start_hate is None:
                    start_hate = j
                elif label == 0 and start_hate is not None:
                    plt.axvspan(start_hate, j, color='red', alpha=0.1, label='Ground Truth (Hate)' if start_hate == 0 else None)
                    start_hate = None

            if start_hate is not None:
                plt.axvspan(start_hate, seq_len, color='red', alpha=0.1, label='Ground Truth (Hate)' if start_hate == 0 else None)

            plt.plot(range(seq_len), video_predictions, label='Frame Predictions')
            plt.axhline(y=0.5, color='r', linestyle='--', label='Decision Boundary')
            plt.axhline(y=video_label, color='g', linestyle='--', label='Video Label')

            plt.title(f'Video ID: {video_name}\nVideo Label: {video_label}, Video Score: {video_predictions.mean():.4f}')
            plt.xlabel('Frame Index')
            plt.ylabel('Score')
            plt.legend()
            plt.grid(True)

            save_path = os.path.join(save_dir, f'temporal_pattern_{video_name}.png')
            plt.savefig(save_path)
            plt.close()

        print(f"  时序分析完成，结果保存在: {save_dir}")

    def _analyze_attention_patterns(self, features_data, epoch, split):
        print("\n分析注意力模式...")

        if 'model_outputs_attention_weights' not in features_data:
            print("  缺少注意力权重数据，跳过注意力分析")
            return

        attention_weights = features_data['model_outputs_attention_weights']
        video_names = features_data['video_names']
        sequence_lengths = features_data.get('sequence_lengths')

        save_dir = os.path.join(self.viz_output_dir, f'epoch_{epoch}', split, 'attention_patterns')
        os.makedirs(save_dir, exist_ok=True)

        plt.figure(figsize=(10, 6))
        sns.boxplot(data=attention_weights.reshape(-1, attention_weights.shape[-1]))
        plt.title('Attention Weight Distribution by Head/Modality')
        plt.xlabel('Head/Modality Index')
        plt.ylabel('Attention Weight')
        plt.grid(True, alpha=0.3)

        save_path = os.path.join(save_dir, 'attention_distribution.png')
        plt.savefig(save_path)
        plt.close()

        if len(attention_weights.shape) == 3 and sequence_lengths is not None:
            num_samples = min(self.num_samples, len(video_names))
            for idx in range(num_samples):
                video_name = video_names[idx]
                length = sequence_lengths[idx]

                video_attention = attention_weights[idx, :length]

                plt.figure(figsize=(12, 6))
                sns.heatmap(
                    video_attention.T,
                    cmap='YlOrRd',
                    xticklabels=50,
                    yticklabels=[f'Head {i+1}' for i in range(video_attention.shape[1])],
                    cbar_kws={'label': 'Attention Weight'}
                )

                plt.title(f'Temporal Attention Pattern - {video_name}')
                plt.xlabel('Frame Index')
                plt.ylabel('Attention Head')

                save_path = os.path.join(save_dir, f'temporal_attention_{video_name}.png')
                plt.savefig(save_path)
                plt.close()

        elif len(attention_weights.shape) == 2:
            modalities = ['Video', 'Audio', 'Text']
            if attention_weights.shape[1] == len(modalities):
                attention_mean = attention_weights.mean(axis=0)
                attention_std = attention_weights.std(axis=0)

                plt.figure(figsize=(10, 6))
                x = np.arange(len(modalities))
                plt.bar(x, attention_mean, yerr=attention_std, capsize=5)
                plt.xticks(x, modalities)
                plt.title('Average Modality Attention Distribution')
                plt.xlabel('Modality')
                plt.ylabel('Attention Weight')
                plt.grid(True, alpha=0.3)

                save_path = os.path.join(save_dir, 'modality_attention_distribution.png')
                plt.savefig(save_path)
                plt.close()

                plt.figure(figsize=(10, 6))
                sns.violinplot(data=attention_weights)
                plt.xticks(range(len(modalities)), modalities)
                plt.title('Modality Attention Weight Distribution')
                plt.xlabel('Modality')
                plt.ylabel('Attention Weight')
                plt.grid(True, alpha=0.3)

                save_path = os.path.join(save_dir, 'modality_attention_violin.png')
                plt.savefig(save_path)
                plt.close()

        print(f"  注意力分析完成，结果保存在: {save_dir}")

    def _analyze_error_cases(self, features_data, epoch, split):
        print("  分析错误案例...")

        required_keys = ['predictions', 'labels', 'video_names', 'sequence_lengths']
        if any(key not in features_data or features_data[key] is None for key in required_keys):
            print("    警告: 缺少必要的特征，跳过错误案例分析")
            return

        try:
            predictions = features_data['predictions']
            if isinstance(predictions, np.ndarray):
                predictions = torch.from_numpy(predictions)
            predictions = predictions.squeeze(-1)

            labels = features_data['labels']
            if isinstance(labels, np.ndarray):
                labels = torch.from_numpy(labels)

            video_names = features_data['video_names']
            video_lengths = features_data['sequence_lengths']

            video_predictions = []
            current_idx = 0
            for length in video_lengths:
                if current_idx + length <= predictions.shape[0]:
                    video_pred = predictions[current_idx:current_idx + length].mean().item()
                    video_predictions.append(video_pred)
                current_idx += length

            errors = []
            for i, (pred, label, name) in enumerate(zip(video_predictions, labels, video_names)):
                pred_label = 1 if pred > 0.5 else 0
                if pred_label != label:
                    errors.append({
                        'name': name,
                        'pred': pred,
                        'label': label,
                        'length': video_lengths[i]
                    })

            if not errors:
                print("    没有发现错误预测的案例")
                return

            plt.figure(figsize=(12, 6))

            names = [e['name'] for e in errors]
            preds = [e['pred'] for e in errors]
            labels = [e['label'] for e in errors]

            x = range(len(errors))
            plt.bar(x, preds, alpha=0.5, label='Prediction')
            plt.scatter(x, labels, color='red', marker='*', s=100, label='Ground Truth')

            plt.xticks(x, names, rotation=45, ha='right')
            plt.ylim(-0.1, 1.1)
            plt.axhline(y=0.5, color='r', linestyle='--', alpha=0.3)
            plt.title('Error Cases Analysis')
            plt.xlabel('Video Name')
            plt.ylabel('Score')
            plt.legend()
            plt.tight_layout()

            save_dir = os.path.join(self.viz_output_dir, f'epoch_{epoch}', split, 'error_cases')
            os.makedirs(save_dir, exist_ok=True)
            plt.savefig(os.path.join(save_dir, 'error_cases.png'))
            plt.close()

            print(f"\n    发现 {len(errors)} 个错误预测案例:")
            for e in errors:
                print(f"      - {e['name']}: 预测={e['pred']:.3f}, 标签={'Hate' if e['label'] else 'Non-hate'}")

        except Exception as e:
            print(f"    错误: 分析错误案例失败 - {str(e)}")

    def _analyze_localisation_cases(self, features_data, epoch, split):
        print("\n分析Localisation Cases...")

        if any(key not in features_data for key in ['predictions', 'frame_labels', 'labels', 'sequence_lengths', 'video_names']):
            print("  缺少必要的数据，跳过分析")
            return

        predictions = features_data['predictions']
        frame_labels = features_data['frame_labels']
        video_labels = features_data['labels']
        sequence_lengths = features_data['sequence_lengths']
        video_names = features_data['video_names']

        start_indices = np.zeros(len(sequence_lengths), dtype=int)
        for i in range(1, len(sequence_lengths)):
            start_indices[i] = start_indices[i-1] + sequence_lengths[i-1]

        video_info = []
        for i, (video_name, seq_len) in enumerate(zip(video_names, sequence_lengths)):
            start_idx = start_indices[i]
            end_idx = start_idx + seq_len

            video_predictions = predictions[start_idx:end_idx]
            video_frame_labels = frame_labels[start_idx:end_idx]
            video_label = video_labels[i]

            video_score = video_predictions.mean()
            frame_accuracy = np.mean((video_predictions > 0.5).astype(int) == video_frame_labels)

            iou = self._calculate_iou(video_predictions > 0.5, video_frame_labels == 1)

            hate_segments = self._find_segments(video_frame_labels == 1)
            pred_segments = self._find_segments(video_predictions > 0.5)

            pred_confidence = np.abs(video_predictions - 0.5).mean()

            video_info.append({
                'name': video_name,
                'true_label': video_label,
                'pred_score': video_score,
                'frame_accuracy': frame_accuracy,
                'iou': iou,
                'num_true_segments': len(hate_segments),
                'num_pred_segments': len(pred_segments),
                'pred_confidence': pred_confidence,
                'num_frames': seq_len,
                'predictions': video_predictions,
                'frame_labels': video_frame_labels
            })

        save_dir = os.path.join(self.viz_output_dir, f'epoch_{epoch}', split, 'localisation_analysis')
        os.makedirs(save_dir, exist_ok=True)

        analysis_dirs = {
            'frame_ap_best': os.path.join(save_dir, 'best_frame_ap_localisation'),
            'frame_ap_worst': os.path.join(save_dir, 'worst_frame_ap_localisation'),
            'tiou_best': os.path.join(save_dir, 'best_tiou_localisation'),
            'tiou_worst': os.path.join(save_dir, 'worst_tiou_localisation')
        }

        for dir_path in analysis_dirs.values():
            os.makedirs(dir_path, exist_ok=True)

        hate_videos = [v for v in video_info if v['true_label'] == 1]
        non_hate_videos = [v for v in video_info if v['true_label'] == 0]

        best_hate_ap = sorted(hate_videos, key=lambda x: x['frame_accuracy'], reverse=True)[:5]
        worst_hate_ap = sorted(hate_videos, key=lambda x: x['frame_accuracy'])[:5]
        best_non_hate_ap = sorted(non_hate_videos, key=lambda x: x['frame_accuracy'], reverse=True)[:5]
        worst_non_hate_ap = sorted(non_hate_videos, key=lambda x: x['frame_accuracy'])[:5]

        best_hate_iou = sorted(hate_videos, key=lambda x: x['iou'], reverse=True)[:5]
        worst_hate_iou = sorted(hate_videos, key=lambda x: x['iou'])[:5]
        best_non_hate_iou = sorted(non_hate_videos, key=lambda x: x['iou'], reverse=True)[:5]
        worst_non_hate_iou = sorted(non_hate_videos, key=lambda x: x['iou'])[:5]

        report = []
        report.append("=== Localisation Analysis Report ===\n")

        report.append("\n=== Frame AP Analysis ===")

        report.append("\n=== Best Hate Video Cases (最高Frame AP) ===")
        for case in best_hate_ap:
            report.append(f"Video: {case['name']}")
            report.append(f"  Frame AP: {case['frame_accuracy']:.4f}")
            report.append(f"  IoU Score: {case['iou']:.4f}")
            report.append(f"  True Segments: {case['num_true_segments']}")
            report.append(f"  Predicted Segments: {case['num_pred_segments']}")

            self._visualize_localisation_case(
                case['predictions'],
                case['frame_labels'],
                case['name'],
                os.path.join(save_dir, 'best_frame_ap_localisation'),
                title_suffix="(Best Hate - Frame AP)",
                metrics=case,
                case_type='best_hate_ap'
            )

        report.append("\n=== Worst Hate Video Cases (最低Frame AP) ===")
        for case in worst_hate_ap:
            report.append(f"Video: {case['name']}")
            report.append(f"  Frame AP: {case['frame_accuracy']:.4f}")
            report.append(f"  IoU Score: {case['iou']:.4f}")
            report.append(f"  True Segments: {case['num_true_segments']}")
            report.append(f"  Predicted Segments: {case['num_pred_segments']}")

            self._visualize_localisation_case(
                case['predictions'],
                case['frame_labels'],
                case['name'],
                os.path.join(save_dir, 'worst_frame_ap_localisation'),
                title_suffix="(Worst Hate - Frame AP)",
                metrics=case,
                case_type='worst_hate_ap'
            )

        report.append("\n=== Best Non-hate Video Cases (最高Frame AP) ===")
        for case in best_non_hate_ap:
            report.append(f"Video: {case['name']}")
            report.append(f"  Frame AP: {case['frame_accuracy']:.4f}")
            report.append(f"  IoU Score: {case['iou']:.4f}")
            report.append(f"  True Segments: {case['num_true_segments']}")
            report.append(f"  Predicted Segments: {case['num_pred_segments']}")

            self._visualize_localisation_case(
                case['predictions'],
                case['frame_labels'],
                case['name'],
                os.path.join(save_dir, 'best_frame_ap_localisation'),
                title_suffix="(Best Non-hate - Frame AP)",
                metrics=case,
                case_type='best_non_hate_ap'
            )

        report.append("\n=== Worst Non-hate Video Cases (最低Frame AP) ===")
        for case in worst_non_hate_ap:
            report.append(f"Video: {case['name']}")
            report.append(f"  Frame AP: {case['frame_accuracy']:.4f}")
            report.append(f"  IoU Score: {case['iou']:.4f}")
            report.append(f"  True Segments: {case['num_true_segments']}")
            report.append(f"  Predicted Segments: {case['num_pred_segments']}")

            self._visualize_localisation_case(
                case['predictions'],
                case['frame_labels'],
                case['name'],
                os.path.join(save_dir, 'worst_frame_ap_localisation'),
                title_suffix="(Worst Non-hate - Frame AP)",
                metrics=case,
                case_type='worst_non_hate_ap'
            )

        report.append("\n=== tIoU Analysis ===")

        report.append("\n=== Best Hate Video Cases (最高tIoU) ===")
        for case in best_hate_iou:
            report.append(f"Video: {case['name']}")
            report.append(f"  IoU Score: {case['iou']:.4f}")
            report.append(f"  Frame AP: {case['frame_accuracy']:.4f}")
            report.append(f"  True Segments: {case['num_true_segments']}")
            report.append(f"  Predicted Segments: {case['num_pred_segments']}")

            self._visualize_localisation_case(
                case['predictions'],
                case['frame_labels'],
                case['name'],
                os.path.join(save_dir, 'best_tiou_localisation'),
                title_suffix="(Best Hate - tIoU)",
                metrics=case,
                case_type='best_hate_iou'
            )

        report.append("\n=== Worst Hate Video Cases (最低tIoU) ===")
        for case in worst_hate_iou:
            report.append(f"Video: {case['name']}")
            report.append(f"  IoU Score: {case['iou']:.4f}")
            report.append(f"  Frame AP: {case['frame_accuracy']:.4f}")
            report.append(f"  True Segments: {case['num_true_segments']}")
            report.append(f"  Predicted Segments: {case['num_pred_segments']}")

            self._visualize_localisation_case(
                case['predictions'],
                case['frame_labels'],
                case['name'],
                os.path.join(save_dir, 'worst_tiou_localisation'),
                title_suffix="(Worst Hate - tIoU)",
                metrics=case,
                case_type='worst_hate_iou'
            )

        report.append("\n=== Best Non-hate Video Cases (最高tIoU) ===")
        for case in best_non_hate_iou:
            report.append(f"Video: {case['name']}")
            report.append(f"  IoU Score: {case['iou']:.4f}")
            report.append(f"  Frame AP: {case['frame_accuracy']:.4f}")
            report.append(f"  True Segments: {case['num_true_segments']}")
            report.append(f"  Predicted Segments: {case['num_pred_segments']}")

            self._visualize_localisation_case(
                case['predictions'],
                case['frame_labels'],
                case['name'],
                os.path.join(save_dir, 'best_tiou_localisation'),
                title_suffix="(Best Non-hate - tIoU)",
                metrics=case,
                case_type='best_non_hate_iou'
            )

        report.append("\n=== Worst Non-hate Video Cases (最低tIoU) ===")
        for case in worst_non_hate_iou:
            report.append(f"Video: {case['name']}")
            report.append(f"  IoU Score: {case['iou']:.4f}")
            report.append(f"  Frame AP: {case['frame_accuracy']:.4f}")
            report.append(f"  True Segments: {case['num_true_segments']}")
            report.append(f"  Predicted Segments: {case['num_pred_segments']}")

            self._visualize_localisation_case(
                case['predictions'],
                case['frame_labels'],
                case['name'],
                os.path.join(save_dir, 'worst_tiou_localisation'),
                title_suffix="(Worst Non-hate - tIoU)",
                metrics=case,
                case_type='worst_non_hate_iou'
            )

        report.append("\n=== Multi-segment Cases (多个hate segments) ===")
        multi_segment = sorted([v for v in video_info if v['num_true_segments'] > 1],
                             key=lambda x: x['iou'], reverse=True)[:5]
        for case in multi_segment:
            report.append(f"Video: {case['name']}")
            report.append(f"  Number of True Segments: {case['num_true_segments']}")
            report.append(f"  Number of Predicted Segments: {case['num_pred_segments']}")
            report.append(f"  IoU Score: {case['iou']:.4f}")

            self._visualize_localisation_case(
                case['predictions'],
                case['frame_labels'],
                case['name'],
                save_dir,
                title_suffix="(Multi-segment)",
                metrics=case,
                case_type='multi'
            )

        report.append("\n=== High Confidence Cases (高置信预测) ===")
        high_conf = sorted([v for v in video_info if v['pred_confidence'] > 0.4],
                          key=lambda x: abs(x['frame_accuracy'] - 0.5), reverse=True)[:5]
        for case in high_conf:
            report.append(f"Video: {case['name']}")
            report.append(f"  Prediction Confidence: {case['pred_confidence']:.4f}")
            report.append(f"  Frame Accuracy: {case['frame_accuracy']:.4f}")
            report.append(f"  IoU Score: {case['iou']:.4f}")

            self._visualize_localisation_case(
                case['predictions'],
                case['frame_labels'],
                case['name'],
                save_dir,
                title_suffix="(High Confidence)",
                metrics=case,
                case_type='high_conf'
            )

        report_path = os.path.join(save_dir, 'localisation_analysis_report.txt')
        with open(report_path, 'w') as f:
            f.write('\n'.join(report))

        print(f"  分析报告已保存到: {report_path}")

    def _calculate_iou(self, pred_mask, true_mask):
        intersection = np.logical_and(pred_mask, true_mask).sum()
        union = np.logical_or(pred_mask, true_mask).sum()
        return intersection / union if union > 0 else 0

    def _find_segments(self, mask):
        segments = []
        start = None

        for i, val in enumerate(mask):
            if val and start is None:
                start = i
            elif not val and start is not None:
                segments.append((start, i))
                start = None

        if start is not None:
            segments.append((start, len(mask)))

        return segments

    def _visualize_localisation_case(self, predictions, frame_labels, video_name, save_dir, title_suffix="",
                                   metrics=None, case_type=""):
        plt.figure(figsize=(15, 6))

        gs = plt.GridSpec(2, 1, height_ratios=[4, 1])

        ax1 = plt.subplot(gs[0])

        for start, end in self._find_segments(frame_labels == 1):
            ax1.axvspan(start, end, color='red' if metrics['true_label'] == 1 else 'blue', alpha=0.1,
                       label='Ground Truth (Hate)' if metrics['true_label'] == 1 else 'Ground Truth (Non-hate)'
                       if start == 0 else None)

        ax1.plot(predictions, label='Frame Predictions', color='blue')
        ax1.axhline(y=0.5, color='r', linestyle='--', label='Decision Boundary')

        ax1.set_title(f'Localisation Analysis - {video_name} {title_suffix}')
        ax1.set_xlabel('Frame Index')
        ax1.set_ylabel('Prediction Score')
        ax1.legend()
        ax1.grid(True)

        if metrics:
            ax2 = plt.subplot(gs[1])
            ax2.axis('off')

            metrics_text = []
            metrics_text.append(f"Type: {'Hate' if metrics['true_label'] == 1 else 'Non-hate'}")
            if 'frame_accuracy' in metrics:
                metrics_text.append(f'Frame AP: {metrics["frame_accuracy"]:.4f}')
            if 'iou' in metrics:
                metrics_text.append(f'IoU: {metrics["iou"]:.4f}')
            if 'num_true_segments' in metrics:
                metrics_text.append(f'True Segments: {metrics["num_true_segments"]}')
            if 'num_pred_segments' in metrics:
                metrics_text.append(f'Pred Segments: {metrics["num_pred_segments"]}')
            if 'pred_confidence' in metrics:
                metrics_text.append(f'Confidence: {metrics["pred_confidence"]:.4f}')

            ax2.text(0.5, 0.5, ' | '.join(metrics_text),
                    horizontalalignment='center',
                    verticalalignment='center',
                    transform=ax2.transAxes,
                    fontsize=10,
                    bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))

        plt.tight_layout()

        case_type_str = {
            'best_hate_ap': 'best_hate_ap',
            'worst_hate_ap': 'worst_hate_ap',
            'best_non_hate_ap': 'best_non_hate_ap',
            'worst_non_hate_ap': 'worst_non_hate_ap',
            'best_hate_iou': 'best_hate_iou',
            'worst_hate_iou': 'worst_hate_iou',
            'best_non_hate_iou': 'best_non_hate_iou',
            'worst_non_hate_iou': 'worst_non_hate_iou',
            'multi': 'multi_segment',
            'high_conf': 'high_confidence'
        }.get(case_type, '')

        save_path = os.path.join(save_dir, f'{video_name}_{case_type_str}_localisation.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

    def _generate_error_analysis_report(self, error_cases, save_dir):
        total_errors = len(error_cases)
        false_positives = sum(1 for case in error_cases if case['pred_label'] == 1 and case['true_label'] == 0)
        false_negatives = sum(1 for case in error_cases if case['pred_label'] == 0 and case['true_label'] == 1)

        modality_norms = {
            'video': [case['video_feature_norm'] for case in error_cases],
            'audio': [case['audio_feature_norm'] for case in error_cases],
            'text': [case['text_feature_norm'] for case in error_cases]
        }

        if 'attention_patterns' in error_cases[0]:
            attention_patterns = np.array([case['attention_patterns'] for case in error_cases])
            avg_attention = attention_patterns.mean(axis=0)
        else:
            avg_attention = None

        report = {
            'basic_stats': {
                'total_errors': total_errors,
                'false_positives': false_positives,
                'false_negatives': false_negatives,
                'fp_rate': false_positives / total_errors,
                'fn_rate': false_negatives / total_errors
            },
            'modality_analysis': {
                modality: {
                    'mean_norm': float(np.mean(norms)),
                    'std_norm': float(np.std(norms))
                }
                for modality, norms in modality_norms.items()
            }
        }

        if avg_attention is not None:
            report['attention_analysis'] = {
                'average_attention': avg_attention.tolist(),
                'modality_importance': ['video', 'audio', 'text']
            }

        report_file = os.path.join(save_dir, 'error_analysis_report.json')
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2)
