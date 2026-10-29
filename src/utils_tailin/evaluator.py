import numpy as np
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import os
from datetime import datetime
from tqdm import tqdm

class EnhancedVideoEvaluator:
    def __init__(self, model=None, device=None, threshold=0.5, k_adaptive=3,
                 frame_labels_path=None,
                 aggregation_methods=None):
        self.model = model
        self.device = device
        self.threshold = threshold
        self.frame_labels_dict = None
        if frame_labels_path:
            self.frame_labels_dict = np.load(frame_labels_path, allow_pickle=True).item()
        self.reset()

        self.k_adaptive = k_adaptive

    def reset(self):
        self.results = {}

        self.video_false_positives = []
        self.video_false_negatives = []

        self.frame_errors = {}

    def evaluate_video(self, features, video_label, video_name):
        try:
            self.model.eval()
            with torch.no_grad():
                if self.model is not None:
                    self.model = self.model.to(self.device)

                features = features.to(self.device)
                if isinstance(video_label, torch.Tensor):
                    video_label = video_label.to(self.device)

                segment_scores = self.model(features.unsqueeze(0))

                segment_scores = segment_scores.squeeze(0).cpu().numpy()
                if isinstance(video_label, torch.Tensor):
                    video_label = video_label.cpu().numpy()

                video_name_clean = video_name.replace('_vit', '')
                frame_labels = self.frame_labels_dict.get(video_name_clean, None)

                if frame_labels is None:
                    print(f"Warning: No frame labels found for video {video_name_clean}")
                    return None

                min_len = min(len(segment_scores), len(frame_labels))
                segment_scores = segment_scores[:min_len]
                frame_labels = frame_labels[:min_len]

                self.results[video_name] = {
                    'segment_scores': segment_scores,
                    'frame_labels': frame_labels,
                    'video_label': video_label,
                    'video_name': video_name
                }

                return self.results[video_name]

        except Exception as e:
            print(f"Error evaluating video {video_name}: {str(e)}")
            return None

    def evaluate_batch(self, batch_features, batch_labels, batch_masks=None, batch_video_names=None):
        metrics = {}
        for i in range(len(batch_features)):
            result = self.evaluate_video(
                batch_features[i],
                batch_labels[i],
                batch_video_names[i] if batch_video_names else f"video_{i}"
            )
            if result:
                batch_metrics = self._calculate_metrics(
                    [result['video_label']],
                    [np.max(result['segment_scores'])],
                    [result['video_name']],
                    'batch'
                )

                metrics[result['video_name']] = batch_metrics
        return metrics

    def evaluate_dataset(self, dataloader, print_results=False):
        self.reset()

        for batch in tqdm(dataloader, desc="Evaluating"):
            if isinstance(batch, (tuple, list)):
                features, masks, labels, video_names = batch
            else:
                features = batch['features']
                labels = batch['label']
                video_names = batch['video_name']
                masks = batch.get('masks', None)

            for i in range(len(features)):
                result = self.evaluate_video(
                    features[i],
                    labels[i],
                    video_names[i] if video_names else f"video_{i}"
                )

        return self.compute_metrics(print_results=print_results)

    def compute_metrics(self, level='both', print_results=False):
        metrics = {}

        if level in ['video', 'both']:
            video_scores = {
                'max': [],
                'avg': [],
                'topk': []
            }
            video_labels = []
            video_names = []

            if print_results:
                print("\nVideo-level Score Comparison:")
                print("=" * 90)
                print(f"{'Video Name':<30} {'Max':>10} {'Avg':>10} {'TopK':>10} {'Label':>10}")
                print("-" * 90)

            for result in self.results.values():
                scores = result['segment_scores']

                score_max = np.max(scores)
                score_avg = np.mean(scores)
                k = max(1, len(scores) // self.k_adaptive)
                score_topk = np.mean(np.sort(scores.flatten())[-k:])

                video_scores['max'].append(score_max)
                video_scores['avg'].append(score_avg)
                video_scores['topk'].append(score_topk)
                video_labels.append(result['video_label'])
                video_names.append(result['video_name'])

                if print_results:
                    print(f"{result['video_name']:<30} {score_max:>10.3f} {score_avg:>10.3f} "
                          f"{score_topk:>10.3f} {result['video_label']:>10}")

            if print_results:
                print("=" * 90)

            for method in video_scores:
                method_metrics = self._calculate_metrics(
                    video_labels,
                    video_scores[method],
                    video_names,
                    f'video_{method}'
                )
                metrics.update(method_metrics)

            if print_results:
                print("\nMetrics Comparison:")
                print("-" * 50)
                print(f"Method    {'ROC_AUC':>10} {'AP':>10} {'Acc':>10}")
                print("-" * 50)
                for method in ['max', 'avg', 'topk']:
                    print(f"{method:<8} {metrics[f'video_{method}_roc_auc']:>10.3f} "
                          f"{metrics[f'video_{method}_ap']:>10.3f} "
                          f"{metrics[f'video_{method}_accuracy']:>10.3f}")
                print("-" * 50)

        if level in ['frame', 'both']:
            all_scores = []
            all_labels = []
            frame_identifiers = []
            frame_video_names = []

            for result in self.results.values():
                all_scores.extend(result['segment_scores'])
                all_labels.extend(result['frame_labels'])
                frame_identifiers.extend([f"{result['video_name']}_frame_{i:d}" for i in range(len(result['segment_scores']))])

            frame_metrics = self._calculate_metrics(all_labels, all_scores, frame_identifiers, 'frame')
            metrics.update(frame_metrics)

        return metrics

    def _calculate_metrics(self, labels, scores, names='', prefix=''):
        labels = np.array(labels)
        scores = np.array(scores)

        fpr, tpr, _ = roc_curve(labels, scores)
        roc_auc = auc(fpr, tpr)

        precision, recall, _ = precision_recall_curve(labels, scores)
        ap = average_precision_score(labels, scores)

        predictions = (scores >= self.threshold).astype(int)
        accuracy = (predictions == labels).mean()

        if isinstance(names, list):
            if prefix.startswith('video'):
                for pred, label, name in zip(predictions, labels, names):
                    if pred == 1 and label == 0:
                        self.video_false_positives.append(name)
                    elif pred == 0 and label == 1:
                        self.video_false_negatives.append(name)
            elif prefix == 'frame':
                for pred, label, frame_id in zip(predictions, labels, names):
                    video_name = frame_id.split('_frame')[0]
                    frame_num = int(frame_id.split('_frame_')[1])

                    if video_name not in self.frame_errors:
                        self.frame_errors[video_name] = {
                            'false_positives': [],
                            'false_negatives': []
                        }

                    if pred == 1 and label == 0:
                        self.frame_errors[video_name]['false_positives'].append(frame_num)
                    elif pred == 0 and label == 1:
                        self.frame_errors[video_name]['false_negatives'].append(frame_num)

        return {
            f'{prefix}_fpr': fpr,
            f'{prefix}_tpr': tpr,
            f'{prefix}_roc_auc': roc_auc,
            f'{prefix}_precision': precision,
            f'{prefix}_recall': recall,
            f'{prefix}_ap': ap,
            f'{prefix}_accuracy': accuracy
        }

    def plot_metrics(self, metrics, save_dir=None, title=''):
        plt.figure(figsize=(20, 15))

        plt.subplot(231)
        for method in ['max', 'avg', 'topk']:
            plt.plot(metrics[f'video_{method}_fpr'],
                    metrics[f'video_{method}_tpr'],
                    label=f'{method} (AUC = {metrics[f"video_{method}_roc_auc"]:.3f})')
        plt.plot([0, 1], [0, 1], 'k--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Video-level ROC Comparison')
        plt.legend()

        plt.subplot(232)
        for method in ['max', 'avg', 'topk']:
            plt.plot(metrics[f'video_{method}_recall'],
                    metrics[f'video_{method}_precision'],
                    label=f'{method} (AP = {metrics[f"video_{method}_ap"]:.3f})')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Video-level PR Comparison')
        plt.legend()

        plt.subplot(233)
        plt.plot(metrics['frame_fpr'], metrics['frame_tpr'],
                label=f'Frame ROC (AUC = {metrics["frame_roc_auc"]:.3f})')
        plt.plot([0, 1], [0, 1], 'k--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Frame-level ROC')
        plt.legend()

        plt.subplot(234)
        plt.plot(metrics['frame_recall'], metrics['frame_precision'],
                label=f'Frame PR (AP = {metrics["frame_ap"]:.3f})')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Frame-level PR Curve')
        plt.legend()

        plt.tight_layout()

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, f'evaluation_metrics{title}.png')
            plt.savefig(save_path)
            print(f"Metrics plot saved to {save_path}")

        plt.close()

    def save_results(self, save_dir):
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        save_path = os.path.join(save_dir, f'evaluation_results_{timestamp}')
        os.makedirs(save_path, exist_ok=True)

        metrics = self.compute_metrics()
        metrics_file = os.path.join(save_path, f'metrics_{timestamp}.txt')
        with open(metrics_file, 'w') as f:
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    f.write(f"{key}: {value:.4f}\n")

        error_file = os.path.join(save_path, f'error_cases_{timestamp}.txt')
        with open(error_file, 'w') as f:
            f.write("Error Cases Analysis\n")
            f.write("==================\n")
            f.write("Label Definition:\n")
            f.write("- 0: Non-hate content\n")
            f.write("- 1: Hate content\n\n")
            f.write("Error Types:\n")
            f.write("- False Positives (FP): Model predicted hate (1) when it's actually non-hate (0)\n")
            f.write("- False Negatives (FN): Model predicted non-hate (0) when it's actually hate (1)\n")
            f.write("\n" + "="*50 + "\n\n")

            f.write("=== Video-Level Error Cases ===\n")
            f.write("\nFalse Positives (Incorrectly labeled as hate):\n")
            for case in self.video_false_positives:
                f.write(f"{case}\n")
            f.write("\nFalse Negatives (Missed hate content):\n")
            for case in self.video_false_negatives:
                f.write(f"{case}\n")

            f.write("\n\n=== Frame-Level Error Cases ===\n")
            for video_name, errors in self.frame_errors.items():
                f.write(f"\nVideo: {video_name}\n")
                f.write("False Positive Frames (Frames incorrectly labeled as hate): ")
                f.write(f"{sorted(errors['false_positives'])}\n")
                f.write("False Negative Frames (Frames with missed hate content): ")
                f.write(f"{sorted(errors['false_negatives'])}\n")

        self.plot_metrics(metrics, save_path, title=f'_{timestamp}')

        print(f"Results saved at {timestamp}:")
        print(f"- Metrics: {metrics_file}")
        print(f"- Error cases: {error_file}")
        print(f"- Plots: {save_path}/evaluation_metrics_{timestamp}.png")
