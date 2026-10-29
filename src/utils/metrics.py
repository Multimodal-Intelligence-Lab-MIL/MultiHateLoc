import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score, average_precision_score, f1_score
from typing import Dict, List, Union, Tuple
import torch
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score
from tqdm import tqdm

class MetricCalculator_WeaklySupervised:
    def __init__(self, config=None):
        self.config = config
        self.reset()

    def reset(self):
        self.video_results = {
            'predictions': [],
            'labels': [],
            'names': []
        }
        self.frame_results = {
            'predictions': [],
            'labels': [],
            'masks': [],
            'names': []
        }

        self.frame_results_hate = {
            'predictions': [],
            'labels': [],
            'masks': [],
            'names': []
        }

    def _to_numpy(self, tensor):
        return tensor.detach().cpu().numpy() if isinstance(tensor, torch.Tensor) else tensor

    def _aggregate_video_predictions(self, predictions, mask, method='top_k_adaptive'):
        valid_preds = predictions[mask]

        if method == 'max':
            return np.max(valid_preds)
        elif method == 'mean':
            return np.mean(valid_preds)
        elif method == 'top_k_adaptive':
            k = max(1, len(valid_preds) // self.config.loss.k_adaptive)
            return np.mean(np.sort(valid_preds.flatten())[-k:])
        elif method == 'top_k':
            k = min(self.config.loss.k, len(valid_preds))
            return np.mean(np.sort(valid_preds.reshape(-1))[-k:])
        else:
            raise ValueError(f"Unsupported pooling method: {method}")

    def calculate_video_level_metrics(self, predictions, video_labels, masks, config=None):
        predictions = self._to_numpy(predictions)
        if len(predictions.shape) == 3 and predictions.shape[-1] == 1:
            predictions = predictions.squeeze(-1)
        video_labels = self._to_numpy(video_labels)
        masks = self._to_numpy(masks)

        metrics = {}
        pooling_methods = self.config.evaluation.metrics.mil_pooling_method if hasattr(self.config.evaluation.metrics, 'mil_pooling_method') else ['max', 'mean', 'top_k_adaptive']

        if isinstance(pooling_methods, str):
            method = pooling_methods
            video_preds = []
            for pred, mask in zip(predictions, masks):
                video_pred = self._aggregate_video_predictions(pred, mask, method)
                video_preds.append(video_pred)
            video_preds = np.array(video_preds)

            metrics.update({
                f'video_{method}_auc': roc_auc_score(video_labels, video_preds),
                f'video_{method}_ap': average_precision_score(video_labels, video_preds),
                f'video_{method}_acc': accuracy_score(video_labels, video_preds > 0.5)
            })
        else:
            for method in pooling_methods:
                video_preds = []
                for pred, mask in zip(predictions, masks):
                    video_pred = self._aggregate_video_predictions(pred, mask, method)
                    video_preds.append(video_pred)
                video_preds = np.array(video_preds)

                try:
                    auc = roc_auc_score(video_labels, video_preds)
                except ValueError:
                    auc = 0.0
                try:
                    ap = average_precision_score(video_labels, video_preds)
                except ValueError:
                    ap = 0.0
                acc = accuracy_score(video_labels, video_preds > 0.5)

                metrics.update({
                    f'video_{method}_auc': auc,
                    f'video_{method}_ap': ap,
                    f'video_{method}_acc': acc
                })
        return metrics

    def calculate_frame_level_metrics(self, predictions, frame_labels, masks, video_labels=None, config=None):
        predictions = self._to_numpy(predictions).squeeze(-1)
        frame_labels = self._to_numpy(frame_labels)
        masks = self._to_numpy(masks)
        if video_labels is not None:
            video_labels = self._to_numpy(video_labels)

        valid_preds = []
        valid_labels = []
        for pred, label, mask in zip(predictions, frame_labels, masks):
            valid_preds.append(pred[mask])
            valid_labels.append(label[mask])

        all_valid_preds = np.concatenate(valid_preds)
        all_valid_labels = np.concatenate(valid_labels)

        try:
            auc = roc_auc_score(all_valid_labels, all_valid_preds)
        except ValueError:
            auc = 0.0
        try:
            overall_ap = average_precision_score(all_valid_labels, all_valid_preds)
        except ValueError:
            overall_ap = 0.0
        acc = accuracy_score(all_valid_labels, all_valid_preds > 0.5)

        metrics = {
            'frame_auc': auc,
            'frame_ap': overall_ap,
            'frame_acc': acc
        }

        if video_labels is not None:
            hate_video_aps = []
            for pred, label, mask, video_label in zip(predictions, frame_labels, masks, video_labels):
                if video_label == 1:
                    valid_pred = pred[mask]
                    valid_label = label[mask]
                    try:
                        video_ap = average_precision_score(valid_label, valid_pred)
                        hate_video_aps.append(video_ap)
                    except ValueError:
                        continue

            if hate_video_aps:
                metrics['frame_ap_hate'] = np.mean(hate_video_aps)
            else:
                metrics['frame_ap_hate'] = 0.0

        return metrics

    def evaluate_batch(self, predictions, video_labels, frame_labels, masks, video_names=None):
        batch_video_metrics = self.calculate_video_level_metrics(predictions,
                                                            video_labels,
                                                            masks,
                                                            self.config
                                                            )

        batch_frame_metrics = self.calculate_frame_level_metrics(predictions,
                                                           frame_labels,
                                                           masks,
                                                           video_labels,
                                                           self.config
                                                           )

        predictions = self._to_numpy(predictions).squeeze(-1)
        video_labels = self._to_numpy(video_labels)
        frame_labels = self._to_numpy(frame_labels)
        masks = self._to_numpy(masks)

        for i in range(len(predictions)):
            self.video_results['predictions'].append(
                self._aggregate_video_predictions(
                    predictions[i],
                    masks[i],
                    self.config.loss.pooling_method
                )
            )

            self.video_results['labels'].append(video_labels[i])
            self.video_results['names'].append(video_names[i] if video_names else f"video_{i}")

            valid_mask = masks[i]
            self.frame_results['predictions'].extend(predictions[i][valid_mask])
            self.frame_results['labels'].extend(frame_labels[i][valid_mask])
            self.frame_results['masks'].append(valid_mask)
            self.frame_results['names'].append(video_names[i] if video_names else f"video_{i}")

            if video_labels[i] == 1:
                self.frame_results_hate['predictions'].extend(predictions[i][valid_mask])
                self.frame_results_hate['labels'].extend(frame_labels[i][valid_mask])
                self.frame_results_hate['masks'].append(valid_mask)
                self.frame_results_hate['names'].append(video_names[i] if video_names else f"video_{i}")

        return batch_video_metrics, batch_frame_metrics

    def evaluate_epoch(self):
        video_predictions = np.array(self.video_results['predictions'])
        video_labels = np.array(self.video_results['labels'])
        frame_predictions = np.array(self.frame_results['predictions'])
        frame_labels = np.array(self.frame_results['labels'])

        frame_predictions_hate = np.array(self.frame_results_hate['predictions'])
        frame_labels_hate = np.array(self.frame_results_hate['labels'])

        epoch_metrics = {}

        epoch_metrics.update({
            'video_auc': roc_auc_score(video_labels, video_predictions),
            'video_ap': average_precision_score(video_labels, video_predictions),
            'video_acc': accuracy_score(video_labels, video_predictions > 0.5),
            'frame_auc': roc_auc_score(frame_labels, frame_predictions),
            'frame_ap': average_precision_score(frame_labels, frame_predictions),
            'frame_acc': accuracy_score(frame_labels, frame_predictions > 0.5),
            'frame_auc_hate': roc_auc_score(frame_labels_hate, frame_predictions_hate),
            'frame_ap_hate': average_precision_score(frame_labels_hate, frame_predictions_hate),
            'frame_acc_hate': accuracy_score(frame_labels_hate, frame_predictions_hate > 0.5)
        })

        return epoch_metrics


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
