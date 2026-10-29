import torch
import torch.nn as nn
import torch.nn.functional as F


from src.loss_exp.contrastive_loss import BasicContrastiveLoss, MultiModalContrastiveLoss

def mil_pooling(frame_scores, method='max'):
    if method == 'max':
        return torch.max(frame_scores)
    elif method == 'mean':
        return torch.mean(frame_scores)
    else:
        raise ValueError("Unsupported pooling method: choose 'max' or 'mean'")

def mil_top_k(frame_scores, mask, pooling_method='top_k_adaptive', k=None):
    video_scores = []
    for i in range(frame_scores.size(0)):
        valid_scores = frame_scores[i][mask[i]].squeeze(-1)

        k_max = max(1, len(valid_scores) // 3)

        if k is not None:
            k_small = min(k, valid_scores.size(0))
        else:
            k_small = k_max

        top_k_scores, _ = torch.topk(valid_scores, k=k_max)

        video_score = top_k_scores.mean()
        video_scores.append(video_score)

    return torch.stack(video_scores)

def mil_loss(frame_scores, video_label, mask=None, pooling_method='top_k_adaptive', k_adaptive=3):
    video_scores = []
    for i in range(frame_scores.size(0)):
        valid_scores = frame_scores[i][mask[i]].squeeze(-1)

        if pooling_method == 'max':
            video_score = valid_scores.max()
        elif pooling_method == 'mean':
            video_score = valid_scores.mean()
        elif pooling_method == 'top_k_adaptive':
            k_max = max(1, len(valid_scores) // k_adaptive)

            top_k_scores, _ = torch.topk(valid_scores, k=k_max)

            video_score = top_k_scores.mean()

        elif pooling_method == 'top_k':
            k_small = min(k_adaptive, valid_scores.size(0))

            top_k_scores, _ = torch.topk(valid_scores, k=k_small)

            video_score = top_k_scores.mean()

        else:
            raise ValueError("Unsupported pooling method: choose 'max'，'mean'，'top_k', 'top_k_adaptive'")

        video_scores.append(video_score)

    video_scores = torch.stack(video_scores)

    loss = F.binary_cross_entropy(video_scores, video_label)

    return loss


class MILLoss(nn.Module):
    def __init__(self, pooling_method='top_k_adaptive', k_adaptive=3):
        super(MILLoss, self).__init__()
        self.pooling_method = pooling_method
        self.k_adaptive = k_adaptive

    def forward(self, frame_scores, video_label, mask=None):
        video_scores = []
        for i in range(frame_scores.size(0)):
            if mask is not None:
                valid_scores = frame_scores[i][mask[i]].squeeze(-1)
            else:
                valid_scores = frame_scores[i].squeeze(-1)

            if self.pooling_method == 'max':
                video_score = valid_scores.max()
            elif self.pooling_method == 'mean':
                video_score = valid_scores.mean()
            elif self.pooling_method == 'top_k_adaptive':
                k_max = max(1, len(valid_scores) // self.k_adaptive)

                top_k_scores, _ = torch.topk(valid_scores, k=k_max)

                video_score = top_k_scores.mean()
            elif self.pooling_method == 'top_k':
                k_small = min(self.k_adaptive, valid_scores.size(0))

                top_k_scores, _ = torch.topk(valid_scores, k=k_small)

                video_score = top_k_scores.mean()
            else:
                raise ValueError("Unsupported pooling method: choose 'max', 'mean', 'top_k', 'top_k_adaptive'")

            video_scores.append(video_score)

        video_scores = torch.stack(video_scores)
        self.video_scores = video_scores

        return F.binary_cross_entropy(video_scores, video_label)

    def get_mil_video_level_score(self):
        return self.video_scores


class TemporalSmoothLoss(nn.Module):
    def __init__(self, smooth_type='l1', window_size=3):
        super(TemporalSmoothLoss, self).__init__()
        self.smooth_type = smooth_type
        self.window_size = window_size

    def forward(self, frame_scores, mask=None):
        batch_size = frame_scores.size(0)
        smooth_losses = []

        for i in range(batch_size):
            if mask is not None:
                valid_scores = frame_scores[i][mask[i]].squeeze(-1)
            else:
                valid_scores = frame_scores[i].squeeze(-1)

            if len(valid_scores) <= 2:
                smooth_losses.append(torch.tensor(0.0, device=frame_scores.device))
                continue

            first_order_diff = valid_scores[1:] - valid_scores[:-1]

            second_order_diff = first_order_diff[1:] - first_order_diff[:-1]

            window_losses = []
            for j in range(len(valid_scores) - self.window_size + 1):
                window = valid_scores[j:j + self.window_size]
                window_diff = window[1:] - window[:-1]
                if self.smooth_type == 'l1':
                    window_loss = torch.abs(window_diff).mean()
                else:
                    window_loss = (window_diff ** 2).mean()
                window_losses.append(window_loss)

            if self.smooth_type == 'l1':
                first_order_loss = torch.abs(first_order_diff).mean()
                second_order_loss = torch.abs(second_order_diff).mean()
                window_loss = torch.stack(window_losses).mean() if window_losses else torch.tensor(0.0, device=frame_scores.device)
            else:
                first_order_loss = (first_order_diff ** 2).mean()
                second_order_loss = (second_order_diff ** 2).mean()
                window_loss = torch.stack(window_losses).mean() if window_losses else torch.tensor(0.0, device=frame_scores.device)

            total_loss = first_order_loss + 0.5 * second_order_loss + 0.3 * window_loss
            smooth_losses.append(total_loss)

        return torch.stack(smooth_losses).mean()


class TemporalSmoothLossBasic(nn.Module):
    def __init__(self, smooth_type='l1'):
        super(TemporalSmoothLossBasic, self).__init__()
        self.smooth_type = smooth_type

    def forward(self, frame_scores, mask=None):
        batch_size = frame_scores.size(0)
        smooth_losses = []

        for i in range(batch_size):
            if mask is not None:
                valid_scores = frame_scores[i][mask[i]].squeeze(-1)
            else:
                valid_scores = frame_scores[i].squeeze(-1)

            if len(valid_scores) <= 1:
                smooth_losses.append(torch.tensor(0.0, device=frame_scores.device))
                continue

            first_order_diff = valid_scores[1:] - valid_scores[:-1]

            if self.smooth_type == 'l1':
                loss = torch.abs(first_order_diff).mean()
            else:
                loss = (first_order_diff ** 2).mean()

            smooth_losses.append(loss)

        return torch.stack(smooth_losses).mean()


class TemporalSmoothLossV1(nn.Module):
    def __init__(self, smooth_type='l1', window_size=3):
        super(TemporalSmoothLossV1, self).__init__()
        self.smooth_type = smooth_type
        self.window_size = window_size

    def forward(self, frame_scores, mask=None):
        batch_size = frame_scores.size(0)
        smooth_losses = []

        for i in range(batch_size):
            if mask is not None:
                valid_scores = frame_scores[i][mask[i]].squeeze(-1)
            else:
                valid_scores = frame_scores[i].squeeze(-1)

            if len(valid_scores) <= 2:
                smooth_losses.append(torch.tensor(0.0, device=frame_scores.device))
                continue

            first_order_diff = valid_scores[1:] - valid_scores[:-1]

            second_order_diff = first_order_diff[1:] - first_order_diff[:-1]

            window_losses = []
            for j in range(len(valid_scores) - self.window_size + 1):
                window = valid_scores[j:j + self.window_size]
                window_diff = window[1:] - window[:-1]
                if self.smooth_type == 'l1':
                    window_loss = torch.abs(window_diff).mean()
                else:
                    window_loss = (window_diff ** 2).mean()
                window_losses.append(window_loss)

            if self.smooth_type == 'l1':
                first_order_loss = torch.abs(first_order_diff).mean()
                second_order_loss = torch.abs(second_order_diff).mean()
                window_loss = torch.stack(window_losses).mean() if window_losses else torch.tensor(0.0, device=frame_scores.device)
            else:
                first_order_loss = (first_order_diff ** 2).mean()
                second_order_loss = (second_order_diff ** 2).mean()
                window_loss = torch.stack(window_losses).mean() if window_losses else torch.tensor(0.0, device=frame_scores.device)

            total_loss = first_order_loss + 0.5 * second_order_loss + 0.3 * window_loss
            smooth_losses.append(total_loss)

        return torch.stack(smooth_losses).mean()


class TemporalSmoothLossV2(nn.Module):
    def __init__(self, smooth_type='l1', window_size=5):
        super(TemporalSmoothLossV2, self).__init__()
        self.smooth_type = smooth_type
        self.window_size = window_size

    def forward(self, frame_scores, mask=None):
        batch_size = frame_scores.size(0)
        smooth_losses = []

        for i in range(batch_size):
            if mask is not None:
                valid_scores = frame_scores[i][mask[i]].squeeze(-1)
            else:
                valid_scores = frame_scores[i].squeeze(-1)

            if len(valid_scores) <= 2:
                smooth_losses.append(torch.tensor(0.0, device=frame_scores.device))
                continue

            first_order_diff = valid_scores[1:] - valid_scores[:-1]

            second_order_diff = first_order_diff[1:] - first_order_diff[:-1]

            window_losses = []
            for j in range(len(valid_scores) - self.window_size + 1):
                window = valid_scores[j:j + self.window_size]
                window_diff = window[1:] - window[:-1]
                if self.smooth_type == 'l1':
                    window_loss = torch.abs(window_diff).mean()
                else:
                    window_loss = (window_diff ** 2).mean()
                window_losses.append(window_loss)

            threshold = 0.3
            large_gaps = F.relu(torch.abs(first_order_diff) - threshold)
            neighbor_loss = large_gaps.mean()

            if self.smooth_type == 'l1':
                first_order_loss = torch.abs(first_order_diff).mean()
                second_order_loss = torch.abs(second_order_diff).mean()
                window_loss = torch.stack(window_losses).mean() if window_losses else torch.tensor(0.0, device=frame_scores.device)
            else:
                first_order_loss = (first_order_diff ** 2).mean()
                second_order_loss = (second_order_diff ** 2).mean()
                window_loss = torch.stack(window_losses).mean() if window_losses else torch.tensor(0.0, device=frame_scores.device)

            total_loss = (
                0.3 * first_order_loss +
                0.3 * second_order_loss +
                0.2 * window_loss +
                0.2 * neighbor_loss
            )
            smooth_losses.append(total_loss)

        return torch.stack(smooth_losses).mean()


class MILTemporalSmoothLoss(nn.Module):
    def __init__(self, pooling_method='top_k_adaptive', k_adaptive=3,
                 smooth_type='l1', temporal_smooth_weight=0.5, writer=None):
        super(MILTemporalSmoothLoss, self).__init__()
        self.mil_loss = MILLoss(pooling_method, k_adaptive)
        self.temporal_smooth_loss = TemporalSmoothLoss(smooth_type)
        self.temporal_smooth_weight = temporal_smooth_weight
        self.writer = writer
        self.step = 0

    def forward(self, frame_scores, video_label, mask=None, mode='train'):
        mil_loss = self.mil_loss(frame_scores, video_label, mask)

        smooth_loss = self.temporal_smooth_loss(frame_scores, mask)

        total_loss = mil_loss + self.temporal_smooth_weight * smooth_loss

        if self.writer is not None:
            prefix = f'{mode}/'
            self.writer.add_scalar(f'{prefix}loss/mil', mil_loss.item(), self.step)
            self.writer.add_scalar(f'{prefix}loss/smooth', smooth_loss.item(), self.step)
            self.step += 1

        return total_loss


class MILTemporalSmoothLossBasic(nn.Module):
    def __init__(self, pooling_method='top_k_adaptive', k_adaptive=3,
                 smooth_type='l1', temporal_smooth_weight=0.1, writer=None):
        super(MILTemporalSmoothLossBasic, self).__init__()
        self.mil_loss = MILLoss(pooling_method, k_adaptive)
        self.temporal_smooth_loss = TemporalSmoothLossBasic(smooth_type)
        self.temporal_smooth_weight = temporal_smooth_weight
        self.writer = writer
        self.step = 0

    def forward(self, frame_scores, video_label, mask=None, mode='train'):
        mil_loss = self.mil_loss(frame_scores, video_label, mask)
        smooth_loss = self.temporal_smooth_loss(frame_scores, mask)
        total_loss = mil_loss + self.temporal_smooth_weight * smooth_loss

        if self.writer is not None:
            prefix = f'{mode}/'
            self.writer.add_scalar(f'{prefix}loss/mil', mil_loss.item(), self.step)
            self.writer.add_scalar(f'{prefix}loss/smooth', smooth_loss.item(), self.step)
            self.step += 1

        return total_loss


class MILTemporalSmoothLossV1(nn.Module):
    def __init__(self, pooling_method='top_k_adaptive', k_adaptive=3,
                 smooth_type='l1', temporal_smooth_weight=0.3, writer=None):
        super(MILTemporalSmoothLossV1, self).__init__()
        self.mil_loss = MILLoss(pooling_method, k_adaptive)
        self.temporal_smooth_loss = TemporalSmoothLossV1(smooth_type)
        self.temporal_smooth_weight = temporal_smooth_weight
        self.writer = writer
        self.step = 0

    def forward(self, frame_scores, video_label, mask=None, mode='train'):
        mil_loss = self.mil_loss(frame_scores, video_label, mask)
        smooth_loss = self.temporal_smooth_loss(frame_scores, mask)
        total_loss = mil_loss + self.temporal_smooth_weight * smooth_loss

        if self.writer is not None:
            prefix = f'{mode}/'
            self.writer.add_scalar(f'{prefix}loss/mil', mil_loss.item(), self.step)
            self.writer.add_scalar(f'{prefix}loss/smooth', smooth_loss.item(), self.step)
            self.step += 1

        return total_loss


class MILTemporalSmoothLossV2(nn.Module):
    def __init__(self, pooling_method='top_k_adaptive', k_adaptive=3,
                 smooth_type='l1', temporal_smooth_weight=0.5, writer=None):
        super(MILTemporalSmoothLossV2, self).__init__()
        self.mil_loss = MILLoss(pooling_method, k_adaptive)
        self.temporal_smooth_loss = TemporalSmoothLossV2(smooth_type)
        self.temporal_smooth_weight = temporal_smooth_weight
        self.writer = writer
        self.step = 0

    def forward(self, frame_scores, video_label, mask=None, mode='train'):
        mil_loss = self.mil_loss(frame_scores, video_label, mask)
        smooth_loss = self.temporal_smooth_loss(frame_scores, mask)
        total_loss = mil_loss + self.temporal_smooth_weight * smooth_loss

        if self.writer is not None:
            prefix = f'{mode}/'
            self.writer.add_scalar(f'{prefix}loss/mil', mil_loss.item(), self.step)
            self.writer.add_scalar(f'{prefix}loss/smooth', smooth_loss.item(), self.step)
            self.step += 1

        return total_loss


class FrameLevelLoss(nn.Module):
    def __init__(self):
        super(FrameLevelLoss, self).__init__()

    def forward(self, frame_scores, frame_labels, mask=None):
        assert frame_scores.dim() == 3 and frame_scores.size(-1) == 1,\
            f"Expected frame_scores shape [B, T, 1], got {frame_scores.shape}"
        assert frame_labels.dim() == 2,\
            f"Expected frame_labels shape [B, T], got {frame_labels.shape}"
        if mask is not None:
            assert mask.shape == frame_labels.shape,\
                f"Mask shape {mask.shape} must match frame_labels shape {frame_labels.shape}"

        frame_scores = frame_scores.squeeze(-1)

        if mask is not None:
            if mask.sum() == 0:
                return torch.tensor(0.0, requires_grad=True).to(frame_scores.device)
            frame_scores = frame_scores[mask]
            frame_labels = frame_labels[mask]
        else:
            frame_scores = frame_scores.view(-1)
            frame_labels = frame_labels.view(-1)

        return F.binary_cross_entropy(frame_scores, frame_labels)


class MILTemporalSmoothContrastiveLoss(nn.Module):
    def __init__(self, pooling_method='top_k_adaptive', k_adaptive=3,
                 smooth_type='l1', temporal_smooth_weight=0.1,
                 contrastive_weight=0.1, temperature=0.07,
                 writer=None):
        super().__init__()
        self.mil_loss = MILLoss(pooling_method, k_adaptive)
        self.temporal_smooth_loss = TemporalSmoothLossBasic(smooth_type)
        self.contrastive_loss = MultiModalContrastiveLoss(temperature)

        self.temporal_smooth_weight = temporal_smooth_weight
        self.contrastive_weight = contrastive_weight
        self.writer = writer
        self.step = 0

    def forward(self, frame_scores, video_label, features_dict=None, mask=None, mode='train'):
        mil_loss = self.mil_loss(frame_scores, video_label)

        smooth_loss = self.temporal_smooth_loss(frame_scores, mask)

        contrastive_loss = torch.tensor(0.0).to(frame_scores.device)
        if features_dict is not None:
            contrastive_loss = self.contrastive_loss(features_dict, video_label, mask)

        total_loss = mil_loss +\
                    self.temporal_smooth_weight * smooth_loss +\
                    self.contrastive_weight * contrastive_loss

        if self.writer is not None and mode == 'train':
            self.writer.add_scalar('Loss/mil_loss', mil_loss.item(), self.step)
            self.writer.add_scalar('Loss/smooth_loss', smooth_loss.item(), self.step)
            self.writer.add_scalar('Loss/contrastive_loss', contrastive_loss.item(), self.step)
            self.writer.add_scalar('Loss/total_loss', total_loss.item(), self.step)
            self.step += 1

        return total_loss
