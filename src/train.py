import argparse
from pathlib import Path
import numpy as np
from random import choice
import random
import torch
from torch.utils.data import DataLoader


from src.models.cbranch import CBranch, EnhancedCBranch
from src.models.model_factory import ModelFactory

from src.datasets.hatemm_single_modal import HateMMDataset, collate_fn_batch_padding
from src.datasets.hatemm_multi_modal import HateMMDatasetMultiModal, collate_fn_batch_padding_multimodal

from src.trainers.trainer import Trainer
from src.utils.config import Config
from omegaconf import OmegaConf

import warnings

warnings.filterwarnings('ignore')

import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0,1'

base_exp_config_path = 'configs/base/training.yaml'


exp_name = 'xxx'

def setup_seed(config):
    torch.manual_seed(config.training.seed)
    torch.cuda.manual_seed_all(config.training.seed)
    np.random.seed(config.training.seed)
    random.seed(config.training.seed)
    torch.backends.cudnn.deterministic = True


def get_model(config):
    if config.model.type in ["early_fusion", "late_fusion", "temporal_fusion", "self_attention", "transformer"]:
        model = ModelFactory.get_model(config.model.type, config)
        return model
    elif config.model.type == "CBranch":
        model = CBranch(config)
        return model
    elif config.model.type == "EnhancedCBranch":
        model = EnhancedCBranch(config)
        return model
    else:
        raise ValueError(f"Unknown model type: {config.model.type}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument('--config',
    type=str,
    default=None,
    help='基础配置文件路径')

    parser.add_argument('--exp',
    type=str,
    default=None,
    help='实验配置文件路径')

    parser.add_argument('--experiment_name',
    type=str,
    default= None,
    help='实验名称')

    parser.add_argument('--model_type',
                    type=str,
                    choices=['CBranch', 'EnhancedCBranch', 'early_fusion', 'late_fusion', 'temporal_fusion', 'self_attention', 'transformer'],
                    default='CBranch',
                    help='选择模型类型: CBranch 或 EnhancedCBranch')

    parser.add_argument('--modality',
    type=str,
    choices=['video', 'audio', 'text', 'multi_modal'],
    default='video',
    help='选择训练的模态: video, audio, 或 text')

    parser.add_argument('--fold',
    type=int,
    choices=[1, 2, 3, 4, 5],
    default=1,
    help='选择训练的Fold: 1-5')

    parser.add_argument('--loss_fn',
    type=str,
    choices=['mil', 'frame_level_fully_supervised'],
    default='frame_level_fully_supervised',
    help='选择损失函数: mil, frame_level_fully_supervised')

    parser.add_argument('--bs',
    type=int,
    default=32,
    help='批大小')

    parser.add_argument('--lr',
    type=float,
    default=1e-3,
    help='学习率')

    parser.add_argument('--epochs',
    type=int,
    default=100,
    help='训练轮数')

    parser.add_argument('--hidden_dims',
    type=int,
    default=256,
    help='')

    parser.add_argument('--device_id',
    choices= [0,1],
    type=int,
    default=1,
    help='cuda')

    args = parser.parse_args()

    base_config = OmegaConf.load(args.config)

    exp_name = f"{args.model_type}_{args.modality}_fold{args.fold}_loss{args.loss_fn}_lr{args.lr}_epochs{args.epochs}_hidden{args.hidden_dims}_cuda:{args.device_id}"
    if args.experiment_name != 'debug':
        exp_name = f"{args.experiment_name}_{exp_name}"

    config = Config(args.config, args.exp,
                   overrides={
                       'experiment': {'name': exp_name},
                       'model': {'modality': args.modality,
                                 'hidden_dim': args.hidden_dims,
                                 'type': args.model_type},
                       'loss': {'type': args.loss_fn},
                       'training':{
                        'device_id': args.device_id,
                        'optimizer': {
                            'lr': args.lr
                            },
                        'max_epochs': args.epochs
                        },

                        'dataset':{
                            'dataset_splits': {
                                'split_id': args.fold
                        }
                        }
                   })

    setup_seed(config)

    if config.model.modality == 'multi_modal':
        train_dataset = HateMMDatasetMultiModal(config, 'train')
        val_dataset = HateMMDatasetMultiModal(config, 'val')
        test_dataset = HateMMDatasetMultiModal(config, 'test')
        merged_val_dataset = val_dataset + test_dataset
        collate_fn = collate_fn_batch_padding_multimodal
    elif config.model.modality in ['video', 'audio', 'text']:
        train_dataset = HateMMDataset(config, 'train')
        val_dataset = HateMMDataset(config, 'val')
        test_dataset = HateMMDataset(config, 'test')
        merged_val_dataset = val_dataset + test_dataset
        collate_fn = collate_fn_batch_padding
    else:
        raise ValueError(f"Unknown modality: {config.model.modality}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size.train,
        shuffle=True,
        num_workers=config.training.num_workers,
        collate_fn=collate_fn
    )
    val_loader = DataLoader(
        merged_val_dataset,
        batch_size=config.training.batch_size.val,
        shuffle=False,
        num_workers=config.training.num_workers,
        collate_fn= collate_fn
    )

    model = get_model(config)

    trainer = Trainer(model, config)

    if config.logging.tensorboard.enabled:
        example_input = torch.randn(1, config.model.input_dim).to(config.training.device)
        trainer.setup.log_model_graph(model, example_input)

    for epoch in range(config.training.max_epochs):
        print("train epoch: ", epoch)

        train_metrics = trainer.train_epoch(train_loader, epoch=epoch)

        val_metrics_frame_level = trainer.evaluate(val_loader, epoch=epoch)

        is_best = trainer.checkpoint_manager.is_best(
            val_metrics_frame_level[config.checkpointing.monitor]
        )
        trainer.checkpoint_manager.save_checkpoint(
            {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': trainer.optimizer.state_dict(),
                'metrics': val_metrics_frame_level,
                'config': config
            },
            is_best,
            epoch
        )

        trainer.setup.log_metrics(train_metrics, epoch, 'train/')
        trainer.setup.log_metrics(val_metrics_frame_level, epoch, 'val/')

        best_train_metrics = trainer.setup.log_best_metrics(train_metrics, epoch, 'train/')
        best_val_metrics = trainer.setup.log_best_metrics(val_metrics_frame_level, epoch, 'val/')
