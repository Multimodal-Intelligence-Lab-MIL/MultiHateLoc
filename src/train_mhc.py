import argparse
from pathlib import Path
import numpy as np
from random import choice
import random
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from src.models.cbranch import CBranch, EnhancedCBranch

from src.models import ModelFactory


from src.datasets.hatemm_single_modal import HateMMDataset, collate_fn_batch_padding
from src.datasets.hatemm_multi_modal import HateMMDatasetMultiModal, collate_fn_batch_padding_multimodal
from src.datasets.multihateclip import MultiHateCLIPDatasetMultiModal, collate_fn_batch_padding_multimodal
from src.trainers.trainer_experimental import TrainerExperimental as Trainer
from src.utils.config import Config
from omegaconf import OmegaConf

import warnings
import os
import logging


warnings.filterwarnings('ignore', category=Warning)
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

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
    try:
        model = ModelFactory.get_model(config.model.type, config)
        print(f"Successfully created model: {config.model.type} \n{model}")
        print(f"Available models: {ModelFactory.list_models()}")
        return model
    except ValueError as e:
        print(f"Error: {e}")
        print(f"Available models: {ModelFactory.list_models()}")
        raise

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def main():
    parser = argparse.ArgumentParser(description='多模态仇恨言论检测')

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

    available_models = ModelFactory.list_models()

    parser.add_argument('--model_type',
                    type=str,
                    choices=available_models,
                    default='CBranch',
                    help=f'选择模型类型，可用模型: {available_models}')

    parser.add_argument('--dataset_name',
                    type=str,
                    choices=['mhc_en_dataset', 'hatemm_dataset'],
                    default='hatemm_dataset',
                    help='选择训练的数据集: mhc_en_dataset 或 hatemm_dataset')

    parser.add_argument('--modality',
    type=str,
    choices=['video', 'audio', 'text', 'multi_modal'],
    default='multi_modal',
    help='选择训练的模态: video, audio, 或 text')

    parser.add_argument('--fold',
    type=int,
    choices=[1, 2, 3, 4, 5],
    default=1,
    help='选择训练的Fold: 1-5')

    parser.add_argument('--loss_fn',
    type=str,
    choices=['mil', 'frame_level_fully_supervised','mil_temporal_smooth'],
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
    help='隐藏层维度')

    parser.add_argument('--dropout',
    type=float,
    default=0.1,
    help='Dropout率')

    parser.add_argument('--device_id',
    choices= [0,1],
    type=int,
    default=1,
    help='cuda设备ID')

    parser.add_argument('--save_viz_data',
    type=str2bool,
    default=False,
    help='是否保存可视化数据')

    parser.add_argument('--temporal_smooth_weight',
                      type=float,
                      default=None,
                      help='时序平滑损失的权重')

    args = parser.parse_args()

    base_config = OmegaConf.load(args.config)

    exp_name = f"{args.model_type}_{args.modality}_fold{args.fold}_loss{args.loss_fn}_lr{args.lr}_epochs{args.epochs}_hidden{args.hidden_dims}_dropout{args.dropout}_cuda:{args.device_id}"
    if args.experiment_name != 'debug':
        exp_name = f"{args.experiment_name}_{exp_name}"

    config = Config(args.config, args.exp,
                   overrides={
                       'experiment': {'name': exp_name},
                       'model': {'modality': args.modality,
                                 'hidden_dim': args.hidden_dims,
                                 'type': args.model_type,
                                 'dropout': args.dropout},
                       'loss': {'type': args.loss_fn,
                                'temporal_smooth_weight': args.temporal_smooth_weight
                                },
                       'training':{
                        'device_id': args.device_id,
                        'optimizer': {
                            'lr': args.lr
                            },
                        'max_epochs': args.epochs,

                        },
                        'dataset':{
                            'name': args.dataset_name,
                            'dataset_splits': {
                                'split_id': args.fold
                        }
                        },
                        'visualization':{
                            'save_viz_data': args.save_viz_data
                        }
                   })

    setup_seed(config)

    if config.model.type == 'cross_attention':
        os.makedirs(config.training.visualization_dir, exist_ok=True)

        writer = SummaryWriter(os.path.join(config.training.save_dir, 'tensorboard'))
        config.training.writer = writer

    if config.dataset.name == 'mhc_en_dataset' and config.model.modality == 'multi_modal':
        from src.datasets.multihateclip import MultiHateCLIPDatasetMultiModal as Dataset
        from src.datasets.multihateclip import collate_fn_batch_padding_multimodal as collate_fn

    elif config.dataset.name == 'mhc_en_dataset' and config.model.modality in ['video', 'audio', 'text']:
        from src.datasets.multihateclip_unimodal import MultiHateCLIPDatasetUnimodal as Dataset
        from src.datasets.multihateclip_unimodal import collate_fn_batch_padding_unimodal as collate_fn

    elif config.dataset.name == 'hatemm_dataset' and config.model.modality == 'multi_modal':
        from src.datasets.hatemm_multi_modal import HateMMDatasetMultiModal as Dataset
        from src.datasets.hatemm_multi_modal import collate_fn_batch_padding_multimodal as collate_fn

    elif config.dataset.name == 'hatemm_dataset' and config.model.modality in ['video', 'audio', 'text']:
        from src.datasets.hatemm_single_modal import HateMMDataset as Dataset
        from src.datasets.hatemm_single_modal import collate_fn_batch_padding as collate_fn

    else:
        raise ValueError(f"Unknown dataset: {config.dataset.name}")

    train_dataset = Dataset(config, 'train')
    val_dataset = Dataset(config, 'val')
    test_dataset = Dataset(config, 'test')
    merged_val_dataset = val_dataset + test_dataset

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
        is_fusion_model = config.model.type in [
            "simple_fusion", "early_fusion", "late_fusion",
            "temporal_fusion", "self_attention", "transformer",

            "concat_fusion", "concat_proj_fusion", "concat_norm_proj_fusion",
            "concat_nonlinear_fusion", "proj_concat_fusion",
            "proj_nonlinear_concat_fusion", "proj_concat_nonlinear_fusion"

            "basic_late_fusion_with_FeatureAndLogitAttention_weights"
        ]

        if is_fusion_model:
            example_video = torch.randn(1, config.dataset.modalities.video.feature_dim).to(config.training.device)
            example_audio = torch.randn(1, config.dataset.modalities.audio.feature_dim).to(config.training.device)
            example_text = torch.randn(1, config.dataset.modalities.text.feature_dim).to(config.training.device)

            trainer.setup.log_model_graph(model, (example_video, example_audio, example_text))
        else:
            example_input = torch.randn(1, config.model.input_dim).to(config.training.device)
            trainer.setup.log_model_graph(model, example_input)

    for epoch in range(config.training.max_epochs):
        print("train epoch: ", epoch)

        train_metrics = trainer.train_epoch(train_loader, epoch=epoch)

        val_metrics_frame_level = trainer.evaluate(val_loader, epoch=epoch)

        is_best = trainer.checkpoint_manager.is_best(
            val_metrics_frame_level[config.checkpointing.monitor]
        )

        model_state = model.state_dict()
        optimizer_state = trainer.optimizer.state_dict()

        if model_state is None:
            print("Warning: model.state_dict() returned None")
            return

        if optimizer_state is None:
            print("Warning: optimizer.state_dict() returned None")
            return

        val_metrics = {k: v.item() if torch.is_tensor(v) else v
                      for k, v in val_metrics_frame_level.items()}

        config_dict = {k: v for k, v in config.__dict__.items()
                      if not k.startswith('_')}

        checkpoint_state = {
            'epoch': epoch,
            'model_state_dict': model_state,
            'optimizer_state_dict': optimizer_state,
            'metrics': val_metrics,
            'config': config_dict
        }

        trainer.checkpoint_manager.save_checkpoint(
            checkpoint_state,
            is_best,
            epoch
        )

        trainer.setup.log_metrics(train_metrics, epoch, 'train/')
        trainer.setup.log_metrics(val_metrics_frame_level, epoch, 'val/')

        best_train_metrics = trainer.setup.log_best_metrics(train_metrics, epoch, 'train/')
        best_val_metrics = trainer.setup.log_best_metrics(val_metrics_frame_level, epoch, 'val/')
