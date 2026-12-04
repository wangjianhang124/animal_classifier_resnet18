"""
模型工厂：根据 模型配置.json 构造模型，返回 (模型, 图片预处理)
这样后端、评估脚本都不用关心用的是哪个网络，改配置就能切换
"""
import json
import os

import torch.nn as nn
from torchvision import models
from torchvision.transforms import Compose, Normalize, Resize, ToTensor

try:
    from .CNN网络 import MyCNN          # 被当作包（动物识别.模型工厂）导入时
except ImportError:
    from CNN网络 import MyCNN            # 被当作脚本同级模块导入时（如 迁移学习.py）

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.join(HERE, '模型配置.json')

# ResNet 要求 ImageNet 归一化参数，和自建 CNN 的预处理不同
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class ResNetClassifier(nn.Module):
    """ResNet18 主干 + 自定义分类头（10 类）"""

    def __init__(self, num_classes=10):
        super(ResNetClassifier, self).__init__()
        self.backbone = models.resnet18(weights=None)   # 权重由外部加载
        self.backbone.fc = nn.Identity()                # 去掉原来的 1000 类输出，保留 512 维特征
        self.head = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.head(self.backbone(x))


def read_config():
    """读模型配置；没有配置文件默认按自建 CNN 处理"""
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {'type': 'cnn', 'input': 100, 'weight': '动物CNN.pt', 'test_acc': 0.0, 'locked': False}


def pick_weight(cfg=None):
    """权重文件名只认配置里的 weight，缺省才按 type 猜（避免CNN/ResNet错配）"""
    cfg = cfg or read_config()
    if cfg.get('weight'):
        return cfg['weight']
    return '动物ResNet.pt' if cfg.get('type') == 'resnet18' else '动物CNN.pt'


def build_model(num_classes):
    cfg = read_config()
    if cfg.get('type') == 'resnet18':
        return ResNetClassifier(num_classes)
    return MyCNN()


def build_infer_transform():
    """按配置返回推理时的图片预处理"""
    cfg = read_config()
    size = cfg.get('input', 100)
    if cfg.get('type') == 'resnet18':
        return Compose([
            Resize((size, size)),
            ToTensor(),
            Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return Compose([
        Resize((size, size)),
        ToTensor(),
    ])
