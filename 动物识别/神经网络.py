"""
全连接神经网络（MLP 版，仅作对照实验用，网页用的是 CNN网络.py）
水果版输入是 3*100*100，输出写死 3；这里输出改成自动读取类别数
"""
import json
import os

import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
MAP_FILE = os.path.join(HERE, '文本转数字.json')

try:
    with open(MAP_FILE, 'r', encoding='utf-8') as f:
        NUM_CLASSES = len(json.load(f)) or 10
except Exception:
    NUM_CLASSES = 10


class Mynn(nn.Module):
    def __init__(self):
        super(Mynn, self).__init__()
        self.nn = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 100 * 100, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, NUM_CLASSES),
        )

    def forward(self, X):
        return self.nn(X)
