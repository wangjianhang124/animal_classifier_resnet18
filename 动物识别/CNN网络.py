"""
卷积神经网络（动物识别版）
和水果版相比只改了三点：
1. 输出层类别数改为10 ，而且可以从文本转数字.json 自动读取（改数据集不用再动代码）
2. 每个卷积后加了 BatchNorm2d，收敛更快更稳
3. 全连接层之间加了 Dropout，抑制过拟合
"""
import json
import os

import torch.nn as nn

# 当前文件所在目录（动物识别目录）
HERE = os.path.dirname(os.path.abspath(__file__))
# 类别名 -> 数字 的映射文件
MAP_FILE = os.path.join(HERE, '文本转数字.json')


def get_num_classes():
    """读取类别数量：映射文件不存在或为空时，兜底返回 10"""
    try:
        with open(MAP_FILE, 'r', encoding='utf-8') as f:
            n = len(json.load(f))
        return n if n > 0 else 10        # 空 json 会给 Linear(32,0) 报错，所以兜底
    except Exception:
        return 10


NUM_CLASSES = get_num_classes()


class MyCNN(nn.Module):
    def __init__(self):
        super(MyCNN, self).__init__()
        self.nn = nn.Sequential(
            # 第 1 段：100x100 -> 卷积 98 -> 池化 49
            nn.Conv2d(3, 10, 3),
            nn.BatchNorm2d(10),            # 标准化本层输出，稳定训练
            nn.ReLU(),
            nn.MaxPool2d(2),
            # 第 2 段：49 -> 卷积 47 -> 池化 23
            nn.Conv2d(10, 20, 3),
            nn.BatchNorm2d(20),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # 第 3 段：23 -> 卷积 21 -> 池化 10
            nn.Conv2d(20, 40, 3),
            nn.BatchNorm2d(40),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # 全连接：10x10x40 = 4000 展平
            nn.Flatten(),
            nn.Linear(10 * 10 * 40, 32),
            nn.ReLU(),
            nn.Dropout(0.3),               # 训练时随机丢弃 30%
            nn.Linear(32, NUM_CLASSES),    # 输出 = 类别数
        )

    def forward(self, X):
        return self.nn(X)


if __name__ == '__main__':
    import torch
    print('当前类别数：', NUM_CLASSES)
    model = MyCNN()
    print(model(torch.randn(2, 3, 100, 100)).shape)   # 期望 torch.Size([2, NUM_CLASSES])
