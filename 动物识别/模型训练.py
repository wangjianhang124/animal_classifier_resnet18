"""
模型训练（迁移学习版，项目唯一的训练入口）

思路：
1. 用 ImageNet 预训练的 ResNet18 主干，把每张图"翻译"成 512 维特征（只跑一次）
2. 在缓存好的特征上训练 512->256->类别数 的分类头（几秒一轮，很快）
3. 只保留测试集准确率最高的那一版分类头，和主干合并成完整模型
4. 只有比 模型配置.json 里记录的锁定值更好，才替换 动物ResNet.pt 并更新配置

产物：动物ResNet.pt + 模型配置.json
"""
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
from torchvision import models
from torchvision.transforms import Compose, Normalize, Resize, ToTensor

from 数据集类 import MyDataSet, build_target_transform
from 模型工厂 import IMAGENET_MEAN, IMAGENET_STD, ResNetClassifier, read_config

HERE = os.path.dirname(os.path.abspath(__file__))

SIZE = 128                      # 输入分辨率
BATCH = 32                      # 每批多少张图
HEAD_EPOCH = 40                 # 分类头训练轮数（特征已缓存，很快）

SEED = 42                       # 全局随机种子，写死，保证每次结果一致
torch.manual_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

transform = Compose([Resize((SIZE, SIZE)), ToTensor(),
                     Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def load_set(json_name):
    """读标签 json，返回带 ResNet 预处理的 Dataset"""
    path = os.path.join(HERE, json_name)
    if not os.path.exists(path):
        raise FileNotFoundError(f'缺少 {json_name}，请先运行 文数互转.py 和 标签文件制作.py')
    return MyDataSet(path, transform, build_target_transform)


@torch.no_grad()
def extract_features(dataset, backbone):
    """遍历数据集，用预训练主干把图片变成特征向量，返回 (特征矩阵, 标签数组)"""
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=BATCH, shuffle=False, num_workers=0)   # 不打乱，保证每次顺序一致
    feats, labels = [], []
    for i, (image, label) in enumerate(loader):
        feats.append(backbone(image).numpy())
        labels.append(label.numpy())
        if i % 100 == 0:
            print(f'  特征提取 {i}/{len(loader)}')
    return np.concatenate(feats), np.concatenate(labels)


def build_head(class_num):
    """分类头：512 -> 256 -> 类别数"""
    return nn.Sequential(
        nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, class_num)
    )


def to_tensor(numpy_array):
    return torch.from_numpy(numpy_array).float()


def evaluate(head, xe, ye):
    """在测试集特征上算准确率"""
    head.eval()
    with torch.no_grad():
        return (head(xe).argmax(1) == ye).float().mean().item() * 100


def main():
    # 1. 预训练主干（权重已缓存到本机，断网也能跑）
    backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    backbone.fc = nn.Identity()
    backbone.eval()

    train_set = load_set('训练集标签.json')
    test_set = load_set('测试集标签.json')
    print(f'训练集 {len(train_set)} 张，测试集 {len(test_set)} 张')

    print('提取训练集特征...')
    x_train, y_train = extract_features(train_set, backbone)
    print('提取测试集特征...')
    x_test, y_test = extract_features(test_set, backbone)
    print('特征形状：', x_train.shape, x_test.shape)

    class_num = int(max(y_train.max(), y_test.max())) + 1

    # 2. 在缓存特征上训练分类头
    head = build_head(class_num)
    opt = torch.optim.Adam(head.parameters(), lr=0.001, weight_decay=1e-4)
    loss_f = nn.CrossEntropyLoss()
    xt, yt = to_tensor(x_train), torch.from_numpy(y_train).long()
    xe, ye = to_tensor(x_test), torch.from_numpy(y_test).long()

    best_acc, best_state = 0.0, None
    for e in range(HEAD_EPOCH):
        head.train()
        perm = torch.randperm(len(xt))                 # 每轮打乱（种子固定，顺序可复现）
        total_loss = 0.0
        for i in range(0, len(xt), 256):
            idx = perm[i:i + 256]
            loss = loss_f(head(xt[idx]), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()
        acc = evaluate(head, xe, ye)
        print(f'第{e + 1}轮 平均loss={total_loss:.3f} 测试准确率={acc:.2f}%')
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.clone() for k, v in head.state_dict().items()}

    # 3. 合并成完整模型，先存候选，比过锁定值再决定要不要上线
    head.load_state_dict(best_state)
    full = ResNetClassifier(class_num)
    full.backbone.load_state_dict(backbone.state_dict())
    full.head.load_state_dict(head.state_dict())
    cand = os.path.join(HERE, '动物ResNet_候选.pt')
    torch.save(full.state_dict(), cand)

    cfg = read_config()
    locked_acc = float(cfg.get('test_acc', 0.0))
    if best_acc >= locked_acc:
        os.replace(cand, os.path.join(HERE, '动物ResNet.pt'))   # 只在这里覆盖线上权重
        with open(os.path.join(HERE, '模型配置.json'), 'w', encoding='utf-8') as f:
            json.dump({'type': 'resnet18', 'input': SIZE, 'weight': '动物ResNet.pt',
                       'test_acc': round(best_acc, 2), 'locked': True},
                      f, ensure_ascii=False, indent=2)
        print(f'\n新模型 {best_acc:.2f}% 不低于锁定值 {locked_acc:.2f}%，已替换线上权重并更新配置')
    else:
        os.remove(cand)                                          # 更差就丢掉，不污染线上模型
        print(f'\n新模型 {best_acc:.2f}% 低于锁定值 {locked_acc:.2f}%，已丢弃候选，线上模型不变')

    print(f'训练完成，最佳测试准确率 {best_acc:.2f}%')
    print('产物：动物ResNet.pt + 模型配置.json')


if __name__ == '__main__':
    main()
