"""
数据集类
1. 加载标签文件（json）
2. 根据编号取出图片路径与类别
3. 返回数据集长度
4. 把图片转成张量、把类别名转成数字

和水果版相比：多了 convert('RGB')（防灰度图/透明图炸卷积），
并增加了一个带数据增强的训练用 transform
"""
import json
import os

from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import Compose, RandomHorizontalFlip, Resize, ToTensor

HERE = os.path.dirname(os.path.abspath(__file__))


class MyDataSet(Dataset):
    def __init__(self, file, transform=None, target_transform=None):
        # 加载标签文件：{ "0": {"path": "...", "label": "dog"}, ... }
        with open(file, 'r', encoding='utf-8') as f:
            self.labels = json.load(f)
        self.transform = transform                # 图片 -> 张量
        self.target_transform = target_transform  # 类别名 -> 数字

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, item):
        item = str(item)                                  # json 的 key 是字符串
        path = self.labels[item]['path']                  # 图片绝对路径
        label = self.labels[item]['label']                # 类别名
        image = Image.open(path).convert('RGB')           # 统一 3 通道，避免通道数报错
        if self.transform is not None:
            image = self.transform(image)
        if self.target_transform is not None:
            label = self.target_transform(label)
        return image, label


def build_transform():
    """测试用：只缩放 + 转张量，保证结果稳定"""
    return Compose([
        Resize((100, 100)),
        ToTensor(),
    ])


def build_train_transform():
    """训练用：加随机水平翻转，相当于凭空多出一倍数据"""
    return Compose([
        Resize((100, 100)),
        RandomHorizontalFlip(),
        ToTensor(),
    ])


# 类别名 -> 数字，模块加载时读一次（还没生成映射文件时先给空字典，运行时再报提示）
MAP_FILE = os.path.join(HERE, '文本转数字.json')
if os.path.exists(MAP_FILE):
    with open(MAP_FILE, 'r', encoding='utf-8') as f:
        str_number = json.load(f)
else:
    str_number = {}
    print('提示：还没生成 文本转数字.json，请先运行 数据集准备.py 和 文数互转.py')


def build_target_transform(label):
    return str_number[label]


if __name__ == '__main__':
    # 自测：随机取一张测试集图片，看形状和标签
    test_json = os.path.join(HERE, '测试集标签.json')
    if not os.path.exists(test_json):
        print('还没有 测试集标签.json，请先运行 数据集准备.py -> 标签文件制作.py')
    else:
        dataset = MyDataSet(test_json, build_transform(), build_target_transform)
        print('数据集长度：', len(dataset))
        image, label = dataset[0]
        print('图片张量形状：', image.shape, '标签：', label)
