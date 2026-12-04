"""
图片操作练习
从数据集里随便找一张图，演示旋转 / 反色 / 镜像 / 缩放 / 翻转 五种操作
"""
import os

import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from torchvision.transforms import functional as TF

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, 'animals', 'Training')


def first_image():
    """在 Training 下找第一张图片，找不到返回 None"""
    if not os.path.isdir(DATA_DIR):
        return None
    for root, _, files in os.walk(DATA_DIR):
        for f in files:
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                return os.path.join(root, f)
    return None


if __name__ == '__main__':
    path = first_image()
    if path is None:
        print(f'找不到图片，请先准备数据集：{DATA_DIR}')
    else:
        image = Image.open(path).convert('RGB')
        print('图片路径：', path)
        print('图片尺寸：', image.size, '模式：', image.mode)

        plt.figure(figsize=(10, 4))
        plt.subplot(2, 3, 1)
        plt.title('原图')
        plt.imshow(image)
        plt.axis('off')

        plt.subplot(2, 3, 2)
        plt.title('旋转 90 度')
        plt.imshow(TF.rotate(image, 90))
        plt.axis('off')

        plt.subplot(2, 3, 3)
        plt.title('颜色反转')
        plt.imshow(ImageOps.invert(image))
        plt.axis('off')

        plt.subplot(2, 3, 4)
        plt.title('水平镜像')
        plt.imshow(ImageOps.mirror(image))
        plt.axis('off')

        plt.subplot(2, 3, 5)
        plt.title('缩放到 200x200')
        plt.imshow(TF.resize(image, (200, 200)))
        plt.axis('off')

        plt.tight_layout()
        plt.show()
