"""
标签文件制作
把 images 目录里每张图片记成 {"序号": {"path": 图片路径, "label": 类别名}}

和水果版的三层循环不同，这里用 os.walk 递归，
所以 "类别/图片.jpg" 和 "类别/品种/图片.jpg" 两种结构都能直接跑。
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))       # ...\动物识别
DATA_ROOT = os.path.join(HERE, 'animals')               # 数据集根目录
IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')


def build_label_json(data_dir, out_file):
    labels = {}
    index = 0
    for cls in os.listdir(data_dir):                    # 第一层 = 类别名
        cls_dir = os.path.join(data_dir, cls)
        if not os.path.isdir(cls_dir):                  # 跳过散落的文件
            continue
        for root, _, files in os.walk(cls_dir):         # 递归所有子目录
            for f in files:
                if f.lower().endswith(IMG_EXTS):
                    labels[index] = {'path': os.path.join(root, f), 'label': cls}
                    index += 1
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(labels, f, ensure_ascii=False)        # 中文类别名不转义
    class_num = len({v['label'] for v in labels.values()})
    print(f'{os.path.basename(out_file)}：{len(labels)} 张，{class_num} 个类别')
    return len(labels), class_num


if __name__ == '__main__':
    targets = [
        ('Training', '训练集标签.json'),
        ('Test', '测试集标签.json'),
    ]
    for part, out_name in targets:
        folder = os.path.join(DATA_ROOT, part)
        if not os.path.isdir(folder):
            print(f'找不到 {folder}，请先运行 数据集准备.py 或手动放好数据集')
            continue
        build_label_json(folder, os.path.join(HERE, out_name))
