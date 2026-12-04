# -*- coding: utf-8 -*-
"""诊断：为什么多个类别准确率是 0"""
import json
import os

import torch
from torch.utils.data import DataLoader

from 模型工厂 import build_infer_transform, build_model, read_config
from 数据集类 import MyDataSet, build_target_transform
import 数据集类

HERE = os.path.dirname(os.path.abspath('D:/PythonProject/Pythonproject_动物识别/动物识别/诊断.py'))
D = r'D:\PythonProject\Pythonproject_动物识别\动物识别'

with open(os.path.join(D, '数字转文本.json'), encoding='utf-8') as f:
    n2s = json.load(f)
class_num = len(n2s)

cfg = read_config()
print('config =', cfg)
weight = '动物ResNet.pt' if cfg.get('type') == 'resnet18' else '动物CNN.pt'
print('weight =', weight)

m = build_model(class_num)
sd = torch.load(os.path.join(D, weight), map_location='cpu')
m.load_state_dict(sd)
m.eval()

ds = MyDataSet(os.path.join(D, '测试集标签.json'), build_infer_transform(), build_target_transform)
dl = DataLoader(ds, batch_size=64, shuffle=False)
print('test size =', len(ds))

mat = [[0] * class_num for _ in range(class_num)]
conf_sum = [0] * class_num
first = None

with torch.no_grad():
    for bi, (img, lab) in enumerate(dl):
        out = m(img)
        if first is None:
            first = (img, out)
        pred = out.argmax(1)
        for t, p in zip(lab.tolist(), pred.tolist()):
            mat[t][p] += 1
            conf_sum[p] += 1

names = [n2s[str(i)] for i in range(class_num)]
print('\n混淆矩阵（行=真实，列=预测）')
print('      ' + ''.join(f'{n[:6]:>8}' for n in names))
for i in range(class_num):
    row = ''.join(f'{mat[i][j]:>8}' for j in range(class_num))
    tot = sum(mat[i])
    print(f'{names[i][:5]:<6}' + row + f'   |{tot:>5}')

print('\n每个类被预测过多少次（列和）:')
for i in range(class_num):
    print(f'  {names[i]:<10}{conf_sum[i]:>7}')

if first is not None:
    img, out = first
    print('\n第一批 logits 前 3 张:')
    for k in range(3):
        print(' ', [round(v, 2) for v in out[k].tolist()])
    print('  img mean/std:', round(img.mean().item(), 3), round(img.std().item(), 3))
