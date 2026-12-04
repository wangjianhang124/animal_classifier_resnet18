"""
模型评估（训练完成后用来验收、写报告）
输出：整体准确率、每个类别的准确率、最容易混淆的类别对
用法：python 模型评估.py
"""
import json
import os

import torch
from torch.utils.data import DataLoader

from 模型工厂 import build_infer_transform, build_model, pick_weight, read_config
from 数据集类 import MyDataSet, build_target_transform

torch.manual_seed(42)                              # 评估阶段也固定种子
torch.use_deterministic_algorithms(True)           # 结果每次完全一致

HERE = os.path.dirname(os.path.abspath(__file__))
TEST_JSON = os.path.join(HERE, '测试集标签.json')
MAP_FILE = os.path.join(HERE, '数字转文本.json')

if __name__ == '__main__':
    cfg = read_config()
    weight_file = pick_weight(cfg)
    MODEL_FILE = os.path.join(HERE, weight_file)
    if not os.path.exists(MODEL_FILE):
        raise SystemExit(f'找不到 {MODEL_FILE}，请先训练')

    with open(MAP_FILE, 'r', encoding='utf-8') as f:
        number_str = json.load(f)                       # 数字 -> 类别名
    class_num = len(number_str)

    module = build_model(class_num)
    module.load_state_dict(torch.load(MODEL_FILE, map_location='cpu'))
    module.eval()
    print(f'当前评估模型：{weight_file}\n')

    test_set = MyDataSet(TEST_JSON, build_infer_transform(), build_target_transform)
    test_data = DataLoader(test_set, batch_size=32, shuffle=False, num_workers=0)

    right_per_class = {i: 0 for i in range(class_num)}   # 每个类答对多少
    total_per_class = {i: 0 for i in range(class_num)}   # 每个类共有多少
    confusion = {}                                       # (真实, 预测) 的计数
    correct = total = 0

    with torch.no_grad():
        for image, label in test_data:
            outputs = module(image)
            pred = torch.argmax(outputs, dim=1)
            for t, p in zip(label.tolist(), pred.tolist()):
                total_per_class[t] += 1
                if t == p:
                    right_per_class[t] += 1
                    correct += 1
                else:
                    confusion[(t, p)] = confusion.get((t, p), 0) + 1
                total += 1

    print(f'整体准确率：{correct / total * 100:.2f}%（{correct}/{total}）\n')
    locked = float(cfg.get('test_acc', 0.0))
    if locked and cfg.get('locked'):
        same = abs(correct / total * 100 - locked) < 0.05
        print(f'锁定值 {locked:.2f}% —— {"一致，模型没被改动" if same else "不一致，权重可能被换过"}')
        print('')
    print(f'{"类别":<12}{"准确率":>10}{"样本数":>8}')
    for i in range(class_num):
        acc = right_per_class[i] / total_per_class[i] * 100 if total_per_class[i] else 0
        print(f'{number_str[str(i)]:<12}{acc:>9.2f}%{total_per_class[i]:>8}')

    print('\n最容易混淆的 5 组（真实 -> 被认成）：')
    for (t, p), n in sorted(confusion.items(), key=lambda x: -x[1])[:5]:
        print(f'  {number_str[str(t)]} -> {number_str[str(p)]}：{n} 次')
