"""
文数互转
扫描数据集 Test 目录下的类别文件夹，生成两张对照表：
  文本转数字.json  {"dog": 0, "cat": 1, ...}      训练时 类别名 -> 标签数字
  数字转文本.json  {"0": "dog", "1": "cat", ...}   预测后 数字 -> 类别名
两张表由同一次循环生成，所以天然一致，不要手抄。
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
TEST_DIR = os.path.join(HERE, 'animals', 'Test')


def main():
    if not os.path.isdir(TEST_DIR):
        print(f'找不到测试集目录：{TEST_DIR}')
        print('请先运行 数据集准备.py 把数据集拆成 Training / Test')
        return

    str_number = {}
    number_str = {}
    index = 0
    for i in os.scandir(TEST_DIR):
        if not i.is_dir():                 # 只认类别文件夹
            continue
        str_number[i.name] = index
        number_str[index] = i.name
        index += 1

    with open(os.path.join(HERE, '文本转数字.json'), 'w', encoding='utf-8') as f:
        json.dump(str_number, f, ensure_ascii=False, indent=2)
    with open(os.path.join(HERE, '数字转文本.json'), 'w', encoding='utf-8') as f:
        json.dump(number_str, f, ensure_ascii=False, indent=2)

    print(f'共 {index} 个类别：')
    for k, v in str_number.items():
        print(f'  {v:>2} -> {k}')


if __name__ == '__main__':
    main()
