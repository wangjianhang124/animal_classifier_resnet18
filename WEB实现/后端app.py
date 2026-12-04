"""
后端服务器（动物识别版）
接口：POST /api/upload，接收图片，返回类别名 + 中文名 + 置信度
和水果版相比：
1. 自动把项目根目录加进 sys.path，命令行/PyCharm 都能直接跑
2. 所有路径基于本文件位置计算，项目移动位置不用改代码
3. 加载模型后调用 eval()，避免 Dropout 让同一张图两次结果不同
4. 返回 softmax 置信度，并附中文名
"""
import io
import json
import os
import sys

import torch
from flask import Flask, jsonify, request
from flask_cors import CORS
from PIL import Image

# 把项目根目录（WEB实现 的上一层）加入模块搜索路径，才能 import 动物识别.*
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from 动物识别.模型工厂 import build_infer_transform, build_model, pick_weight, read_config   # noqa: E402

PKG_DIR = os.path.join(BASE_DIR, '动物识别')   # 代码与模型文件所在目录

app = Flask(__name__)
CORS(app)                                       # 允许网页用 file:// 直接访问

MODEL_CFG = read_config()                       # 读 模型配置.json，决定用哪个网络
transform = build_infer_transform()             # 预处理随模型自动切换（100/128）

# 英文/意大利语类别名 -> 中文，没有匹配就原样显示
CN_NAME = {
    'dog': '狗', 'cane': '狗',
    'cat': '猫', 'gatto': '猫',
    'horse': '马', 'cavallo': '马',
    'cow': '牛', 'mucca': '牛',
    'sheep': '羊', 'pecora': '羊',
    'chicken': '鸡', 'gallina': '鸡',
    'elephant': '大象', 'elefante': '大象',
    'butterfly': '蝴蝶', 'farfalla': '蝴蝶',
    'spider': '蜘蛛', 'ragno': '蜘蛛',
    'squirrel': '松鼠', 'scoiattolo': '松鼠',
}


@app.post('/api/upload')
def upload():
    if 'file' not in request.files:
        return jsonify(code=400, msg='未选择文件')
    file = request.files['file']
    if not file or file.filename == '':
        return jsonify(code=400, msg='未选择文件')

    try:
        image = Image.open(io.BytesIO(file.read())).convert('RGB')
    except Exception:
        return jsonify(code=400, msg='图片解析失败，请换一张图片')

    image = transform(image).unsqueeze(0)       # 增加 batch 维度 -> [1,3,H,W]
    with torch.no_grad():                       # 推理不需要梯度
        output = module(image)
        prob = torch.softmax(output, dim=1)     # 原始分数转概率
        conf, index = prob.max(dim=1)           # 最大概率及其下标

    name = number_str[str(int(index))]
    return jsonify(code=0, msg='上传成功', data={
        'label': name,
        'cn_name': CN_NAME.get(name, name),
        'confidence': round(float(conf) * 100, 2),
    })


if __name__ == '__main__':
    with open(os.path.join(PKG_DIR, '数字转文本.json'), 'r', encoding='utf-8') as f:
        number_str = json.load(f)

    module = build_model(len(number_str))       # 按配置文件构造对应网络
    weight_file = pick_weight(MODEL_CFG)        # 权重文件名以配置里的 weight 为准
    module.load_state_dict(torch.load(
        os.path.join(PKG_DIR, weight_file), map_location='cpu'))
    module.eval()                               # 关键：切推理模式

    print(f'模型加载完成：{weight_file}，类别数：{len(number_str)}')
    app.run('127.0.0.1', 5000, debug=False)
