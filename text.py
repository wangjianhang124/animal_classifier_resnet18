"""环境自检：确认 torch / torchvision 装好，以及有没有 GPU"""
import torch
import torchvision

print('torch 版本：', torch.__version__)
print('torchvision 版本：', torchvision.__version__)
print('是否可用 GPU：', torch.cuda.is_available())
