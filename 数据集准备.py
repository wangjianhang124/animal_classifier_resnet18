"""
数据集准备（一键脚本，在项目根目录运行）
作用：
1. 检查 动物识别\animals 是否存在
2. 如果只有原始数据（例如 raw-img\类别\图片.jpg），自动按 8:2 拆成 Training / Test
3. 如果已经拆好，就只做统计和一致性检查（不改动任何文件）
"""
import os
import random
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))               # 项目根目录
DATA_ROOT = os.path.join(HERE, '动物识别', 'animals')            # 数据集根目录
IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')


def is_class_folder(path):
    """判断一个文件夹是不是"类别文件夹"：里面直接放图片"""
    files = [f for f in os.listdir(path) if f.lower().endswith(IMG_EXTS)]
    return len(files) > 0


def find_raw_dir():
    """在 animals 下找原始数据目录（有类别文件夹、但不是 Training/Test 的那个）"""
    if not os.path.isdir(DATA_ROOT):
        return None
    for name in os.listdir(DATA_ROOT):
        path = os.path.join(DATA_ROOT, name)
        if name in ('Training', 'Test') or not os.path.isdir(path):
            continue
        subs = [d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))]
        if subs and all(is_class_folder(os.path.join(path, d)) for d in subs):
            return path
    return None


def direct_class_dir():
    """兼容另一种放法：animals 下面直接就是类别文件夹（animals\\dog\\xxx.jpg）"""
    if not os.path.isdir(DATA_ROOT):
        return None
    subs = [d for d in os.listdir(DATA_ROOT) if os.path.isdir(os.path.join(DATA_ROOT, d))]
    subs = [d for d in subs if d not in ('Training', 'Test')]
    if subs and all(is_class_folder(os.path.join(DATA_ROOT, d)) for d in subs):
        return DATA_ROOT
    return None


def clean_empty_dirs(path):
    """删掉拆分后变空的目录（只有空目录，不动图片）"""
    for root, dirs, files in os.walk(path, topdown=False):
        if not dirs and not files:
            os.rmdir(root)


def split(raw_dir, ratio=0.8, seed=42):
    """按比例拆成 Training / Test（复制，不动原始数据）"""
    random.seed(seed)
    for cls in os.listdir(raw_dir):
        cls_dir = os.path.join(raw_dir, cls)
        if not os.path.isdir(cls_dir):
            continue
        imgs = [f for f in os.listdir(cls_dir) if f.lower().endswith(IMG_EXTS)]
        imgs = [f for f in imgs if os.path.isfile(os.path.join(cls_dir, f))]
        if not imgs:
            continue
        random.shuffle(imgs)
        n = int(len(imgs) * ratio)
        for part, files in (('Training', imgs[:n]), ('Test', imgs[n:])):
            out_dir = os.path.join(DATA_ROOT, part, cls)
            os.makedirs(out_dir, exist_ok=True)
            for f in files:
                shutil.copy(os.path.join(cls_dir, f), os.path.join(out_dir, f))
        print(f'  {cls}: 训练 {len(imgs[:n])} 张，测试 {len(imgs[n:])} 张')


def report():
    """统计两边类别与数量，并检查类别名是否一致"""
    train_dir = os.path.join(DATA_ROOT, 'Training')
    test_dir = os.path.join(DATA_ROOT, 'Test')
    train_cls = sorted(d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d)))
    test_cls = sorted(d for d in os.listdir(test_dir) if os.path.isdir(os.path.join(test_dir, d)))

    def count(p):
        return len([f for f in os.listdir(p) if f.lower().endswith(IMG_EXTS)])

    print(f'{"类别":<20}{"训练":>8}{"测试":>8}')
    for cls in train_cls:
        print(f'{cls:<20}{count(os.path.join(train_dir, cls)):>8}'
              f'{count(os.path.join(test_dir, cls)) if cls in test_cls else "-":>8}')

    missing = set(train_cls) - set(test_cls)
    extra = set(test_cls) - set(train_cls)
    print(f'\n类别数：训练 {len(train_cls)} 个，测试 {len(test_cls)} 个')
    if missing or extra:
        print('⚠ 两边类别不一致，会导致标签映射错位！')
        if missing:
            print('  只在训练集有：', missing)
        if extra:
            print('  只在测试集有：', extra)
    else:
        print('✓ 两边类别一致，可以继续下一步')


if __name__ == '__main__':
    if not os.path.isdir(DATA_ROOT):
        os.makedirs(DATA_ROOT, exist_ok=True)
        print(f'已创建目录：{DATA_ROOT}')
        print('请把下载的数据集（例如 Animals-10 的 raw-img 文件夹）放到这里，再重新运行本脚本')
        raise SystemExit

    train_dir = os.path.join(DATA_ROOT, 'Training')
    test_dir = os.path.join(DATA_ROOT, 'Test')

    if os.path.isdir(train_dir) and os.path.isdir(test_dir):
        print('检测到已拆分的 Training / Test，仅做统计')
        report()
    else:
        raw = find_raw_dir() or direct_class_dir()
        if raw is None:
            print(f'在 {DATA_ROOT} 下没找到原始数据目录')
            print('请确认结构类似：animals\\raw-img\\dog\\xxx.jpg 或 animals\\dog\\xxx.jpg')
            raise SystemExit
        print(f'开始拆分：{raw}（8:2 复制到 Training / Test）')
        split(raw)
        report()
