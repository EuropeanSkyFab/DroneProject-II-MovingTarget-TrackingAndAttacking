#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_cls.py —— 三分类外形识别模型训练脚本（敌方固定翼 / 敌方多旋翼 / 己方无人机）

数据准备（YOLO 检测格式，类别索引与 detector.ShapeClassifier.class_map 的 0/1/2 对齐）：
    datasets/
        images/train/*.jpg
        images/val/*.jpg
        labels/train/*.txt      # 每行: <cls> <cx> <cy> <w> <h>（归一化）
        labels/val/*.txt        # cls: 0=固定翼 1=多旋翼 2=己方
    data.yaml:
        path: <datasets 绝对路径>
        train: images/train
        val: images/val
        names: ['fixed_wing', 'multirotor', 'own_uav']

用法：
    python scripts/train_cls.py --data data.yaml --epochs 100 --imgsz 640
    训练后把 runs/detect/<name>/weights/best.pt 拷贝为 vision_pkg/uav_cls.pt
    （或 launch 里 model_path 直接指向 best.pt）。
"""

import argparse
import glob
import os
import shutil


def main():
    ap = argparse.ArgumentParser(description='训练三分类外形识别模型')
    ap.add_argument('--data', required=True, help='YOLO data.yaml 路径')
    ap.add_argument('--model', default='yolov8n.pt', help='预训练权重')
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--name', default='uav_cls', help='输出 run 名称')
    args = ap.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit('缺少 ultralytics：pip install ultralytics')

    model = YOLO(args.model)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz,
                batch=args.batch, name=args.name, verbose=True)

    # 训练结束，把 best.pt 拷贝为包内默认权重（可选，便于直接用）
    best = os.path.join('runs', 'detect', args.name, 'weights', 'best.pt')
    if os.path.exists(best):
        dst = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'vision_pkg', 'uav_cls.pt'))
        shutil.copyfile(best, dst)
        print(f'[train_cls] 已拷贝 best.pt -> {dst}')
    else:
        print(f'[train_cls] 训练完成，best.pt 路径：{best}')


if __name__ == '__main__':
    main()
