# -*- coding: utf-8 -*-
"""YOLO 预标注推理模块（ONNX Runtime，无 torch / ultralytics 依赖）

模型：yolo26n 单类 student 检测器，训练 imgsz=1280。
优先使用导出时已内嵌 NMS 的模型（输出 (1,300,6)：x1,y1,x2,y2,score,cls），
此时解码与 NMS 用的都是 ultralytics 自己的实现，这里只做 letterbox 与坐标还原。
若换成旧版无 NMS 的模型（输出 (1,5,N)），自动回退到内置解码 + 自写 NMS。

输出：每张图返回 [{x1, y1, x2, y2, score}]，坐标为原图像素。
"""
import os
import sys
import threading

import cv2
import numpy as np
import onnxruntime as ort

IMGSZ = 1280          # 与训练一致，不能改
PAD_VALUE = 114       # ultralytics letterbox 默认填充值
DEFAULT_CONF = 0.25
DEFAULT_IOU = 0.45

_lock = threading.Lock()
_detector = None


def _candidate_model_paths():
    """按优先级列出模型路径：exe 同目录/models > 打包内嵌 > 源码目录/models"""
    paths = []
    if getattr(sys, "frozen", False):
        base = os.path.dirname(sys.executable)
        meipass = getattr(sys, "_MEIPASS", "")
    else:
        base = os.path.dirname(os.path.abspath(__file__))
        meipass = ""
    paths.append(os.path.join(base, "models", "student_det.onnx"))
    if meipass:
        paths.append(os.path.join(meipass, "models", "student_det.onnx"))
    paths.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "student_det.onnx"))
    return paths


def resolve_model_path():
    env = os.environ.get("STUDENT_DET_ONNX", "").strip()
    if env and os.path.exists(env):
        return env
    for p in _candidate_model_paths():
        if os.path.exists(p):
            return p
    return None


def _letterbox(img, size=IMGSZ):
    h, w = img.shape[:2]
    r = min(size / w, size / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), PAD_VALUE, dtype=np.uint8)
    dw, dh = (size - nw) // 2, (size - nh) // 2
    canvas[dh:dh + nh, dw:dw + nw] = resized
    return canvas, r, dw, dh


def _nms(boxes, scores, iou_thres):
    if len(boxes) == 0:
        return np.array([], dtype=np.int64)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_thres]
    return np.array(keep, dtype=np.int64)


class StudentDetector:
    def __init__(self, model_path=None, imgsz=IMGSZ, conf=DEFAULT_CONF, iou=DEFAULT_IOU):
        self.model_path = model_path or resolve_model_path()
        if not self.model_path:
            raise FileNotFoundError("找不到 models/student_det.onnx")
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        available = ort.get_available_providers()
        # 显卡优先（DirectML 走任意 DX12 显卡，不需要 CUDA），失败回落 CPU
        prefer = [p for p in ("DmlExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider")
                  if p in available]
        self.session = ort.InferenceSession(self.model_path, providers=prefer or ["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.provider = self.session.get_providers()[0]

    def predict(self, image_bgr, conf=None, iou=None):
        conf = self.conf if conf is None else conf
        iou = self.iou if iou is None else iou

        canvas, r, dw, dh = _letterbox(image_bgr, self.imgsz)
        blob = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = self.session.run(None, {self.input_name: blob})[0]

        if out.ndim == 3 and out.shape[-1] == 6:
            # 已内嵌 NMS 的模型：(1, 300, 6) -> x1,y1,x2,y2,score,cls（坐标为 1280 输入空间）
            rows = out[0]
            boxes = rows[:, :4].astype(np.float32)
            scores = rows[:, 4].astype(np.float32)
            mask = scores >= conf
            boxes, scores = boxes[mask], scores[mask]
        elif out.ndim == 3 and out.shape[1] == 6:
            # 同上，但转置存储：(1, 6, 300)
            rows = out[0].T
            boxes = rows[:, :4].astype(np.float32)
            scores = rows[:, 4].astype(np.float32)
            mask = scores >= conf
            boxes, scores = boxes[mask], scores[mask]
        else:
            # 旧版无 NMS 模型：(1, 5, N) -> (N, 5)，列为 cx, cy, w, h, score
            pred = out[0].T
            scores_all = pred[:, 4]
            mask = scores_all >= conf
            pred, scores = pred[mask], scores_all[mask]
            if len(pred) == 0:
                return []
            cx, cy, w, h = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
            boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
            keep = _nms(boxes, scores, iou)
            boxes, scores = boxes[keep], scores[keep]

        if len(boxes) == 0:
            return []

        # 还原到原图坐标
        img_h, img_w = image_bgr.shape[:2]
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - dw) / r
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - dh) / r
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, img_w)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, img_h)

        return [
            {
                "x1": int(round(float(b[0]))),
                "y1": int(round(float(b[1]))),
                "x2": int(round(float(b[2]))),
                "y2": int(round(float(b[3]))),
                "score": round(float(s), 4),
            }
            for b, s in zip(boxes, scores)
        ]


def get_detector():
    global _detector
    with _lock:
        if _detector is None:
            _detector = StudentDetector()
        return _detector


def predict_boxes(image_path, conf=None, iou=None):
    """读图 -> 检测 -> 框列表（按分数降序）"""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"图片读取失败: {image_path}")
    return get_detector().predict(img, conf=conf, iou=iou)
