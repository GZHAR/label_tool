import os, json, glob
import cv2
import numpy as np

BASE = '/public/cyl/label_tool/坐姿视频标记-20260722'
OUT = '/public/cyl/label_tool/标注可视化'
os.makedirs(OUT, exist_ok=True)

status_cn = {
    'sitting_listening': '坐-听说',
    'sitting_reading': '坐-读写',
    'standing': '站立',
    'left_seat': '离席',
}
posture_cn = {'normal': '正常', 'bad': '不良'}
bad_reason_cn = {'head_tilt': '歪头', 'head_down': '低头', 'lean_forward': '俯身', 'side_lean': '侧身'}

# 颜色方案（OpenCV 使用 BGR 顺序！）：
# 想让显示为 RGB(r,g,b)，需写成 BGR(b,g,r)
COLOR_NORMAL = (140, 200, 90)     # RGB(90,200,140) 绿 - 正常坐姿
COLOR_BAD = (80, 80, 230)         # RGB(230,80,80)  红 - 不良坐姿
COLOR_TEACHER = (200, 80, 200)    # RGB(200,80,200) 紫 - 老师(如有)
COLOR_BACK = (50, 150, 255)       # RGB(255,150,50) 橙 - 后视角框

def draw_boxes(img, boxes, view='front'):
    """boxes: list of (bbox, sid, status, posture, bad_reason, is_teacher) —— 只画框，不画文字"""
    h, w = img.shape[:2]
    for box, sid, status, posture, bad_reason, is_teacher in boxes:
        x1, y1, x2, y2 = [int(v) for v in box]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        if view == 'front':
            color = COLOR_TEACHER if is_teacher else (COLOR_BAD if posture == 'bad' else COLOR_NORMAL)
        else:
            color = COLOR_BACK
        thickness = max(2, int(min(w, h) / 200))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    return img

ann_files = sorted(glob.glob(f'{BASE}/**/annotations/*.json', recursive=True))
total = 0
for f in ann_files:
    rel = f.replace(BASE, '').lstrip('/')
    cls = rel.split('/')[0]
    with open(f) as fh:
        data = json.load(fh)

    jpg = os.path.basename(f).replace('.json', '.jpg')
    front_img_path = os.path.join(os.path.dirname(f).replace('annotations', 'forward'), jpg)
    back_img_path = os.path.join(os.path.dirname(f).replace('annotations', 'backward'), jpg.replace('front_', 'back_'))

    # 输出目录结构： 标注可视化/<班级>/front_000197.jpg (可保留原文件名)
    out_dir = os.path.join(OUT, cls)
    os.makedirs(out_dir, exist_ok=True)

    # 前视角
    front_img = cv2.imread(front_img_path)
    if front_img is not None:
        boxes = []
        for ann in data['annotations']:
            boxes.append((ann['bbox'], ann['student_id'], ann.get('status', ''),
                          ann.get('posture', ''), ann.get('bad_reason', []), ann.get('is_teacher', False)))
        front_img = draw_boxes(front_img, boxes, 'front')
        out_front = os.path.join(out_dir, jpg)
        cv2.imwrite(out_front, front_img)

    # 后视角
    back_img = cv2.imread(back_img_path)
    if back_img is not None:
        boxes = []
        for ann in data['annotations']:
            bb = ann.get('back_bbox')
            if bb is not None:
                boxes.append((bb, ann['student_id'], '', '', [], ann.get('is_teacher', False)))
        if boxes:
            back_img = draw_boxes(back_img, boxes, 'back')
        out_back = os.path.join(out_dir, jpg.replace('front_', 'back_'))
        cv2.imwrite(out_back, back_img)

    total += 1

print(f'可视化完成，共处理 {total} 个标注文件')
print(f'输出目录: {OUT}')
print('结构: 标注可视化/<班级>/front_xxx.jpg, back_xxx.jpg')
print('颜色: 绿=正常坐姿, 红=不良坐姿, 紫=老师(如标), 橙=后视角框')