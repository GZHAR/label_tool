import os, json, glob, re
import cv2
import numpy as np
import torch
from torchvision import models, transforms as TF
from PIL import Image
from collections import defaultdict
from ultralytics import YOLO

BASE = '/public/cyl/label_tool/坐姿视频标记-20260722'
OUTPUT_DIR = '/public/cyl/label_tool/training_output'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

KP_NAMES = ['head','neck','right_shoulder','right_elbow','right_hand','left_shoulder','left_elbow','left_hand']
NUM_KP = 8
status_map = {'sitting_listening':0,'sitting_reading':1,'standing':2,'left_seat':3}
posture_map = {'normal':0,'bad':1}
bad_reason_map = {'head_tilt':0,'head_down':1,'lean_forward':2,'side_lean':3}
test_cls = {'12.02-305','12.04-402'}

architectures = [
    ('efficientnet_b0', lambda: models.efficientnet_b0(weights='DEFAULT'), 1280),
    ('mobilenet_v3_small', lambda: models.mobilenet_v3_small(weights='DEFAULT'), 576),
    ('mobilenet_v3_large', lambda: models.mobilenet_v3_large(weights='DEFAULT'), 960),
    ('resnet18', lambda: models.resnet18(weights='DEFAULT'), 512),
    ('resnet50', lambda: models.resnet50(weights='DEFAULT'), 2048),
    ('convnext_tiny', lambda: models.convnext_tiny(weights='DEFAULT'), 768),
]

def build_model(bb_fn, feat_dim):
    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            bb = bb_fn()
            if hasattr(bb, 'features'): self.backbone = bb.features
            else: self.backbone = torch.nn.Sequential(*list(bb.children())[:-2])
            self.avgpool = torch.nn.AdaptiveAvgPool2d(1)
            self.kp = torch.nn.Sequential(torch.nn.Dropout(0.3),torch.nn.Linear(feat_dim,256),torch.nn.ReLU(),torch.nn.Dropout(0.2),torch.nn.Linear(256,NUM_KP*3))
            self.status = torch.nn.Sequential(torch.nn.Dropout(0.3),torch.nn.Linear(feat_dim,128),torch.nn.ReLU(),torch.nn.Dropout(0.2),torch.nn.Linear(128,4))
            self.posture = torch.nn.Sequential(torch.nn.Dropout(0.3),torch.nn.Linear(feat_dim,64),torch.nn.ReLU(),torch.nn.Dropout(0.2),torch.nn.Linear(64,2))
            self.br = torch.nn.Sequential(torch.nn.Dropout(0.3),torch.nn.Linear(feat_dim,64),torch.nn.ReLU(),torch.nn.Dropout(0.2),torch.nn.Linear(64,4))
        def forward(self,x):
            f = self.avgpool(self.backbone(x)).flatten(1)
            return self.kp(f), self.status(f), self.posture(f), self.br(f)
    return M()

# 加载测试集：按班级帧号排序
def load_test():
    anns = glob.glob(f'{BASE}/**/annotations/*.json', recursive=True)
    class_frames = defaultdict(list)
    for f in anns:
        cls = f.replace(BASE,'').lstrip('/').split('/')[0]
        if cls not in test_cls: continue
        fr = int(re.search(r'(\d+)\.json', f).group(1))
        with open(f) as fh: data = json.load(fh)
        jpg = os.path.basename(f).replace('.json','.jpg')
        fwd = os.path.join(os.path.dirname(f).replace('annotations','forward'), jpg)
        img = cv2.imread(fwd)
        if img is None: continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        class_frames[cls].append({'frame': fr, 'img': img, 'data': data})
    for cls in class_frames:
        class_frames[cls].sort(key=lambda x: x['frame'])
    return class_frames

det = YOLO('/public/cyl/label_tool/runs_pose/pose_front/weights/best.pt')
tf = TF.Compose([TF.Resize((224,224)), TF.ToTensor(), TF.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])])
test_frames = load_test()

report_lines = []
report_lines.append('# 新策略下班级不良率评估\n')
report_lines.append('> 采样：周期5min/窗口1min/间隔30s，窗口2帧；判定：窗口内任一帧不良 → 该学生该窗口不良+1')
report_lines.append('> 评估：训练用GT真值框，推理用YOLOv8-pose检测框\n')

for arch_name, bb_fn, feat_dim in architectures:
    ckpt = os.path.join(OUTPUT_DIR, f'classifier_{arch_name}.pth')
    if not os.path.exists(ckpt):
        continue
    model = build_model(bb_fn, feat_dim).to(DEVICE)
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    model.eval()

    # 对每个班级的每帧预测（用检测框）
    cls_preds = defaultdict(lambda: defaultdict(dict))  # cls -> frame -> sid -> pred
    cls_gts = defaultdict(lambda: defaultdict(dict))    # cls -> frame -> sid -> gt
    with torch.no_grad():
        for cls, frames in test_frames.items():
            for fi in frames:
                img = fi['img']
                det_r = det(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                boxes = det_r[0].boxes.xyxy.cpu().numpy() if len(det_r[0].boxes) else np.zeros((0,4))
                for ann in fi['data']['annotations']:
                    sid = ann['student_id']
                    gt_posture = posture_map[ann['posture']]
                    # 最近检测框
                    gt = np.array(ann['bbox'])
                    best_iou = -1; best_box = None
                    for b in boxes:
                        inter = max(0,min(b[2],gt[2])-max(b[0],gt[0]))*max(0,min(b[3],gt[3])-max(b[1],gt[1]))
                        union = (b[2]-b[0])*(b[3]-b[1])+(gt[2]-gt[0])*(gt[3]-gt[1])-inter
                        iou = inter/max(union,1)
                        if iou>best_iou: best_iou=iou; best_box=b
                    pred_posture = 0
                    if best_box is not None and best_iou>0.3:
                        x1,y1,x2,y2 = [max(0,int(v)) for v in best_box]
                        x2,y2 = min(img.shape[1],x2),min(img.shape[0],y2)
                        if x2>x1 and y2>y1:
                            crop = img[y1:y2,x1:x2]
                            t = tf(Image.fromarray(crop)).unsqueeze(0).to(DEVICE)
                            _,_,po,_ = model(t)
                            pred_posture = po.argmax(1).item()
                    cls_preds[cls][fi['frame']][sid] = pred_posture
                    cls_gts[cls][fi['frame']][sid] = gt_posture

    # 班级不良率：按"任一帧不良即+1"（新规则），统计每个学生多次观测的聚合
    report_lines.append(f'\n## {arch_name}\n')
    report_lines.append('| 班级 | 标签不良率 | 模型不良率 | 绝对误差 |')
    report_lines.append('|:-----|:----------:|:----------:|:--------:|')
    total_model_bad = 0; total_gt_bad = 0; total_students = 0
    for cls in sorted(cls_preds.keys()):
        # 每个学生：所有可用帧中任一帧不良 → 该学生不良+1（新策略）
        student_model = defaultdict(int)  # sid -> 0/1 是否出现过不良预测
        student_gt = defaultdict(int)
        for fr in cls_preds[cls]:
            for sid, pred in cls_preds[cls][fr].items():
                if pred == 1: student_model[sid] = 1
            for sid, gtp in cls_gts[cls][fr].items():
                if gtp == 1: student_gt[sid] = 1
        # 计算班级不良率
        n_total = len(set(list(student_model.keys()) + list(student_gt.keys())))
        model_rate = sum(student_model.values()) / max(n_total,1)
        gt_rate = sum(student_gt.values()) / max(n_total,1)
        err = abs(model_rate - gt_rate)
        report_lines.append(f'| {cls} | {gt_rate*100:.1f}% | {model_rate*100:.1f}% | {err*100:.1f}pt |')
        total_model_bad += sum(student_model.values())
        total_gt_bad += sum(student_gt.values())
        total_students += n_total
    # 两班合计
    tot_model_rate = total_model_bad/max(total_students,1)
    tot_gt_rate = total_gt_bad/max(total_students,1)
    report_lines.append(f'| **合计** | {tot_gt_rate*100:.1f}% | {tot_model_rate*100:.1f}% | **{abs(tot_model_rate-tot_gt_rate)*100:.1f}pt** |')

    # 单帧分类准确率（次要指标）
    all_pred=[]; all_gt=[]
    for cls in cls_preds:
        for fr in cls_preds[cls]:
            for sid in cls_preds[cls][fr]:
                all_pred.append(cls_preds[cls][fr][sid])
                all_gt.append(cls_gts[cls][fr][sid])
    from sklearn.metrics import accuracy_score
    report_lines.append(f'\n单帧分类准确率（次要指标）：{accuracy_score(all_gt, all_pred)*100:.1f}%\n')
    print(f'{arch_name}: 单帧Acc={accuracy_score(all_gt, all_pred)*100:.1f}% | 两班不良率误差={abs(tot_model_rate-tot_gt_rate)*100:.1f}pt')

with open('/public/cyl/label_tool/docs/新策略班级不良率评估.md', 'w') as f:
    f.write('\n'.join(report_lines))
print('\n报告已保存到 docs/新策略班级不良率评估.md')