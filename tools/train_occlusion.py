import os, json, glob, random, time
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms as TF
from PIL import Image
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from ultralytics import YOLO

BASE = '/public/cyl/label_tool/坐姿视频标记-20260722'
OUTPUT_DIR = '/public/cyl/label_tool/training_output'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {DEVICE}')

random.seed(42); np.random.seed(42); torch.manual_seed(42)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(42)

KP_NAMES = ['head','neck','right_shoulder','right_elbow','right_hand','left_shoulder','left_elbow','left_hand']
NUM_KP = 8
status_map = {'sitting_listening':0,'sitting_reading':1,'standing':2,'left_seat':3}
posture_map = {'normal':0,'bad':1}
bad_reason_map = {'head_tilt':0,'head_down':1,'lean_forward':2,'side_lean':3}
test_cls = {'12.02-305','12.04-402'}

# 加载数据，新增 occlusion 标签
def load_data():
    anns = glob.glob(f'{BASE}/**/annotations/*.json', recursive=True)
    samples = []
    for f in anns:
        cls = f.replace(BASE,'').lstrip('/').split('/')[0]
        with open(f) as fh: data = json.load(fh)
        jpg = os.path.basename(f).replace('.json','.jpg')
        fwd = os.path.join(os.path.dirname(f).replace('annotations','forward'), jpg)
        img = cv2.imread(fwd)
        if img is None: continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h,w = img.shape[:2]
        for ann in data['annotations']:
            bx = ann['bbox']; x1,y1,x2,y2 = map(int,bx)
            x1,y1 = max(0,x1),max(0,y1); x2,y2 = min(w,x2),min(h,y2)
            if x2<=x1 or y2<=y1: continue
            crop = cv2.resize(img[y1:y2,x1:x2], (224,224))
            # occlusion = 有 back_bbox
            occluded = 1.0 if ann.get('back_bbox') is not None else 0.0
            kpf = ann.get('pose_keypoints') or []
            kp = np.zeros((NUM_KP,3),dtype=np.float32)
            for k in kpf:
                if k is None or k['name'] not in KP_NAMES: continue
                idx = KP_NAMES.index(k['name'])
                vis = 1.0 if k.get('visible') else 0.0
                if vis:
                    kp[idx] = [np.clip((k['x']-x1)/max(x2-x1,1),0,1), np.clip((k['y']-y1)/max(y2-y1,1),0,1), vis]
                else: kp[idx] = [0,0,0]
            br = [0]*4
            for r in ann.get('bad_reason',[]):
                if r in bad_reason_map: br[bad_reason_map[r]] = 1
            samples.append({'class':cls,'image':crop,'status':ann['status'],'posture':ann['posture'],
                            'br':br,'keypoints':kp,'occluded':occluded})
    return samples

all_samples = load_data()
print(f'Total: {len(all_samples)}, occluded: {sum(s["occluded"] for s in all_samples)} ({sum(s["occluded"] for s in all_samples)/len(all_samples)*100:.1f}%)')

classes = sorted(set(s['class'] for s in all_samples)); random.shuffle(classes)
n=len(classes)
train_cls=set(classes[:int(n*0.7)]); val_cls=set(classes[int(n*0.7):int(n*0.85)]); test_cls2=set(classes[int(n*0.85):])
train_s=[s for s in all_samples if s['class'] in train_cls]
val_s=[s for s in all_samples if s['class'] in val_cls]
test_s=[s for s in all_samples if s['class'] in test_cls2]
print(f'Train:{len(train_s)} Val:{len(val_s)} Test:{len(test_s)}')

mean=np.array([0.485,0.456,0.406]); std=np.array([0.229,0.224,0.225])
def prepare(samples, aug=False):
    imgs,kps,sts,pos,brs,occs = [],[],[],[],[],[]
    for s in samples:
        img = s['image'].astype(np.float32)/255.0
        if aug and random.random()<0.3: img = np.fliplr(img).copy()
        img = (img-mean)/std
        imgs.append(torch.from_numpy(img.transpose(2,0,1)).float())
        kps.append(torch.from_numpy(s['keypoints'].flatten()).float())
        sts.append(status_map[s['status']])
        pos.append(posture_map[s['posture']])
        brs.append(s['br'])
        occs.append(s['occluded'])
    return (torch.stack(imgs), torch.stack(kps), torch.tensor(sts), torch.tensor(pos),
            torch.tensor(brs,dtype=torch.float32), torch.tensor(occs).float())

train_data = prepare(train_s, aug=True)
val_data = prepare(val_s, aug=False)
test_data = prepare(test_s, aug=False)

# 模型：在已有基础上加 occlusion 头
class M(nn.Module):
    def __init__(self, feat_dim=512):
        super().__init__()
        bb = models.resnet18(weights='DEFAULT')
        self.backbone = nn.Sequential(*list(bb.children())[:-2])
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.kp = nn.Sequential(nn.Dropout(0.3),nn.Linear(feat_dim,256),nn.ReLU(),nn.Dropout(0.2),nn.Linear(256,NUM_KP*3))
        self.status = nn.Sequential(nn.Dropout(0.3),nn.Linear(feat_dim,128),nn.ReLU(),nn.Dropout(0.2),nn.Linear(128,4))
        self.posture = nn.Sequential(nn.Dropout(0.3),nn.Linear(feat_dim,64),nn.ReLU(),nn.Dropout(0.2),nn.Linear(64,2))
        self.br = nn.Sequential(nn.Dropout(0.3),nn.Linear(feat_dim,64),nn.ReLU(),nn.Dropout(0.2),nn.Linear(64,4))
        self.occlusion = nn.Sequential(nn.Dropout(0.3),nn.Linear(feat_dim,32),nn.ReLU(),nn.Dropout(0.2),nn.Linear(32,1))
    def forward(self,x):
        f = self.avgpool(self.backbone(x)).flatten(1)
        return self.kp(f), self.status(f), self.posture(f), self.br(f), self.occlusion(f)

model = M().to(DEVICE)
print(f'Params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M')

def kp_loss(pred,target):
    B,D=pred.shape; t=target.view(B,NUM_KP,3); p=pred.view(B,NUM_KP,3)
    pxy=torch.sigmoid(p[:,:,:2]); pvis=torch.sigmoid(p[:,:,2:3]); txy=t[:,:,:2]; tvis=t[:,:,2:3]
    m=(tvis>0.5).float()
    xy=(m*(pxy-txy)**2).sum()/(m.sum()+1e-6)
    vis=nn.functional.binary_cross_entropy(pvis,tvis)
    return xy+0.5*vis

criterion_kp=kp_loss
status_w=torch.tensor([1.0,1.0,3.0,3.0], device=DEVICE)
criterion_st=nn.CrossEntropyLoss(weight=status_w)
criterion_po=nn.CrossEntropyLoss()
criterion_br=nn.BCEWithLogitsLoss()
criterion_occ=nn.BCEWithLogitsLoss(pos_weight=torch.tensor([5.0]).to(DEVICE))  # 正样本权重5x，应对14.8%的占比

opt = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)

def batch_iter(data, bs=64, shuffle=True):
    imgs,kps,sts,pos,brs,occs = data
    idxs = list(range(len(imgs)))
    if shuffle: random.shuffle(idxs)
    for i in range(0,len(imgs),bs):
        ii = idxs[i:i+bs]
        yield (imgs[ii].to(DEVICE), kps[ii].to(DEVICE), sts[ii].to(DEVICE), pos[ii].to(DEVICE), brs[ii].to(DEVICE), occs[ii].to(DEVICE))

best_loss=float('inf')
best_state=None
for ep in range(30):
    model.train()
    for imgs,kps,sts,pos,brs,occs in batch_iter(train_data):
        opt.zero_grad()
        kp_o,st_o,po_o,br_o,occ_o = model(imgs)
        loss = criterion_kp(kp_o,kps) + criterion_st(st_o,sts) + criterion_po(po_o,pos) + criterion_br(br_o,brs) + criterion_occ(occ_o.squeeze(-1), occs)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.0); opt.step()
    model.eval()
    vloss=0
    with torch.no_grad():
        for imgs,kps,sts,pos,brs,occs in batch_iter(val_data, shuffle=False):
            kp_o,st_o,po_o,br_o,occ_o = model(imgs)
            vloss += (criterion_kp(kp_o,kps)+criterion_st(st_o,sts)+criterion_po(po_o,pos)+criterion_br(br_o,brs)+criterion_occ(occ_o.squeeze(-1),occs)).item()
    if vloss<best_loss: best_loss=vloss; best_state={k:v.cpu().clone() for k,v in model.state_dict().items()}
    sch.step()
    if (ep+1)%10==0: print(f'  ep{ep+1}: loss={vloss:.4f}')

model.load_state_dict(best_state)
torch.save(model.state_dict(), os.path.join(OUTPUT_DIR,'classifier_resnet18_occ.pth'))

# 评估：GT bbox
print('\n===== GT bbox 评估（含遮挡）=====')
model.eval()
s_pred,s_true,p_pred,p_true,br_pred,br_true,occ_pred,occ_true = [],[],[],[],[],[],[],[]
with torch.no_grad():
    for imgs,kps,sts,pos,brs,occs in batch_iter(test_data, shuffle=False):
        _,st_o,po_o,br_o,occ_o = model(imgs)
        s_pred.extend(st_o.argmax(1).cpu().numpy()); s_true.extend(sts.cpu().numpy())
        p_pred.extend(po_o.argmax(1).cpu().numpy()); p_true.extend(pos.cpu().numpy())
        br_pred.extend((torch.sigmoid(br_o)>0.5).cpu().numpy()); br_true.extend(brs.cpu().numpy())
        occ_pred.extend((torch.sigmoid(occ_o)>0.5).cpu().numpy().ravel()); occ_true.extend(occs.cpu().numpy())

sa=accuracy_score(s_true,s_pred); pa=accuracy_score(p_true,p_pred)
pf1=precision_recall_fscore_support(p_true,p_pred,average='binary',pos_label=1,zero_division=0)[2]
occ_acc=accuracy_score(occ_true,occ_pred)
occ_f1=precision_recall_fscore_support(occ_true,occ_pred,average='binary',zero_division=0)[2]
print(f'Posture Acc={pa*100:.1f}% F1(bad)={pf1*100:.1f}%')
print(f'Status Acc={sa*100:.1f}%')
print(f'Occlusion Acc={occ_acc*100:.1f}% F1={occ_f1*100:.1f}%')

# Bridge 评估（端到端）
print('\n===== Bridge 评估（含遮挡，预测bbox）=====')
det = YOLO('/public/cyl/label_tool/runs_pose/pose_front/weights/best.pt')
tf = TF.Compose([TF.Resize((224,224)), TF.ToTensor(), TF.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])])

from collections import defaultdict
img_groups = defaultdict(list)
anns = glob.glob(f'{BASE}/**/annotations/*.json', recursive=True)
for f in anns:
    cls = f.replace(BASE,'').lstrip('/').split('/')[0]
    if cls not in test_cls2: continue
    with open(f) as fh: data = json.load(fh)
    jpg = os.path.basename(f).replace('.json','.jpg')
    fwd = os.path.join(os.path.dirname(f).replace('annotations','forward'), jpg)
    img = cv2.imread(fwd)
    if img is None: continue
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    for ann in data['annotations']:
        br = [0]*4
        for r in ann.get('bad_reason',[]):
            if r in bad_reason_map: br[bad_reason_map[r]] = 1
        occ = 1.0 if ann.get('back_bbox') is not None else 0.0
        img_groups[id(img)].append({'img':img,'bbox':ann['bbox'],'status':status_map[ann['status']],
            'posture':posture_map[ann['posture']],'br':br,'occluded':occ})

s_pred,s_true,p_pred,p_true,br_pred,br_true,occ_pred,occ_true = [],[],[],[],[],[],[],[]
with torch.no_grad():
    for img_id, group in img_groups.items():
        img = group[0]['img']
        det_r = det(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        boxes = det_r[0].boxes.xyxy.cpu().numpy() if len(det_r[0].boxes) else np.zeros((0,4))
        for s in group:
            gt = np.array(s['bbox'])
            best_iou = -1; best_box = boxes[0] if len(boxes) else None
            for b in boxes:
                inter = max(0,min(b[2],gt[2])-max(b[0],gt[0]))*max(0,min(b[3],gt[3])-max(b[1],gt[1]))
                union = (b[2]-b[0])*(b[3]-b[1])+(gt[2]-gt[0])*(gt[3]-gt[1])-inter
                iou = inter/max(union,1)
                if iou>best_iou: best_iou=iou; best_box=b
            if best_box is None:
                s_pred.append(0); p_pred.append(0); br_pred.append(np.zeros(4,dtype=int)); occ_pred.append(0)
            else:
                x1,y1,x2,y2 = [max(0,int(v)) for v in best_box]
                x2,y2 = min(img.shape[1],x2),min(img.shape[0],y2)
                if x2<=x1 or y2<=y1:
                    s_pred.append(0); p_pred.append(0); br_pred.append(np.zeros(4,dtype=int)); occ_pred.append(0)
                else:
                    crop = img[y1:y2,x1:x2]
                    t = tf(Image.fromarray(crop)).unsqueeze(0).to(DEVICE)
                    _,st_o,po_o,br_o,occ_o = model(t)
                    s_pred.append(st_o.argmax(1).item())
                    p_pred.append(po_o.argmax(1).item())
                    br_pred.append((torch.sigmoid(br_o)[0]>0.5).cpu().numpy().astype(int))
                    occ_pred.append((torch.sigmoid(occ_o)>0.5).item())
            s_true.append(s['status']); p_true.append(s['posture']); br_true.append(s['br']); occ_true.append(s['occluded'])

pa=accuracy_score(p_true,p_pred)
pf1=precision_recall_fscore_support(p_true,p_pred,average='binary',pos_label=1,zero_division=0)[2]
sa=accuracy_score(s_true,s_pred)
occ_acc=accuracy_score(occ_true,occ_pred)
occ_f1=precision_recall_fscore_support(occ_true,occ_pred,average='binary',zero_division=0)[2]
print(f'Bridge Posture Acc={pa*100:.1f}% F1(bad)={pf1*100:.1f}%')
print(f'Bridge Status Acc={sa*100:.1f}%')
print(f'Bridge Occlusion Acc={occ_acc*100:.1f}% F1={occ_f1*100:.1f}%')
print(f'\n[对比] 之前无遮挡头的 Bridge Posture Acc=75.9%')
print(f'[对比] 加入遮挡头后的 Bridge Posture Acc={pa*100:.1f}%')