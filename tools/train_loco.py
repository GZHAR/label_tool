import os, json, glob, re, random, time
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms as TF
from PIL import Image
from collections import defaultdict
from sklearn.metrics import accuracy_score
from ultralytics import YOLO

# 固定随机种子，使留一法结果可 bit-exact 复现（同一机器同一环境）
# 用 LOCO_SEED 环境变量可覆盖，默认 42；种子会记录到输出 json
def setup_seed(seed):
    random.seed(seed)                        # python random：batch 打乱 + 增强翻转
    np.random.seed(seed)                     # numpy
    torch.manual_seed(seed)                  # torch CPU
    torch.cuda.manual_seed_all(seed)         # torch GPU
    torch.backends.cudnn.deterministic = True   # cuDNN 固定算法选择
    torch.backends.cudnn.benchmark = False      # 关闭 benchmark 自动选算法
SEED = int(os.environ.get('LOCO_SEED', '42'))
setup_seed(SEED)

BASE = '/public/cyl/label_tool/坐姿视频标记-20260722'
OUTPUT_DIR = '/public/cyl/label_tool/training_output'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {DEVICE}')

KP_NAMES = ['head','neck','right_shoulder','right_elbow','right_hand','left_shoulder','left_elbow','left_hand']
NUM_KP = 8
status_map = {'sitting_listening':0,'sitting_reading':1,'standing':2,'left_seat':3}
posture_map = {'normal':0,'bad':1}
bad_reason_map = {'head_tilt':0,'head_down':1,'lean_forward':2,'side_lean':3}

# 加载分类数据：按班级编号分组
def load_class_data():
    anns = glob.glob(f'{BASE}/**/annotations/*.json', recursive=True)
    samples = []
    for f in anns:
        dirname = f.replace(BASE,'').lstrip('/').split('/')[0]
        cls_id = dirname.split('-')[1]  # 班级编号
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
            samples.append({'class':cls_id,'image':crop,'status':status_map[ann['status']],
                            'posture':posture_map[ann['posture']],'br':br,'keypoints':kp})
    return samples

all_samples = load_class_data()
class_ids = sorted(set(s['class'] for s in all_samples))
print(f'Total: {len(all_samples)}, classes: {class_ids}')

# 按班级分组
traincl_by_test = {c: [x for x in class_ids if x!=c] for c in class_ids}
for c in class_ids:
    print(f'  test={c}, train={traincl_by_test[c]}')

mean=np.array([0.485,0.456,0.406]); std=np.array([0.229,0.224,0.225])
def prepare(samples, aug=False):
    imgs,kps,sts,pos,brs = [],[],[],[],[]
    for s in samples:
        img = s['image'].astype(np.float32)/255.0
        if aug and random.random()<0.3: img = np.fliplr(img).copy()
        img = (img-mean)/std
        imgs.append(torch.from_numpy(img.transpose(2,0,1)).float())
        kps.append(torch.from_numpy(s['keypoints'].flatten()).float())
        sts.append(s['status']); pos.append(s['posture']); brs.append(s['br'])
    return (torch.stack(imgs), torch.stack(kps), torch.tensor(sts), torch.tensor(pos), torch.tensor(brs,dtype=torch.float32))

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
    def forward(self,x):
        f = self.avgpool(self.backbone(x)).flatten(1)
        return self.kp(f), self.status(f), self.posture(f), self.br(f)

def kp_loss(pred,target):
    B,D=pred.shape; t=target.view(B,NUM_KP,3); p=pred.view(B,NUM_KP,3)
    pxy=torch.sigmoid(p[:,:,:2]); pvis=torch.sigmoid(p[:,:,2:3]); txy=t[:,:,:2]; tvis=t[:,:,2:3]
    m=(tvis>0.5).float()
    xy=(m*(pxy-txy)**2).sum()/(m.sum()+1e-6)
    vis=nn.functional.binary_cross_entropy(pvis,tvis)
    return xy+0.5*vis

def batch_iter(data, bs=64, shuffle=True):
    imgs,kps,sts,pos,brs = data
    idxs=list(range(len(imgs)))
    if shuffle: random.shuffle(idxs)
    for i in range(0,len(imgs),bs):
        ii=idxs[i:i+bs]
        yield (imgs[ii].to(DEVICE),kps[ii].to(DEVICE),sts[ii].to(DEVICE),pos[ii].to(DEVICE),brs[ii].to(DEVICE))

def train_classifier(train_s, epochs=30):
    model = M().to(DEVICE)
    opt = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    train_data = prepare(train_s, aug=True)
    status_w = torch.tensor([1.0,1.0,3.0,3.0], device=DEVICE)
    for ep in range(epochs):
        model.train()
        for imgs,kps,sts,pos,brs in batch_iter(train_data):
            opt.zero_grad()
            kp_o,st_o,po_o,br_o = model(imgs)
            loss = kp_loss(kp_o,kps)+nn.functional.cross_entropy(st_o,sts,weight=status_w)+nn.functional.cross_entropy(po_o,pos)+nn.functional.binary_cross_entropy_with_logits(br_o,brs)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.0); opt.step()
        sch.step()
    return model

# 评估班级不良率（帧级口径）
def eval_class(model, test_cls):
    det = YOLO('/public/cyl/label_tool/runs_pose/pose_front/weights/best.pt')
    tf = TF.Compose([TF.Resize((224,224)),TF.ToTensor(),TF.Normalize(mean=[0.485,0.456,0.406],std=[0.229,0.224,0.225])])
    model.eval()
    # 该测试班级的所有帧
    anns = glob.glob(f'{BASE}/**/annotations/*.json', recursive=True)
    all_pred=[]; all_gt=[]
    per_class = defaultdict(lambda: {'gt_bad':0,'gt_total':0,'pred_bad':0,'pred_total':0,'fr_gt':[],'fr_pred':[]})
    for f in anns:
        dirname = f.replace(BASE,'').lstrip('/').split('/')[0]
        cls_id = dirname.split('-')[1]
        if cls_id != test_cls: continue
        with open(f) as fh: data = json.load(fh)
        jpg = os.path.basename(f).replace('.json','.jpg')
        fwd = os.path.join(os.path.dirname(f).replace('annotations','forward'), jpg)
        img = cv2.imread(fwd)
        if img is None: continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        det_r = det(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        boxes = det_r[0].boxes.xyxy.cpu().numpy() if len(det_r[0].boxes) else np.zeros((0,4))
        c = per_class[test_cls]
        fg_bad=fg_total=fp_bad=fp_total=0
        with torch.no_grad():
            for ann in data['annotations']:
                gt = posture_map[ann['posture']]
                c['gt_total']+=1; fg_total+=1; all_gt.append(gt)
                if gt==1: c['gt_bad']+=1; fg_bad+=1
                gb=np.array(ann['bbox'])
                best_iou=-1; best_box=None
                for b in boxes:
                    inter=max(0,min(b[2],gb[2])-max(b[0],gb[0]))*max(0,min(b[3],gb[3])-max(b[1],gb[1]))
                    union=(b[2]-b[0])*(b[3]-b[1])+(gb[2]-gb[0])*(gb[3]-gb[1])-inter
                    iou=inter/max(union,1)
                    if iou>best_iou: best_iou=iou; best_box=b
                pred=0
                if best_box is not None and best_iou>0.3:
                    x1,y1,x2,y2=[max(0,int(v)) for v in best_box]
                    x2,y2=min(img.shape[1],x2),min(img.shape[0],y2)
                    if x2>x1 and y2>y1:
                        crop=img[y1:y2,x1:x2]
                        t=tf(Image.fromarray(crop)).unsqueeze(0).to(DEVICE)
                        _,_,po,_=model(t)
                        pred=po.argmax(1).item()
                c['pred_total']+=1; fp_total+=1; all_pred.append(pred)
                if pred==1: c['pred_bad']+=1; fp_bad+=1
        if fg_total>0: c['fr_gt'].append(fg_bad/fg_total)
        if fp_total>0: c['fr_pred'].append(fp_bad/fp_total)
    c = per_class[test_cls]
    gt_rate = c['gt_bad']/c['gt_total']
    pred_rate = c['pred_bad']/c['pred_total']
    return {
        'class': test_cls,
        'gt_bad': c['gt_bad'], 'gt_total': c['gt_total'],
        'pred_bad': c['pred_bad'], 'pred_total': c['pred_total'],
        'gt_rate': gt_rate, 'pred_rate': pred_rate, 'err': abs(gt_rate-pred_rate),
        'frame_err': abs(np.mean(c['fr_gt'])-np.mean(c['fr_pred'])),
        'single_acc': accuracy_score(all_gt, all_pred),
    }

# 留一法
results = []
for test_c in class_ids:
    print(f'\n===== Leave-One-Class-Out: test={test_c} =====')
    train_s = [s for s in all_samples if s['class'] in traincl_by_test[test_c]]
    t0 = time.time()
    model = train_classifier(train_s, epochs=30)
    print(f'  训练完成 {time.time()-t0:.0f}s')
    r = eval_class(model, test_c)
    r['time'] = time.time()-t0
    results.append(r)
    print(f'  标签={r["gt_rate"]*100:.1f}% 模型={r["pred_rate"]*100:.1f}% 误差={r["err"]*100:.1f}pt 单帧Acc={r["single_acc"]*100:.1f}%')

print('\n\n===== 留一法汇总 =====')
print(f'{"班级":>6s} {"标签":>7s} {"模型":>7s} {"误差(pt)":>8s} {"单帧Acc":>8s}')
for r in sorted(results, key=lambda x:x['class']):
    print(f'{r["class"]:>6s} {r["gt_rate"]*100:6.1f}% {r["pred_rate"]*100:6.1f}% {r["err"]*100:7.1f}  {r["single_acc"]*100:7.1f}%')
mean_err = np.mean([r['err'] for r in results])
mean_frame_err = np.mean([r['frame_err'] for r in results])
mean_acc = np.mean([r['single_acc'] for r in results])
print(f'\n4班平均绝对误差(次数占比): {mean_err*100:.1f}pt')
print(f'4班平均绝对误差(每帧平均): {mean_frame_err*100:.1f}pt')
print(f'4班平均单帧Acc: {mean_acc*100:.1f}%')

json.dump({'seed': SEED, 'results': results}, open(os.path.join(OUTPUT_DIR,'loco_results.json'),'w'), indent=2)
print('Saved to training_output/loco_results.json')