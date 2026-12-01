import os, json, glob, re, random, time
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from ultralytics import YOLO
from sklearn.metrics import accuracy_score

BASE = '/public/cyl/label_tool/坐姿视频标记-20260722'
DEVICE = torch.device('cuda:0')
posture_map = {'normal': 0, 'bad': 1}
KP_NAMES = ['head','neck','right_shoulder','right_elbow','right_hand','left_shoulder','left_elbow','left_hand']
NUM_KP = 8

class FeatureExtractor(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.save_ids = {15, 18, 21}
    def forward(self, x):
        y = []
        out = {}
        for m in self.layers:
            f = m.f
            if f != -1:
                x = y[f] if isinstance(f, int) else [x if j == -1 else y[j] for j in f]
            x = m(x)
            y.append(x)
            if m.i in self.save_ids:
                out[m.i] = x
        return [out[15], out[18], out[21]]

class End2EndMultiTask(nn.Module):
    def __init__(self, feat_extractor, with_kpt=True):
        super().__init__()
        self.feats = feat_extractor
        self.with_kpt = with_kpt
        self.stride = [8, 16, 32]
        self.nl = 3
        c_kpt = NUM_KP * 3 if with_kpt else 0
        c_head = 5 + c_kpt + 1  # bbox4+obj1 + kpt + posture1
        ch = [64, 128, 256]
        self.head_convs = nn.ModuleList()
        for c in ch:
            self.head_convs.append(nn.Sequential(
                nn.Conv2d(c, 64, 3, padding=1), nn.BatchNorm2d(64), nn.SiLU(),
                nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.SiLU(),
                nn.Conv2d(64, c_head, 1)))
    def forward(self, x):
        feats = self.feats(x)
        outs = []
        for f, conv in zip(feats, self.head_convs):
            o = conv(f)
            B, C, H, W = o.shape
            o = o.permute(0, 2, 3, 1).reshape(B, H*W, C)
            outs.append(o)
        return torch.cat(outs, dim=1)

def build_features(device):
    base = YOLO('/public/cyl/label_tool/yolov8n.pt').model
    return list(base.model[:-1])

def load_images_data(imgsz=640):
    anns = sorted(glob.glob(f'{BASE}/**/annotations/*.json', recursive=True))
    samples = []
    for f in anns:
        dirname = f.replace(BASE, '').lstrip('/').split('/')[0]
        cls_id = dirname.split('-')[1]
        with open(f) as fh: data = json.load(fh)
        jpg = os.path.basename(f).replace('.json', '.jpg')
        fwd = os.path.join(os.path.dirname(f).replace('annotations', 'forward'), jpg)
        img = cv2.imread(fwd)
        if img is None: continue
        H, W = img.shape[:2]
        r = imgsz / max(H, W)
        nh, nw = int(H*r), int(W*r)
        img = cv2.resize(img, (nw, nh))
        pad_t, pad_l = (imgsz-nh)//2, (imgsz-nw)//2
        img = cv2.copyMakeBorder(img, pad_t, imgsz-nh-pad_t, pad_l, imgsz-nw-pad_l, cv2.BORDER_CONSTANT, value=(114,114,114))
        insts = []
        for ann in data['annotations']:
            x1,y1,x2,y2 = ann['bbox']
            bx = np.array([x1*r+pad_l, y1*r+pad_t, x2*r+pad_l, y2*r+pad_t], dtype=np.float32)
            kpf = ann.get('pose_keypoints') or []
            kp = np.zeros((NUM_KP,3), dtype=np.float32)
            for k in kpf:
                if k is None or k['name'] not in KP_NAMES: continue
                idx = KP_NAMES.index(k['name'])
                vis = 1.0 if k.get('visible') else 0.0
                if vis: kp[idx] = [k['x']*r+pad_l, k['y']*r+pad_t, vis]
                else: kp[idx] = [0,0,0]
            insts.append({'bbox': bx, 'kp': kp, 'posture': posture_map[ann['posture']]})
        samples.append({'cls': cls_id, 'img': img, 'insts': insts})
    return samples

def collate(samples, imgsz):
    imgs = torch.stack([torch.from_numpy(np.transpose(s['img'].astype(np.float32)/255.0,(2,0,1))) for s in samples])
    return imgs

def make_anchors(feats, strides):
    aps = []
    for f, s in zip(feats, strides):
        _, _, H, W = f.shape
        sx = torch.arange(W, device=f.device)+0.5
        sy = torch.arange(H, device=f.device)+0.5
        gy, gx = torch.meshgrid(sy, sx, indexing='ij')
        aps.append(torch.stack([gx, gy], -1).view(-1,2)*s)
    return torch.cat(aps)

def train_batch(model, opt, batch_imgs, batch_insts, imgsz, with_kpt, strides):
    B = batch_imgs.shape[0]
    x = batch_imgs.to(DEVICE)
    opt.zero_grad()
    pred = model(x)
    with torch.no_grad():
        feats = model.feats(x)
    anchors = make_anchors(feats, strides).to(DEVICE)
    na = anchors.shape[0]
    loss = torch.tensor(0.0, device=DEVICE)
    n_pos = 0
    c_kpt = NUM_KP*3 if with_kpt else 0
    for bi in range(B):
        insts = batch_insts[bi]['insts']
        if not insts: continue
        for inst in insts:
            gb = inst['bbox']; gk = inst['kp']; gp = inst['posture']
            gcx, gcy = (gb[0]+gb[2])/2, (gb[1]+gb[3])/2
            # 正样本：中心落在 GT 框内的 anchor（网格中心）
            inside = (anchors[:,0] > gb[0]) & (anchors[:,0] < gb[2]) & (anchors[:,1] > gb[1]) & (anchors[:,1] < gb[3])
            idxs = inside.nonzero(as_tuple=False).view(-1)
            if idxs.numel() == 0:
                # 兜底：最近 anchor
                d = (anchors[:,0]-gcx)**2 + (anchors[:,1]-gcy)**2
                idxs = d.argmin().view(-1)
            for ai in idxs.tolist():
                h = pred[bi, ai]
                pred_box = torch.sigmoid(h[:4]) * imgsz
                loss = loss + F.smooth_l1_loss(pred_box, torch.tensor(gb, device=DEVICE))
                loss = loss + F.binary_cross_entropy(torch.sigmoid(h[4]), torch.tensor(1.0, device=DEVICE))
                if with_kpt:
                    pk = torch.sigmoid(h[5:5+c_kpt]).view(NUM_KP,3)
                    gt_k = torch.tensor(gk, device=DEVICE)
                    vis = (gt_k[:,2] > 0.5).float()
                    if vis.sum() > 0:
                        loss = loss + 0.05*(vis.view(-1,1)*(pk[:,:2]*imgsz-gt_k[:,:2])**2).sum()/vis.sum()
                    loss = loss + 0.05*F.binary_cross_entropy(pk[:,2], gt_k[:,2])
                loss = loss + F.binary_cross_entropy_with_logits(h[5+c_kpt], torch.tensor(float(gp), device=DEVICE))
                n_pos += 1
    if n_pos > 0:
        loss = loss / n_pos
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
    return loss.item() if n_pos else 0.0, n_pos

def evaluate(model, samples, imgsz, with_kpt):
    model.eval()
    strides = model.stride
    c_kpt = NUM_KP*3 if with_kpt else 0
    pred_p, gt_p = [], []
    det_tp = det_fp = det_fn = 0
    kp_errs = []
    for s in samples:
        img = torch.from_numpy(np.transpose(s['img'].astype(np.float32)/255.0,(2,0,1))).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            pred = model(img)
            feats = model.feats(img)
        anchors = make_anchors(feats, strides).to(DEVICE)
        ps = torch.sigmoid(pred[0])
        objs = ps[:,4]
        topk = min(len(s['insts']), len(s['insts'])+2)
        scores, idxs = objs.topk(topk)
        gt_boxes = [i['bbox'] for i in s['insts']]
        gt_poses = [i['posture'] for i in s['insts']]
        matched = set()
        for ai in idxs.tolist():
            bx = (ps[ai,:4]*imgsz).cpu().numpy()
            best_iou, best_gi = 0, -1
            for gi, gb in enumerate(gt_boxes):
                if gi in matched: continue
                inter = max(0,min(bx[2],gb[2])-max(bx[0],gb[0]))*max(0,min(bx[3],gb[3])-max(bx[1],gb[1]))
                union = (bx[2]-bx[0])*(bx[3]-bx[1])+(gb[2]-gb[0])*(gb[3]-gb[1])-inter
                iou = inter/max(union,1e-6)
                if iou > best_iou: best_iou, best_gi = iou, gi
            if best_iou >= 0.5:
                det_tp += 1; matched.add(best_gi)
                pred_p.append(1 if ps[ai, 5+c_kpt] > 0 else 0)
                gt_p.append(gt_poses[best_gi])
                if with_kpt:
                    kp_pred = ps[ai,5:5+c_kpt].view(NUM_KP,3)
                    kp_gt = s['insts'][best_gi]['kp']
                    for k in range(NUM_KP):
                        if kp_gt[k,2] > 0.5:
                            kp_errs.append(np.sqrt(((kp_pred[k,:2]*imgsz).cpu().numpy()-kp_gt[k,:2])**2).mean()/imgsz)
            else:
                det_fp += 1
        det_fn += len(gt_boxes) - len(matched)
    acc = accuracy_score(gt_p, pred_p) if pred_p else 0
    return {'acc': acc, 'precision': det_tp/max(det_tp+det_fp,1), 'recall': det_tp/max(det_tp+det_fn,1),
            'n': len(pred_p), 'kp_err': float(np.mean(kp_errs)) if kp_errs else None}

def main(with_kpt, batch=8, imgsz=640, epochs=30):
    tag = 'full_det_pose_cls' if with_kpt else 'reduced_det_cls'
    all_samples = load_images_data(imgsz)
    class_ids = sorted(set(s['cls'] for s in all_samples))
    train_cls = {'305','402','203'}
    test_cls = {'104'}
    train_s = [s for s in all_samples if s['cls'] in train_cls]
    test_s = [s for s in all_samples if s['cls'] in test_cls]
    print(f'[{tag}] 训练{len(train_s)}图 测试{len(test_s)}图, batch={batch} imgsz={imgsz}')

    model = End2EndMultiTask(FeatureExtractor(build_features(DEVICE)), with_kpt=with_kpt).to(DEVICE)
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-4)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    strides = model.stride

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    random.seed(0)
    for ep in range(epochs):
        random.shuffle(train_s)
        model.train()
        tot = 0; nb = 0
        for i in range(0, len(train_s), batch):
            chunk = train_s[i:i+batch]
            imgs = collate(chunk, imgsz)
            loss, np_ = train_batch(model, opt, imgs, chunk, imgsz, with_kpt, strides)
            tot += loss; nb += np_
        sch.step()
        if (ep+1)%10==0 or ep==0:
            print(f'  ep{ep+1}: loss={tot/max(nb,1):.3f} 时间{time.time()-t0:.0f}s')
    peak = torch.cuda.max_memory_allocated()/1024**3
    print(f'[{tag}] 训练{epochs}epoch峰值显存: {peak:.2f} GB (总耗时{time.time()-t0:.0f}s)')

    res = evaluate(model, test_s, imgsz, with_kpt)
    print(f'[{tag}] 测试: 坐姿Acc={res["acc"]*100:.1f}% (n={res["n"]}) 检测P={res["precision"]*100:.1f}% R={res["recall"]*100:.1f}% kp_err={res["kp_err"]}')
    return {'tag': tag, 'peak_gb': round(float(peak),2), **res}

if __name__ == '__main__':
    import sys
    mode = sys.argv[1] if len(sys.argv)>1 else 'full'
    r = main(with_kpt=(mode=='full'))
    print('RESULT', json.dumps(r, ensure_ascii=False))