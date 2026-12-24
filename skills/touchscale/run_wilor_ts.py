"""(12-18 touchscale copy: --pick leftmost = the box with the smallest centre x whatever its side label, for head-camera takes where the
other hand is in view and the detector calls both hands the same side; otherwise as skills/dual_rgbd/run_wilor.py)
(12-11, copied from the 3-phone-video retarget for the dual RealSense + ZED recording) WiLoR per frame -> MANO hand of the demonstrating hand
(right by default; --hand left, 12-12: WiLoR runs on the mirrored crop and its output is mirrored back, as in WiLoR's demo.py: camera x,
joint / vertex x negated; the faces are saved with reversed winding so that normals still point out. global_orient / hand_pose stay those of
the mirrored right hand).
Per frame: the detection of that side that continues the previous box (first frame: the largest box of that side), MANO params, 3D joints / vertices
(MANO frame, metres) + WiLoR's full-image camera translation (its own large focal) and the 2D keypoints it projects.
   ~/miniconda3/envs/wilor/bin/python run_wilor.py FRAME_DIR OUT.npz [--hand left]"""
import sys, os
from pathlib import Path
import numpy as np, torch, cv2
W = Path.home()/'Projects/WiLoR'; sys.path.insert(0, str(W)); os.chdir(W)
from wilor.models import load_wilor
from wilor.utils import recursive_to
from wilor.datasets.vitdet_dataset import ViTDetDataset
from wilor.utils.renderer import cam_crop_to_full
from ultralytics import YOLO

fd, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
HAND = sys.argv[sys.argv.index('--hand')+1] if '--hand' in sys.argv else 'right'; assert HAND in ('right', 'left'), HAND
IS_R = 1. if HAND == 'right' else 0.; SGN = 2*IS_R-1   # detector class 1 = right, 0 = left
PICK = sys.argv[sys.argv.index('--pick')+1] if '--pick' in sys.argv else 'track'; assert PICK in ('track', 'leftmost', 'rightmost'), PICK
model, cfg = load_wilor(checkpoint_path='./pretrained_models/wilor_final.ckpt', cfg_path='./pretrained_models/model_config.yaml')
det = YOLO('./pretrained_models/detector.pt'); dev = torch.device('cuda'); model = model.to(dev).eval(); det = det.to(dev)
files = sorted(fd.glob('*.jpg')); print('frames', len(files), flush=True); R = {k: [] for k in ('ok', 'conf', 'box', 'joints', 'verts', 'cam_t', 'kp2d', 'go', 'hp', 'betas', 'n_right', 'n_left')}
prev = None; nfix = 0
for i, f in enumerate(files):
    img = cv2.imread(str(f)); H, Wd = img.shape[:2]; d = det(img, conf=.3, verbose=False)[0]
    boxes = d.boxes.xyxy.cpu().numpy(); cls = d.boxes.cls.cpu().numpy(); cf = d.boxes.conf.cpu().numpy(); rr = np.flatnonzero(cls == int(IS_R))
    R['n_right'].append(int((cls == 1).sum())); R['n_left'].append(int((cls == 0).sum()))
    if PICK != 'track' and len(boxes):   # the hand on that side of the image, whatever the detector calls it
        cx = .5*(boxes[:, 0]+boxes[:, 2]); big = np.flatnonzero((boxes[:, 2]-boxes[:, 0])*(boxes[:, 3]-boxes[:, 1]) > 40*40)
        rr = np.array([big[np.argmin(cx[big]) if PICK == 'leftmost' else np.argmax(cx[big])]]) if len(big) else np.zeros(0, int)
    elif prev is not None and len(boxes):   # the detector sometimes reads the tracked hand as the other side (12-12 tube take, ZED: 77 of 1094 frames): when no box of
        ca = .5*(boxes[:, :2]+boxes[:, 2:]); da = np.linalg.norm(ca-prev, axis=1); reach = .5*prev_diag   # the wanted side continues the track but a box of the other side does, take it
        if not (len(rr) and da[rr].min() < reach) and da.min() < reach: rr = np.array([int(da.argmin())]); nfix += 1
    if not len(rr):
        for k in ('ok',): R[k].append(False)
        for k, sh in (('conf', ()), ('box', (4,)), ('joints', (21, 3)), ('verts', (778, 3)), ('cam_t', (3,)), ('kp2d', (21, 2)), ('go', (3, 3)), ('hp', (15, 3, 3)), ('betas', (10,))): R[k].append(np.full(sh, np.nan))
        continue
    if PICK != 'track': j = rr[0]
    elif prev is None: j = rr[np.argmax([(boxes[k, 2]-boxes[k, 0])*(boxes[k, 3]-boxes[k, 1]) for k in rr])]
    else: c = .5*(boxes[rr, :2]+boxes[rr, 2:]); j = rr[np.argmin(np.linalg.norm(c-prev, axis=1))]
    prev = .5*(boxes[j, :2]+boxes[j, 2:]); prev_diag = float(np.hypot(boxes[j, 2]-boxes[j, 0], boxes[j, 3]-boxes[j, 1]))
    ds = ViTDetDataset(cfg, img, boxes[j:j+1], np.array([IS_R]), rescale_factor=2.0)
    b = recursive_to(next(iter(torch.utils.data.DataLoader(ds, batch_size=1))), dev)
    with torch.no_grad(): o = model(b)
    pc = o['pred_cam']; pc[:, 1] = SGN*pc[:, 1]   # left hand: the crop was mirrored
    foc = cfg.EXTRA.FOCAL_LENGTH/cfg.MODEL.IMAGE_SIZE*b['img_size'].float().max()
    ct = cam_crop_to_full(pc, b['box_center'].float(), b['box_size'].float(), b['img_size'].float(), foc).detach().cpu().numpy()[0]
    J = o['pred_keypoints_3d'][0].cpu().numpy(); V = o['pred_vertices'][0].cpu().numpy(); f_ = float(foc); J[:, 0] *= SGN; V[:, 0] *= SGN
    P = (J+ct); kp = np.stack([f_*P[:, 0]/P[:, 2]+Wd/2., f_*P[:, 1]/P[:, 2]+H/2.], 1)
    mp = o['pred_mano_params']
    R['ok'].append(True); R['conf'].append(float(cf[j])); R['box'].append(boxes[j]); R['joints'].append(J); R['verts'].append(V); R['cam_t'].append(ct); R['kp2d'].append(kp)
    R['go'].append(mp['global_orient'][0, 0].cpu().numpy()); R['hp'].append(mp['hand_pose'][0].cpu().numpy()); R['betas'].append(mp['betas'][0].cpu().numpy())
    if i % 30 == 0: print(f.name, HAND, 'boxes', len(rr), 'conf %.2f' % cf[j], flush=True)
np.savez_compressed(out, **{k: np.array(v) for k, v in R.items()}, focal=float(foc), img_wh=np.array([Wd, H]), faces=(model.mano.faces if IS_R else model.mano.faces[:, [0, 2, 1]]).astype(np.int32), hand=HAND, frames=np.array([f.name for f in files]))
print('side read as the other hand by the detector, box taken anyway:', nfix, 'frames')
print('wrote', out, 'ok frames', int(np.sum(R['ok'])), '/', len(files))
