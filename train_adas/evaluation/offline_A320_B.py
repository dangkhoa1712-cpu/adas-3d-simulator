from pathlib import Path
import sys, time, json, hashlib
import cv2, numpy as np
root=Path(__file__).resolve().parents[1]
ref=root.parent/'ADAS_XE/CAP_NHAT/2026-12-07_perf_A/reference'
sys.path[:0]=[str(ref),str(root)]
from experiment_runtime import ExperimentModel,find_model
from road_assessment import assess
from deployment.pi_adas_adapter import PiADASModelAdapter
cv2.setNumThreads(1)
ds=root/'datasets/synth_full_v1'
entries=(ds/'splits/test.txt').read_text().split()
real=sorted((ref.parent/'frames').glob('*.png'))
record=find_model('trilitenet-tiny-320-fp32')
report={}
for name in ['A','B1_pirep_small_320x240','B1_pirep_small_320x240_v2','B1_pirep_nano_320x240']:
    path=ref/record['path'] if name=='A' else root/'checkpoints'/name/(name+'_best.onnx')
    model=ExperimentModel(record,4,False) if name=='A' else PiADASModelAdapter(path,4)
    sums=np.zeros(7); times=[]; valid=0
    for i,k in enumerate(entries):
        f=cv2.imread(str(ds/'images'/(k+'.jpg')))
        h,w=f.shape[:2]
        start=time.perf_counter()
        (b,r,l),_=model.predict(f,.25,.45)
        if i>=5: times.append((time.perf_counter()-start)*1000)
        gt=cv2.imread(str(ds/'masks_road'/(k+'.png')),0)==1
        gl=cv2.imread(str(ds/'masks_lane'/(k+'.png')),0)>0
        assert r.shape==l.shape==gt.shape and b.shape[1]==6
        truth=[]
        for line in (ds/'labels_det'/(k+'.txt')).read_text().splitlines():
            c,x,y,a,d=map(float,line.split())
            if c in (0,1): truth.append(np.array([x-a/2,y-d/2,x+a/2,y+d/2])*[w,h,w,h])
        pred=[x[:4] for x in sorted(b,key=lambda x:-x[4]) if int(x[5]) in (0,1)]
        n=len(truth)
        for p in pred:
            if not truth: break
            q=np.array(truth)
            inter=np.prod(np.maximum(0,np.minimum(p[2:],q[:,2:])-np.maximum(p[:2],q[:,:2])),axis=1)
            iou=inter/np.maximum(1e-8,np.prod(p[2:]-p[:2])+np.prod(q[:,2:]-q[:,:2],axis=1)-inter)
            if iou.max()>=.5: truth.pop(iou.argmax())
        sums += [np.sum(gt&(r>0)),np.sum(gt|(r>0)),2*np.sum(gl&(l>0)),gl.sum()+(l>0).sum(),n-len(truth),len(pred),n]
    for p in real:
        (b,r,l),_=model.predict(cv2.imread(str(p)),.25,.45)
        valid+=int(bool(assess(r,l).get('ego_valid')))
    a,u,t,d,m,p,g=sums
    report[name]=dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),images=len(entries),road_iou=a/u,lane_f1=t/d,vehicle_precision=m/max(p,1),vehicle_recall=m/g,median_ms=float(np.median(times)),pi_frames=len(real),ego_valid=valid)
    print(name,report[name],flush=True)
    (root/'reports/offline_A320_B_comparison.json').write_text(json.dumps(report,indent=2))
