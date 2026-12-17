from pathlib import Path
import hashlib,shutil,json
src=Path('MODEL_ADAS_CODEX')
for line in (src/'SHA256SUMS').read_text().splitlines():
    h,n=line.split('  ',1)
    assert hashlib.sha256((src/n).read_bytes()).hexdigest()==h,n
out=Path('test_results/fix8v_AB')
shutil.copytree(src,out,dirs_exist_ok=True)
for n in ['pi_adas_adapter.py','ego_lane.py']:
    shutil.copy2(Path('deployment')/n,out/n)
models=json.loads((src/'models.json').read_text())
for key,arch in [('B','B1_pirep_small_320x240_v2'),('B1','B1_pirep_small_320x240')]:
    p=Path('checkpoints')/arch/(arch+'_best.onnx')
    shutil.copy2(p,out/(key+'.onnx'))
    models.append(dict(id=key,path=key+'.onnx',family='pirep',input=[1,3,240,320],precision='fp32',backend='onnxruntime',bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
(out/'models.json').write_text(json.dumps(models,indent=2))
(out/'SHA256SUMS').rename(out/'ORIGINAL_SHA256SUMS')
print('Source hash OK')
