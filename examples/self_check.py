"""Reproduce three CPU reference examples from the original author environment.
Usage: python self_check.py --checkpoint /path/to/ESM3dG_weights_1_lora.ckpt
The checkpoint and licensed pretrained backbone must already be available.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,json,hashlib
from pathlib import Path
import torch
from ESM3dG import ESM3dG,ESM3dG_predict
p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);a=p.parse_args();D=Path(__file__).resolve().parent
c=json.loads((D/'expected_cpu.json').read_text());torch.set_num_threads(2);m=ESM3dG(a.checkpoint);ok=True
for r in c['examples']:
 path=D/r['structure'];assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256']
 for enabled in [False,True]:
  key='sigmoid_on' if enabled else 'off';_,pred,seq=ESM3dG_predict(m,str(path),sigmoid_on=enabled);assert seq==r['sequence'];delta=abs(pred[0]-r['expected_'+key]);passed=delta<=c['tolerance_kcal_mol'];ok &= passed
  print(r['name'],key,'prediction=',pred[0],'expected=',r['expected_'+key],'pass=',passed)
raise SystemExit(0 if ok else 1)
