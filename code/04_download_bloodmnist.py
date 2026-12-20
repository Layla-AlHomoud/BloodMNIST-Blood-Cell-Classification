"""Download the official 28x28 RGB BloodMNIST .npz archive from Zenodo.

Run from extracted project root: python code/download_bloodmnist.py
Requires internet connectivity. Dataset is CC BY 4.0; cite MedMNIST.
"""
from pathlib import Path
import hashlib
import urllib.request
import os

URL = 'https://zenodo.org/records/10519652/files/bloodmnist.npz?download=1'
EXPECTED_MD5 = '7053d0359d879ad8a5505303e11de1dc'
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT = PROJECT_ROOT / 'data' / 'raw' / 'bloodmnist.npz'

def file_md5(path):
    h=hashlib.md5()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

def download():
    OUT.parent.mkdir(parents=True,exist_ok=True)
    if OUT.exists() and file_md5(OUT)==EXPECTED_MD5:
        print('Data already downloaded and verified:',OUT)
        return
    tmp=OUT.with_suffix('.npz.part')
    try:
        req=urllib.request.Request(URL,headers={'User-Agent':'MedMNIST-BloodMNIST-Academic-Project/1.0'})
        with urllib.request.urlopen(req,timeout=120) as r, open(tmp,'wb') as f:
            while chunk:=r.read(1024*1024): f.write(chunk)
        actual=file_md5(tmp)
        if actual != EXPECTED_MD5:
            raise ValueError(f'MD5 mismatch: expected {EXPECTED_MD5}, got {actual}')
        os.replace(tmp,OUT)
        print('Downloaded and MD5-verified:',OUT)
        print('In Colab, set LOCAL_NPZ in the notebook to the uploaded .npz path,')
        print('or leave LOCAL_NPZ=None for the notebook to download it automatically.')
    finally:
        if tmp.exists(): tmp.unlink()

if __name__=='__main__': download()
