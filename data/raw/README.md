# Original image dataset

The original official `bloodmnist.npz` images and labels are **NOT** stored in this ZIP. There are no raw image files in the supplied notebook or available saved project folder. To get the complete RGB dataset:

```bash
python code/download_bloodmnist.py
```

This downloads `data/raw/bloodmnist.npz` from MedMNIST's official Zenodo record on an internet-connected machine and checks the downloaded archive against its expected MD5 checksum. Alternatively run `BloodMNIST(..., download=True)` in the supplied Google Colab notebook. Then use the notebook's `LOCAL_NPZ` variable if running from a local NPZ.

Official raw split counts: train 11,959, validation 1,712, test 3,421 (17,092 in total). The notebook removes exact duplicates, cross-split overlaps and conflicting-label images before training. Raw images are never represented by the Person 2 CSV feature table.
