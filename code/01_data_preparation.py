# Code extracted from the attached BloodMNIST_DSProject.ipynb, Group 7.
# This is a sequential notebook source export, not a standalone executable script.
# Execute the full notebook in Colab, because later sections depend on earlier variables.

# %% Section cell 0
# # BloodMNIST: Blood Cell Classification
# ## Data Science Project | Random Forest and a Small CNN
# 
# ###Group Number: `(7)`
# ###Team members
# 
# | Hessa | Layla Al Homoud| Rawad Alshubber |

# %% Section cell 1
# ## 1. Discovery

# %% Section cell 2
# ### 1.1 Objective

# %% Section cell 4
# ### 1.1 Research questions

# %% Section cell 6
# ### 1.2 About The Dataset

# %% Section cell 8
# ## 2. Data Preparation — Hessa

# %% Section cell 9
# ### 2.1 Install the dataset package and import libraries

# %% Code cell 10
import importlib.util, subprocess, sys
if importlib.util.find_spec('medmnist') is None:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'medmnist==3.0.2'])
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import medmnist
from medmnist import BloodMNIST, INFO
from IPython.display import display, Markdown

SEED = 42
np.random.seed(SEED)
LOCAL_NPZ = None  # Example: '/content/bloodmnist.npz'; use 28x28 RGB data.
OUTPUT = Path('bloodmnist_outputs')
OUTPUT.mkdir(exist_ok=True)
print('MedMNIST version:', medmnist.__version__)

# %% Code cell 11
info = INFO['bloodmnist']
class_names = [info['label'][str(i)] for i in range(len(info['label']))]
N_CLASSES = len(class_names)
images, labels = {}, {}
if LOCAL_NPZ:
    with np.load(LOCAL_NPZ, allow_pickle=False) as bundle:
        for split in ['train','val','test']:
            images[split] = bundle[f'{split}_images'].copy()
            labels[split] = bundle[f'{split}_labels'].reshape(-1).astype(int)
else:
    for split in ['train','val','test']:
        dataset = BloodMNIST(split=split, download=True, size=28)
        images[split] = dataset.imgs
        labels[split] = dataset.labels.reshape(-1).astype(int)
summary = pd.DataFrame([{'split':s,'rows':len(images[s]),'shape':str(images[s].shape),
                         'dtype':str(images[s].dtype)} for s in images])
display(summary)
display(pd.DataFrame({'label':range(N_CLASSES),'cell_type':class_names}))
# Reset raw audit snapshots whenever the source data is loaded again.
raw_images = {s:x.copy() for s,x in images.items()}
raw_labels = {s:y.copy() for s,y in labels.items()}

# %% Section cell 12
# ####2.1.1 Data fields and their roles
# 
# | Variable | Type | Role |
# |---|---|---|
# | Image pixels | Numerical uint8, 0–255 | RGB image inputs, shape 28 × 28 × 3 |
# | Cell label | Categorical, encoded 0–7 | Prediction target |
# | Split | Categorical metadata | Training, validation or test membership |

# %% Section cell 13
# ### 2.2 Quality audit and exact-duplicate removal
# First report the original quality audit. Compare image hashes across all splits to detect conflicting labels. Conflicting labels stop processing for review.
# 
# For consistent labels, retain one copy per image, with fixed priority **train → validation → test**. Within each split, retain the first occurrence. Remove subsequent copies and their aligned labels; save each removal with its original split/index and retained location. This priority is fixed before modeling and does not use performance results. Keep raw arrays separately and rerun the audit after cleaning.
# 
# This changes the official split sizes. Report the new sample counts and describe results as a deduplicated project evaluation, not an exact reproduction of official benchmark scores. Exact pixel equality at 28 × 28 is our operational definition; it does not detect near duplicates or establish patient-level independence.

# %% Code cell 14
def audit_images(images, labels):
    quality_rows, fingerprints = [], {}
    for split, x in images.items():
        y = labels[split]
        assert x.ndim == 4 and x.shape[1:] == (28,28,3), 'Use the standard 28x28 RGB BloodMNIST file.'
        assert len(x) == len(y) and np.isfinite(x).all()
        assert x.dtype == np.uint8 and x.min() >= 0 and x.max() <= 255, 'Expected raw uint8 pixels, not normalized inputs.'
        assert set(np.unique(y)).issubset(set(range(N_CLASSES)))
        hashes = [hashlib.sha256(im.tobytes()).hexdigest() for im in x]
        fingerprints[split] = hashes
        check = pd.DataFrame({'hash':hashes,'label':y})
        conflicts = int((check.groupby('hash')['label'].nunique()>1).sum())
        quality_rows.append({'split':split,'missing_pixel_values':int(np.isnan(x).sum()),
            'min_pixel':int(x.min()),'max_pixel':int(x.max()),
            'constant_images':int((x.reshape(len(x),-1).std(axis=1)==0).sum()),
            'duplicate_images':len(hashes)-len(set(hashes)), 'conflicting_label_groups':conflicts})
    quality = pd.DataFrame(quality_rows)
    overlaps = {f'{a}/{b}':len(set(fingerprints[a]) & set(fingerprints[b]))
                for a,b in [('train','val'),('train','test'),('val','test')]}
    return quality, overlaps, fingerprints

# Reload the data cell if you intentionally want to replace these raw snapshots.
if 'raw_images' not in globals():
    raw_images = {s:x.copy() for s,x in images.items()}
    raw_labels = {s:y.copy() for s,y in labels.items()}
quality_before, overlaps_before, original_hashes = audit_images(raw_images, raw_labels)
print('BEFORE CLEANING')
display(quality_before)
print('Exact cross-split overlaps:', overlaps_before)
quality_before.to_csv(OUTPUT/'data_quality_before.csv',index=False)

all_records = pd.DataFrame([
    {'split':s,'original_index':i,'hash':h,'label':int(raw_labels[s][i])}
    for s in ['train','val','test'] for i,h in enumerate(original_hashes[s])])
conflict_hashes = all_records.groupby('hash')['label'].nunique()
conflict_hashes = conflict_hashes[conflict_hashes > 1].index
# Quarantine every occurrence of an ambiguous image; never guess its label.
conflict_hashes = set(conflict_hashes)
conflict_records = all_records[all_records['hash'].isin(conflict_hashes)].copy()
conflict_records.to_csv(OUTPUT/'label_conflicts.csv',index=False)
print('Conflicting image groups across all splits:', len(conflict_hashes))
print('Images quarantined:', len(conflict_records))
quarantine = {}
for split in ['train','val','test']:
    idx = conflict_records.loc[conflict_records['split'] == split, 'original_index'].to_numpy(dtype=int)
    quarantine[split+'_images'] = raw_images[split][idx]
    quarantine[split+'_labels'] = raw_labels[split][idx]
    quarantine[split+'_original_indices'] = idx
np.savez_compressed(OUTPUT/'quarantined_label_conflicts.npz', **quarantine)

seen, removed = {}, []
images, labels, original_indices = {}, {}, {}
for split in ['train','val','test']:
    keep = []
    for i,h in enumerate(original_hashes[split]):
        if h in conflict_hashes:
            removed.append({'removed_split':split,'removed_original_index':i,
                'retained_split':None,'retained_original_index':None,'hash':h,
                'reason':'conflicting_labels_quarantined'})
            continue
        if h in seen:
            retained_split, retained_index = seen[h]
            removed.append({'removed_split':split,'removed_original_index':i,
                'retained_split':retained_split,'retained_original_index':retained_index,'hash':h,
                'reason':'within_split' if retained_split == split else 'cross_split'})
        else:
            seen[h] = (split,i)
            keep.append(i)
    original_indices[split] = np.asarray(keep,dtype=int)
    images[split] = raw_images[split][original_indices[split]]
    labels[split] = raw_labels[split][original_indices[split]]
    assert len(images[split]) > 0
    assert set(np.unique(labels[split])) == set(np.unique(raw_labels[split])), 'A class was lost; review removals.'
removal_log = pd.DataFrame(removed,columns=['removed_split','removed_original_index','retained_split','retained_original_index','hash','reason'])
removal_log.to_csv(OUTPUT/'duplicate_removal_log.csv',index=False)
quality, overlaps, fingerprints = audit_images(images, labels)
assert not any(overlaps.values())
assert quality['duplicate_images'].sum() == 0
assert quality['conflicting_label_groups'].sum() == 0
print('AFTER CLEANING')
display(quality)
print('Exact cross-split overlaps:', overlaps)
removal_counts = pd.DataFrame([{'split':s,'before':len(raw_images[s]),'removed':len(raw_images[s])-len(images[s]),'after':len(images[s])} for s in images])
display(removal_counts)
quality.to_csv(OUTPUT/'data_quality_after.csv',index=False)
removal_counts.to_csv(OUTPUT/'split_counts_after_cleaning.csv',index=False)

# %% Section cell 15
# ### 2.3 Preparation decisions
# - Convert pixels from 0–255 to 0–1 using a fixed division by 255, requiring no fit on validation or test data.
# - Keep RGB channels and the official 28 × 28 resolution for both models.
# - Flatten images only for Random Forest; retain spatial layout for the CNN.
# - Keep labels as integer class IDs for sparse categorical cross-entropy.
# - Do not remove bright, dark or unusual images solely because they are extreme; inspect them first.
# - No augmentation is used in this baseline. Any later augmentation must be restricted to training data and evaluated through validation.

# %% Code cell 16
X = {s:x.astype('float32') / 255.0 for s,x in images.items()}
flat = {s:x.reshape(len(x),-1) for s,x in X.items()}
print('Random Forest input:', flat['train'].shape)
print('CNN input:', X['train'].shape)
assert flat['train'].shape[1] == 2352
assert set(np.unique(labels['train'])) == set(range(N_CLASSES))

# %% Section cell 17
# ### 2.4 Preparation Summary and Team Handoff
# The following cell writes a factual summary from the loaded data and audit results. It reports observed values rather than assuming the dataset is clean.

# %% Code cell 18
lines = ["### Data preparation results"]
for split in ['train', 'val', 'test']:
    row = quality.loc[quality['split'] == split].iloc[0]
    lines.append(f"- **{split}:** {len(images[split]):,} images; "
                 f"{int(row['missing_pixel_values'])} missing pixel values; "
                 f"{int(row['duplicate_images'])} exact duplicate images; "
                 f"{int(row['constant_images'])} constant images; "
                 f"pixel range {int(row['min_pixel'])}–{int(row['max_pixel'])}.")
lines.append(f"- **Cross-split exact image overlaps:** {overlaps}.")
lines.append("- Shape and label checks passed. No missing values or anomalies were artificially introduced.")
lines.append("- Images were normalized by dividing by 255. Exact duplicates were removed using train, validation, test priority. The original split sizes changed; see duplicate_removal_log.csv and split_counts_after_cleaning.csv. Constant images, if reported, require review.")
lines.append("- No imputation was needed for finite pixel arrays. Brightness extremes were not automatically removed because they may represent valid images.")
lines.append("- Random Forest inputs are flattened to 2,352 values per image. CNN inputs retain the 28 × 28 × 3 layout.")
text = '\n'.join(lines)
display(Markdown(text))
(OUTPUT / 'person1_preparation_summary.md').write_text(text, encoding='utf-8')

# %% Section cell 19
# ####2.4.1 Prepared Variables Available to the Team
# 
# | Variable | Contents |
# |---|---|
# | `images['train'/'val'/'test']` | Deduplicated RGB images |
# | `labels['train'/'val'/'test']` | Integer target labels |
# | `X['train'/'val'/'test']` | Normalized images for CNN |

