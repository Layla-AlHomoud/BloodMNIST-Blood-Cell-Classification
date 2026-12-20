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

# %% Section cell 20
# ## 3. Exploratory Data Analysis — Layla
# 
# The EDA uses **only the cleaned training split** from Part 1. This prevents information from the validation or test sets from influencing the exploratory decisions. We inspect class balance, representative images, image brightness/contrast, RGB-channel summaries, and relationships among simple image features. These features are for interpretation; the Random Forest baseline uses the full flattened RGB pixels.

# %% Section cell 21
# ### 3.1 Class Distribution and Sample Images

# %% Code cell 22
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")
train_y = np.asarray(labels['train']).reshape(-1)
train_imgs = np.asarray(images['train'])
assert len(train_imgs) == len(train_y)
assert len(class_names) == N_CLASSES

# Short labels are for figures only. The complete official names remain unchanged
# in class_names and in all exported tables.
class_plot_names = [
    'Immature granulocytes' if 'immature granulocytes' in name.lower()
    else name.capitalize()
    for name in class_names
]

counts = pd.Series(train_y).value_counts().reindex(range(N_CLASSES), fill_value=0)
class_summary = pd.DataFrame({
    'class_id': range(N_CLASSES),
    'class_name': class_names,
    'train_count': counts.to_numpy(),
})
class_summary['train_percent'] = 100 * class_summary['train_count'] / len(train_y)
display(class_summary)
class_summary.to_csv(OUTPUT / 'person2_class_distribution.csv', index=False)

# Horizontal bars keep all class names readable.
fig, ax = plt.subplots(figsize=(10, 5.2))
order = np.argsort(class_summary['train_count'].to_numpy())
ax.barh([class_plot_names[i] for i in order],
        class_summary['train_count'].to_numpy()[order], color='#3976aa')
ax.set(title='BloodMNIST: cleaned training class distribution',
       xlabel='Number of training images', ylabel='')
ax.grid(axis='x', alpha=.2)
for row, count in enumerate(class_summary['train_count'].to_numpy()[order]):
    ax.text(count + 12, row, f'{count:,}', va='center', fontsize=9)
ax.set_xlim(0, class_summary['train_count'].max() * 1.13)
plt.tight_layout()
fig.savefig(OUTPUT / 'person2_class_distribution.png', dpi=160, bbox_inches='tight')
plt.show()

# Each panel has three images and a readable title; no clipped row labels.
rng = np.random.default_rng(SEED)
fig, axes = plt.subplots(4, 2, figsize=(12, 11), constrained_layout=True)
for cls, ax in enumerate(axes.flat):
    available = np.flatnonzero(train_y == cls)
    sample_ids = rng.choice(available, size=min(3, len(available)), replace=False)
    tiles = [train_imgs[i] for i in sample_ids]
    while len(tiles) < 3:
        tiles.append(np.full_like(train_imgs[0], 255))
    gap = np.full((28, 4, 3), 255, dtype=np.uint8)
    strip = np.concatenate([tiles[0], gap, tiles[1], gap, tiles[2]], axis=1)
    ax.imshow(strip, interpolation='nearest')
    ax.set_title(class_plot_names[cls], fontsize=11, pad=8)
    ax.axis('off')
fig.suptitle('Three random cleaned training images per class (28 × 28 RGB)', fontsize=14)
fig.savefig(OUTPUT / 'person2_sample_images.png', dpi=160, bbox_inches='tight')
plt.show()

# %% Section cell 23
# ### 3.2 Image Feature Summaries and Univariate Plots
# 
# For each training image, calculate mean RGB intensity, grayscale-equivalent brightness, grayscale standard deviation (contrast), and the average red, green and blue intensities. These descriptive summaries help explain image variability; they are **not** additional model inputs.

# %% Code cell 24
# All values below use the already normalized training images from Part 1.
train_x = X['train']
rgb_mean = train_x.mean(axis=(1, 2))
luminance = (train_x * np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)).sum(axis=3)

eda_df = pd.DataFrame({
    'class_id': train_y,
    'class_name': [class_names[int(i)] for i in train_y],
    'brightness': luminance.mean(axis=(1, 2)),
    'contrast': luminance.std(axis=(1, 2)),
    'red_mean': rgb_mean[:, 0],
    'green_mean': rgb_mean[:, 1],
    'blue_mean': rgb_mean[:, 2],
})
display(eda_df[['brightness','contrast','red_mean','green_mean','blue_mean']].describe().round(3))
eda_df.to_csv(OUTPUT / 'person2_training_image_features.csv', index=False)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(eda_df['brightness'], bins=35, ax=axes[0], color='#3976aa')
axes[0].set(title='Training-image mean brightness', xlabel='Brightness (0–1)')
sns.histplot(eda_df['contrast'], bins=35, ax=axes[1], color='#bc7842')
axes[1].set(title='Training-image grayscale contrast', xlabel='Contrast (0–1)')
plt.tight_layout()
fig.savefig(OUTPUT / 'person2_univariate_distributions.png', dpi=160)
plt.show()

fig, ax = plt.subplots(figsize=(8, 4))
sns.boxplot(data=eda_df.melt(id_vars='class_name',
                            value_vars=['red_mean', 'green_mean', 'blue_mean'],
                            var_name='channel', value_name='mean_intensity'),
            x='channel', y='mean_intensity', ax=ax)
ax.set(title='RGB channel mean-intensity distributions', ylabel='Mean intensity (0–1)', xlabel='')
plt.tight_layout()
fig.savefig(OUTPUT / 'person2_rgb_boxplot.png', dpi=160)
plt.show()

# %% Section cell 25
# ### 3.3 Bivariate and Multivariate Analysis
# 
# Compare brightness and contrast across cell types, examine average RGB intensities by class, and measure correlations among the descriptive features. A small reproducible sample is used for the scatterplot to keep the visualization readable.

# %% Code cell 26
feature_cols = ['brightness', 'contrast', 'red_mean', 'green_mean', 'blue_mean']
by_class = eda_df.groupby('class_name', observed=True)[feature_cols].mean().reindex(class_names)
display(by_class.round(3))
by_class.to_csv(OUTPUT / 'person2_feature_means_by_class.csv')

fig, ax = plt.subplots(figsize=(10, 5.6))
sns.heatmap(by_class.set_axis(class_plot_names, axis='index'),
            annot=True, fmt='.2f', cmap='Blues', ax=ax)
ax.set(title='Mean image features by blood cell class', xlabel='Image feature', ylabel='')
ax.tick_params(axis='y', labelrotation=0)
plt.tight_layout()
fig.savefig(OUTPUT / 'person2_class_feature_heatmap.png', dpi=160, bbox_inches='tight')
plt.show()

sample_n = min(2000, len(eda_df))
scatter_df = eda_df.sample(n=sample_n, random_state=SEED).copy()
plot_name_map = dict(enumerate(class_plot_names))
scatter_df['plot_class'] = scatter_df['class_id'].map(plot_name_map)
fig, ax = plt.subplots(figsize=(10.5, 6))
sns.scatterplot(data=scatter_df, x='brightness', y='contrast', hue='plot_class',
                hue_order=class_plot_names, alpha=.65, s=24, ax=ax)
ax.set(title=f'Brightness vs. contrast ({sample_n:,} sampled training images)')
ax.legend(title='Cell class', bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=9)
plt.tight_layout()
fig.savefig(OUTPUT / 'person2_brightness_contrast_scatter.png',
            dpi=160, bbox_inches='tight')
plt.show()

fig, ax = plt.subplots(figsize=(7, 5))
sns.heatmap(eda_df[feature_cols].corr(), annot=True, fmt='.2f',
            vmin=-1, vmax=1, cmap='coolwarm', center=0, ax=ax)
ax.set(title='Correlations among descriptive image features')
plt.tight_layout()
fig.savefig(OUTPUT / 'person2_feature_correlations.png', dpi=160)
plt.show()

# %% Section cell 27
# ### 3.4 EDA Findings
# 
# The following cell generates factual observations directly from the cleaned training data rather than inserting assumed results. Differences in color or brightness can be informative, but they do not by themselves prove that a classifier can distinguish all eight cell types. Pixel-level spatial patterns may matter, motivating the later CNN comparison.

# %% Code cell 28
largest = class_summary.loc[class_summary['train_count'].idxmax()]
smallest = class_summary.loc[class_summary['train_count'].idxmin()]
ratio = largest['train_count'] / max(int(smallest['train_count']), 1)
brightest = by_class['brightness'].idxmax()
darkest = by_class['brightness'].idxmin()
findings = (
    "### EDA findings (cleaned training split)\n"
    f"- The dataset contains **{len(train_y):,} training images** across **{N_CLASSES} classes**.\n"
    f"- The most frequent class is **{largest['class_name']}** "
    f"({int(largest['train_count']):,} images); the least frequent is "
    f"**{smallest['class_name']}** ({int(smallest['train_count']):,} images).\n"
    f"- The largest-to-smallest class-count ratio is **{ratio:.2f}:1**, "
    "so class-aware metrics are important.\n"
    f"- The class with the highest average brightness is **{brightest}**; "
    f"the lowest is **{darkest}**. These are descriptive findings, not model accuracy claims.\n"
    "- Visual inspection and feature summaries indicate why it is useful to compare "
    "a flattened-pixel Random Forest with a spatial CNN.\n"
    "- All plots and tables in this section are derived from training data only."
)
display(Markdown(findings))
(OUTPUT / 'person2_eda_findings.md').write_text(findings, encoding='utf-8')

# %% Section cell 29
# ## 4. Models' Planning — Layla

# %% Section cell 30
# ### 4.1 Modeling Approach and Justification
# 
# **Task:** Eight-class image classification using the cleaned official BloodMNIST splits.
# 
# **Random Forest baseline:** A tree ensemble trained on the 2,352 flattened normalized RGB pixel values per image. It is a practical, non-neural baseline, can capture nonlinear pixel relationships, and needs no feature scaling beyond the shared preprocessing. Its limitation is that flattening removes explicit spatial-neighborhood structure.
# 
# **Small CNN:** Uses the original 28 × 28 × 3 image tensor to learn local spatial patterns. Person 3 owns the CNN architecture, training, and final cross-model comparison.

# %% Section cell 31
# ### 4.2 Validation Strategy and Evaluation Metrics
# 
# 1. Fit each Random Forest candidate **only on `flat['train']` and `labels['train']`**.
# 2. Compare candidates on the untouched validation split. Choose by **macro F1**, breaking ties using accuracy.
# 3. Do not tune on test data and do not merge validation/test into the training set for this baseline.
# 4. Save the selected model and validation predictions for reproducibility. Person 3 will evaluate both finalized models on the test set.
# 

# %% Section cell 32
# ## 5. Model Building

# %% Section cell 33
# ### 5.1 Random Forest: Training and Validation — Layla
# 
# Fit two manageable baseline configurations using the full flattened RGB images. We choose the better model using validation macro F1, not the test set. The final test evaluation and Random Forest–CNN comparison belong to Person 3.
# 
# > **Runtime:** Fitting two forests on ~12k images × 2,352 features may take several minutes on Colab CPU. Do not interrupt the cell during training.

# %% Code cell 34
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score, classification_report, confusion_matrix)
from sklearn.model_selection import ParameterGrid
from joblib import dump
import time

X_train_rf = np.asarray(flat['train'], dtype=np.float32)
X_val_rf = np.asarray(flat['val'], dtype=np.float32)
y_train_rf = np.asarray(labels['train']).reshape(-1)
y_val_rf = np.asarray(labels['val']).reshape(-1)
assert X_train_rf.shape[1] == X_val_rf.shape[1] == 2352
assert len(X_train_rf) == len(y_train_rf)
assert len(X_val_rf) == len(y_val_rf)

# Fixed, small search for an interpretable, reproducible baseline.
rf_candidates = [
    dict(n_estimators=100, max_depth=20, min_samples_leaf=2),
    dict(n_estimators=160, max_depth=None, min_samples_leaf=1),
]
rf_models = []
rf_scores = []
for run_id, params in enumerate(rf_candidates, start=1):
    start = time.perf_counter()
    model = RandomForestClassifier(
        **params, max_features='sqrt', class_weight='balanced_subsample',
        random_state=SEED, n_jobs=-1
    )
    model.fit(X_train_rf, y_train_rf)
    val_pred = model.predict(X_val_rf)
    row = {
        'candidate': run_id, **params,
        'accuracy': accuracy_score(y_val_rf, val_pred),
        'macro_f1': f1_score(y_val_rf, val_pred, labels=list(range(N_CLASSES)),
                             average='macro', zero_division=0),
        'weighted_f1': f1_score(y_val_rf, val_pred, labels=list(range(N_CLASSES)),
                                average='weighted', zero_division=0),
        'balanced_accuracy': balanced_accuracy_score(y_val_rf, val_pred),
        'fit_seconds': round(time.perf_counter() - start, 1)
    }
    rf_models.append(model)
    rf_scores.append(row)
    print(f"Candidate {run_id} complete: validation macro F1={row['macro_f1']:.4f}, "
          f"accuracy={row['accuracy']:.4f}, fit={row['fit_seconds']}s")

rf_results = pd.DataFrame(rf_scores)
display(rf_results.round(4))
rf_results.to_csv(OUTPUT / 'person2_rf_candidate_validation.csv', index=False)

# Choose using validation only; no test data are accessed here.
best_idx = int(rf_results.sort_values(
    ['macro_f1', 'accuracy'], ascending=[False, False]
).iloc[0]['candidate']) - 1
rf_model = rf_models[best_idx]
rf_best_params = rf_candidates[best_idx]
rf_val_predictions = rf_model.predict(X_val_rf)
rf_val_probabilities = rf_model.predict_proba(X_val_rf)
rf_val_metrics = rf_results.iloc[best_idx].to_dict()

print('Selected candidate:', best_idx + 1, rf_best_params)
print('Validation classification report:')
print(classification_report(y_val_rf, rf_val_predictions,
                            labels=list(range(N_CLASSES)),
                            target_names=class_names, zero_division=0))

# %% Section cell 35
# ### 5.1.1 Per-class Validation Limitations — Layla
# 
# Overall accuracy can hide weaker performance for individual blood cell types. The table below calculates **validation recall, precision, and F1** for every class, identifies the two lowest-recall classes, and saves the detailed metrics for the final comparison. The model is **not** evaluated on the test split here.

# %% Code cell 36
rf_report = classification_report(
    y_val_rf, rf_val_predictions, labels=list(range(N_CLASSES)),
    target_names=class_names, output_dict=True, zero_division=0
)
rf_per_class = pd.DataFrame([
    {'class_id': i, 'class_name': class_names[i],
     'precision': rf_report[class_names[i]]['precision'],
     'recall': rf_report[class_names[i]]['recall'],
     'f1_score': rf_report[class_names[i]]['f1-score'],
     'support': int(rf_report[class_names[i]]['support'])}
    for i in range(N_CLASSES)
])
display(rf_per_class.round(3))
rf_per_class.to_csv(OUTPUT / 'person2_rf_validation_per_class_metrics.csv', index=False)

fig, ax = plt.subplots(figsize=(10, 5))
ax.barh(class_plot_names, rf_per_class['recall'], color='#3976aa')
ax.invert_yaxis()
ax.set(xlim=(0, 1.08), xlabel='Recall on validation split',
       title='Random Forest validation recall by blood cell class')
for i, value in enumerate(rf_per_class['recall']):
    ax.text(min(value + .015, 1.015), i, f'{value:.0%}', va='center', fontsize=9)
plt.tight_layout()
fig.savefig(OUTPUT / 'person2_rf_validation_recall_by_class.png',
            dpi=160, bbox_inches='tight')
plt.show()

weakest = rf_per_class.nsmallest(2, 'recall')
weak_str = '; '.join(
    f"{row['class_name']} ({row['recall']:.0%} recall)"
    for _, row in weakest.iterrows()
)
limitation_note = (
    '### Random Forest validation limitations\n'
    f'- The two lowest-recall classes are **{weak_str}**.\n'
    '- These results indicate missed examples in those classes even though overall accuracy is higher.\n'
    '- A CNN may help by learning spatial patterns, but this must be checked using the '
    'same held-out test split in Part 3; improvement is not assumed.\n'
    '- This is a benchmark on a curated image dataset, not a clinical diagnostic model.\n'
)
display(Markdown(limitation_note))
(OUTPUT / 'person2_rf_validation_limitations.md').write_text(
    limitation_note, encoding='utf-8'
)

# %% Code cell 37
from sklearn.metrics import ConfusionMatrixDisplay

cm = confusion_matrix(y_val_rf, rf_val_predictions, labels=list(range(N_CLASSES)))
fig, ax = plt.subplots(figsize=(10.5, 8))
ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_plot_names).plot(
    ax=ax, xticks_rotation=35, cmap='Blues', colorbar=False, values_format='d'
)
ax.set_title('Selected Random Forest — validation confusion matrix (not test)')
plt.setp(ax.get_xticklabels(), ha='right', fontsize=9)
plt.setp(ax.get_yticklabels(), fontsize=9)
plt.tight_layout()
fig.savefig(OUTPUT / 'person2_rf_validation_confusion_matrix.png',
            dpi=160, bbox_inches='tight')
plt.show()

rf_val_df = pd.DataFrame({
    'true_label_id': y_val_rf,
    'predicted_label_id': rf_val_predictions,
    'true_class': [class_names[int(i)] for i in y_val_rf],
    'predicted_class': [class_names[int(i)] for i in rf_val_predictions],
})
for k, name in enumerate(class_names):
    rf_val_df[f'prob_class_{k}'] = rf_val_probabilities[:, k]
rf_val_df.to_csv(OUTPUT / 'person2_rf_validation_predictions.csv', index=False)

# Artifacts for Person 3; the test split is intentionally untouched.
dump(rf_model, OUTPUT / 'person2_random_forest.joblib', compress=3)
pd.DataFrame({'class_id': range(N_CLASSES), 'class_name': class_names}).to_csv(
    OUTPUT / 'person2_label_mapping.csv', index=False
)
summary_rf = (
    "### Random Forest validation summary\n"
    f"- Selected configuration: {rf_best_params}\n"
    f"- Validation accuracy: {rf_val_metrics['accuracy']:.4f}\n"
    f"- Validation macro F1: {rf_val_metrics['macro_f1']:.4f}\n"
    f"- Validation weighted F1: {rf_val_metrics['weighted_f1']:.4f}\n"
    f"- Validation balanced accuracy: {rf_val_metrics['balanced_accuracy']:.4f}\n"
    "- These metrics are **validation results**, not final test results.\n"
    "- Person 3 should evaluate the saved model on `flat['test']` "
    "only during the final model comparison."
)
display(Markdown(summary_rf))
(OUTPUT / 'person2_rf_validation_summary.md').write_text(summary_rf, encoding='utf-8')
print('Saved Person 2 outputs to:', OUTPUT.resolve())

# %% Section cell 38
# ### 5.1.2 Save the Model and Results Permanently — Layla
# 
# **Run this cell after the Random Forest training and evaluation cells.** Colab's `/content/bloodmnist_outputs` directory is temporary. The cell below asks for Google Drive authorization and copies all Person 2 files (including the trained `.joblib` model, CSV tables, plots, and validation summaries) into **your own Google Drive** at `MyDrive/BloodMNIST_Group_Project/Person2_Layla`. The original shared notebook and the other team members' files are not modified by this export.
# 
# If you are reopening the notebook in a fresh runtime, run Parts 1 and 2 first so that the model file exists before saving. The notebook itself does not contain the trained `.joblib` bytes.

# %% Code cell 39
from google.colab import drive
from pathlib import Path
import shutil

#UN-COMMENT BELOW STATEMENT TO MOUNT AND SAVE TO GOOGLE DRIVE
#drive.mount('/content/drive')

save_dir = Path('/content/drive/MyDrive/BloodMNIST_Group_Project/Person2_Layla')
save_dir.mkdir(parents=True, exist_ok=True)

model_file = OUTPUT / 'person2_random_forest.joblib'
if not model_file.is_file():
    raise FileNotFoundError(
        'The trained Random Forest model is missing. Run Part 1 and '
        'the Part 2 Random Forest cells before saving to Drive.'
    )

person2_files = sorted(p for p in OUTPUT.glob('person2_*') if p.is_file())
for source_file in person2_files:
    shutil.copy2(source_file, save_dir / source_file.name)

print(f'Saved {len(person2_files)} Person 2 files to: {save_dir}')
print('Model:', save_dir / model_file.name)
print('All files remain in Google Drive after the Colab session ends.')

# %% Section cell 41
# ### 5.2 Small CNN: Architecture and Training — Rawad

# %% Section cell 43
# ####5.2.1 Prepare Data For CNN

# %% Code cell 45
X['train'].shape, X['val'].shape, X['test'].shape

# %% Code cell 47
import torch

cnn_splits = {
    "X_train": torch.from_numpy(X["train"]),
    "y_train": torch.from_numpy(labels["train"]),
    "X_val": torch.from_numpy(X["val"]),
    "y_val": torch.from_numpy(labels["val"]),
    "X_test": torch.from_numpy(X["test"]),
    "y_test": torch.from_numpy(labels["test"]),
}

# %% Code cell 49
for split in cnn_splits:
  print(f"{split}: {cnn_splits[split].shape}")

# %% Code cell 51
for split in cnn_splits:
  if cnn_splits[split].shape[1:] == (28, 28, 3):
    cnn_splits[split] = cnn_splits[split].permute(0, 3, 1, 2)

for split in cnn_splits:
  print(f"{split}: {cnn_splits[split].shape}")

# %% Section cell 52
# ####5.2.2 CNN Model Class

# %% Code cell 53
import torch
from torch import nn
from torch.nn.modules.activation import ReLU
from torch.nn.modules import padding
from torch.nn.modules.conv import Conv2d

#Hyperparameters
HIDDEN_UNITS = 32
KERNEL_SIZE = 3
STRIDE = 1
PADDING = 1
KERNEL_SIZE_POOL = 2

#DATA SHAPES, AS INT
INPUT_SHAPE = 3 #channels
OUTPUT_SHAPE = 8 #label count

#expected input shape: (batch, channels, H, W) --> (1, 3, 28, 28)

class BloodMNISTCNN(nn.Module):
  """Model that replicates the TinyVGG.
  from the CNN explainer website."""

  def __init__(self, input_shape: int = INPUT_SHAPE,
               hidden_units: int = HIDDEN_UNITS,
               output_shape: int = OUTPUT_SHAPE):

    super().__init__()

    #CNN blocks
    self.conv_block_1 = nn.Sequential (
        nn.Conv2d(
            in_channels=input_shape,
            out_channels=hidden_units,
            kernel_size=KERNEL_SIZE,
            stride=STRIDE,
            padding=PADDING
        ),
        nn.ReLU(),
        nn.Conv2d(
            in_channels=hidden_units,
            out_channels=hidden_units,
            kernel_size=KERNEL_SIZE,
            stride=STRIDE,
            padding=PADDING
        ),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=KERNEL_SIZE_POOL)
    )
    self.conv_block_2 = nn.Sequential(
        nn.Conv2d(
            in_channels=hidden_units,
            out_channels=hidden_units,
            kernel_size=KERNEL_SIZE,
            stride=STRIDE,
            padding=PADDING
        ),
        nn.ReLU(),
        nn.Conv2d(
            in_channels=hidden_units,
            out_channels=hidden_units,
            kernel_size=KERNEL_SIZE,
            stride=STRIDE,
            padding=PADDING
        ),
        nn.ReLU()
    )
    #linear classification layer
    self.classifier = nn.Sequential(
        nn.Flatten(),
        nn.Linear(
            in_features=hidden_units * 14 * 14,
            out_features=output_shape
        )
    )

  def forward(self, x):
    x = self.conv_block_1(x)
    x = self.conv_block_2(x)
    x = self.classifier(x)

    return x

# %% Code cell 55
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)

cnn_model = BloodMNISTCNN().to(device)

for name, param in cnn_model.state_dict().items():
  print(f"{name}: {param.shape}")

# %% Code cell 57
cnn_model(cnn_splits['X_train'][:1].to(device))

# %% Section cell 58
# ### 5.3 CNN Training & Evaluation — Rawad

# %% Section cell 59
# ####5.3.1 Optimizer, Loss, and Accuracy

# %% Code cell 60
import torch
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(cnn_model.parameters(), lr=0.0005)
def accuracy_fn(logits, y_true):
    preds = logits.argmax(dim=1)
    return (preds == y_true.reshape(-1)).float().mean().item()

# %% Section cell 61
# ####5.3.2 Training Function

# %% Code cell 62
from torch.utils.data import DataLoader, TensorDataset
from copy import deepcopy

torch.manual_seed(42)

def train_step(
    model: torch.nn.Module,
    cnn_splits: dict,
    loss_fn: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    accuracy_fn,
    epochs = 80,
    batch_size=64,
    device: torch.device = device):

  #optimizer (Adam) lr decay scheduler
  scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5, #halve the current learning rate
    patience=5,
  )

  #keep track of best validation score
  best_val_acc = -1.0

  train_loader = DataLoader(
      TensorDataset(cnn_splits["X_train"], cnn_splits["y_train"]),
      batch_size=batch_size,
      shuffle=True
  )
  val_loader = DataLoader(
      TensorDataset(cnn_splits["X_val"], cnn_splits["y_val"]),
      batch_size=batch_size
  )

  for epoch in range(epochs):
    print(f"epoch: {epoch} | ")

    #training loop
    train_loss, train_acc = 0, 0

    model.train()

    for X, y in train_loader:

      X, y = X.to(device), y.to(device)

      train_pred = model(X)
      step_loss = loss_fn(train_pred, y)

      optimizer.zero_grad()
      step_loss.backward()
      optimizer.step()

      batch_count = y.size(0)
      train_loss += step_loss.item() * batch_count
      train_acc += accuracy_fn(train_pred, y) * batch_count

    train_loss /= len(train_loader.dataset)
    train_acc /= len(train_loader.dataset)

    ##validation loop

    val_loss, val_acc = 0, 0
    model.eval()

    with torch.inference_mode():
      for X_val, y_val in val_loader:
        X_val, y_val = X_val.to(device), y_val.to(device)
        #1- forward pass
        val_pred = model(X_val)
        #2- calculate loss
        val_step_loss = loss_fn(val_pred, y_val)
        #3- val accuracy
        batch_count = y_val.size(0)
        val_loss += val_step_loss.item() * batch_count
        val_acc += accuracy_fn(val_pred, y_val) * batch_count

    val_loss /= len(val_loader.dataset)
    val_acc /= len(val_loader.dataset)

    #update model with best val
    if val_acc > best_val_acc:
      best_val_acc = val_acc
      best_epoch = epoch + 1
      best_weights = deepcopy(model.state_dict())

    #keep track of lr (MIN)
    old_lr = optimizer.param_groups[0]["lr"]
    scheduler.step(val_loss)
    new_lr = optimizer.param_groups[0]["lr"]

    if new_lr < old_lr:
        print(f"Epoch {epoch + 1}: LR reduced from {old_lr:.6g} to {new_lr:.6g}")

    #print out what's happenin'
    print(f"Train loss: {train_loss:.4f} | Train acc: {train_acc:.2%} Val loss: {val_loss:.4f} | Val acc:  {val_acc:.2%}")

  #load the best parameters
  model.load_state_dict(best_weights)
  print(f"Restored epoch {best_epoch} | Best val accuracy: {best_val_acc:.2%}")

# %% Section cell 63
# ####5.3.2 Start Training

# %% Code cell 64
torch.manual_seed(42)

train_step(cnn_model, cnn_splits, loss_fn,
           optimizer, accuracy_fn)

# %% Section cell 66
# ####5.3.3 CNN Evaluation Metric

# %% Code cell 68
cnn_model.eval()
cnn_val_predictions = []

with torch.inference_mode():
    for batch in cnn_splits["X_val"].split(64):
        logits = cnn_model(batch.to(device))
        cnn_val_predictions.extend(logits.argmax(dim=1).cpu().tolist())

y_val = labels["val"]
cnn_val_metrics = {
    "accuracy": accuracy_score(y_val, cnn_val_predictions),
    "macro_f1": f1_score(y_val, cnn_val_predictions, average="macro", zero_division=0),
    "weighted_f1": f1_score(y_val, cnn_val_predictions, average="weighted", zero_division=0),
    "balanced_accuracy": balanced_accuracy_score(y_val, cnn_val_predictions),
}

print("CNN validation metrics")
for metric, value in cnn_val_metrics.items():
    print(f"{metric}: {value:.4f}")

print("\nCNN validation classification report")
print(classification_report(
    y_val, cnn_val_predictions, labels=range(N_CLASSES),
    target_names=class_names, digits=4, zero_division=0
))

# %% Section cell 69
# ## 6. Evaluation and Comparison — Rawad

# %% Section cell 70
# ### 6.1 Test Performance and Model Comparison

# %% Code cell 72
y_test = labels["test"]
rf_pred = rf_model.predict(flat["test"])

cnn_model.eval()
cnn_pred = []
with torch.inference_mode():
    for batch in cnn_splits["X_test"].split(64):
        logits = cnn_model(batch.to(device))
        cnn_pred.extend(logits.argmax(dim=1).cpu().tolist())

predictions = {"Random Forest": rf_pred, "CNN": np.array(cnn_pred)}

scores = {}
for name, pred in predictions.items():
    scores[name] = {
        "Accuracy": accuracy_score(y_test, pred),
        "Balanced accuracy": balanced_accuracy_score(y_test, pred),
        "Macro F1": f1_score(y_test, pred, average="macro", zero_division=0),
        "Weighted F1": f1_score(y_test, pred, average="weighted", zero_division=0)
    }

test_results = pd.DataFrame(scores)
display(test_results.round(4))

ax = test_results.plot.bar(figsize=(8, 4), rot=0, ylim=(0, 1.05))
ax.set(title="Model performance on the cleaned test set", ylabel="Score")
plt.tight_layout()
plt.show()

# %% Section cell 73
# ### 6.2 Confusion Matrices and Per-Class Metrics

# %% Code cell 75
fig, axes = plt.subplots(1, 2, figsize=(16, 6), constrained_layout=True)

for ax, (name, pred) in zip(axes, predictions.items()):
    cm = confusion_matrix(y_test, pred, labels=range(N_CLASSES), normalize="true")
    sns.heatmap(
        cm, ax=ax, annot=True, fmt=".0%", cmap="Blues",
        vmin=0, vmax=1, cbar=False,
        xticklabels=class_plot_names, yticklabels=class_plot_names
    )
    ax.set(title=name, xlabel="Predicted class", ylabel="True class")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    ax.tick_params(axis="y", labelrotation=0)

plt.show()

for name, pred in predictions.items():
    print(name)
    print(classification_report(
        y_test, pred, labels=range(N_CLASSES),
        target_names=class_names, digits=3, zero_division=0
    ))

# %% Section cell 76
# ### 6.3 Misclassified Image Analysis

# %% Code cell 78
for name, pred in predictions.items():
    cm = confusion_matrix(y_test, pred, labels=range(N_CLASSES))
    np.fill_diagonal(cm, 0)

    if cm.max() == 0:
        print(f"{name}: all test images were classified correctly.")
        continue

    true_id, pred_id = np.unravel_index(cm.argmax(), cm.shape)
    errors = np.flatnonzero((y_test == true_id) & (pred == pred_id))
    examples = errors[:3]

    fig, axes = plt.subplots(1, len(examples), figsize=(3 * len(examples), 3))
    fig.suptitle(
        f"{name}: {class_plot_names[true_id]} → {class_plot_names[pred_id]}"
        f"\n{len(errors)} test images with this error"
    )

    for ax, i in zip(np.atleast_1d(axes), examples):
        ax.imshow(images["test"][i])
        ax.set_title(f"Test image {original_indices['test'][i]}")
        ax.axis("off")

    plt.tight_layout()
    plt.show()

# %% Section cell 79
# ## 7. Conclusions and Recommendations — All Members

# %% Section cell 80
# ### 7.1 Main Findings and Limitations

# %% Section cell 81
# ####7.1.1 Analyzing Per-class Validation Results

# %% Code cell 82
for name, pred in predictions.items():
    print(name)
    print(classification_report(
        y_test, pred, labels=range(N_CLASSES),
        target_names=class_names, digits=3, zero_division=0
    ))

# %% Section cell 84
# ####7.1.2 Overall Performance

# %% Code cell 86
rf = test_results["Random Forest"]
cnn = test_results["CNN"]

display(Markdown(
    f"**This run achieved:** CNN Accuracy: **{cnn['Accuracy']:.2%}** Random Forest Accuracy: "
    f"**{rf['Accuracy']:.2%}**. Their macro F1 scores were "
    f"**{cnn['Macro F1']:.3f}** and **{rf['Macro F1']:.3f}**, respectively. "
    f"Largest training class had **{ratio:.2f} times** as many images as the smallest."
))

# %% Section cell 89
# ###7.2 Conclusion

# %% Section cell 91
# ### 7.3 Recommendations and Future Work

# %% Section cell 93
# ## 8 References

