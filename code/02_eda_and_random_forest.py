# Code extracted from the attached BloodMNIST_DSProject.ipynb, Group 7.
# This is a sequential notebook source export, not a standalone executable script.
# Execute the full notebook in Colab, because later sections depend on earlier variables.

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

