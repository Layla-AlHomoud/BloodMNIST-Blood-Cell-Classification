# BloodMNIST: Blood Cell Classification — MATH506 Group Project

**[Hessah Alqahtani](https://github.com/hessamohamad1200-dev) · [Layla Al Homoud](https://github.com/laylaalhomoud-gif) · [Rawad Alshubber](https://github.com/DevRawad)**  
King Fahd University of Petroleum & Minerals (KFUPM) · Group 7

## Final Project Submission

- [Complete executed project notebook](notebooks/BloodMNIST_DSProject_Complete.ipynb) — all three group members' work (95 cells).
- [Final Presentation (PowerPoint)](Final_Submission/Presentation/BloodMNIST_Group7_Final_Presentation.pptx) — the **actual 19-slide team presentation supplied by the user**, kept unchanged.
- [Final Presentation (PDF)](Final_Submission/Presentation/BloodMNIST_Group7_Final_Presentation.pdf) — PDF exported from the original team PowerPoint.
- [Original team presentation in Canva](https://www.canva.com/design/DAHctuVstho/edit) — source of the original 19-slide design.
- [Presentation provenance and export instructions](Final_Submission/Presentation/README.md).

## Project Overview

BloodMNIST is an eight-class blood-cell image classification dataset in [MedMNIST](https://medmnist.com/). We inspect the dataset, remove exact duplicate image records and conflicting labels, conduct exploratory data analysis, then compare a Random Forest baseline with a small Convolutional Neural Network (CNN). The held-out cleaned test split is used for the final comparison.

## Team Contributions

| Contributor | Role | Work |
|---|---|---|
| **[Hessah Alqahtani](https://github.com/hessamohamad1200-dev)** | Project lead / Person 1 | Discovery, data loading, audit, duplicate removal and preprocessing |
| **[Layla Al Homoud](https://github.com/laylaalhomoud-gif)** | Person 2 | Exploratory Data Analysis, model planning, Random Forest training and validation |
| **[Rawad Alshubber](https://github.com/DevRawad)** | Person 3 | CNN architecture and training, test evaluation, model comparison and conclusions |

For the team GitHub profiles provided by the group and contribution instructions, see [CONTRIBUTORS.md](CONTRIBUTORS.md). GitHub's automatically generated contributors graph only shows qualifying Git commits; it is not controlled by this table.

## Dataset and Preprocessing

The notebook loads **28 × 28 RGB** blood-cell images. Exact duplicates and label conflicts were checked before model fitting.

| Split | Before cleaning | After cleaning |
|---|---:|---:|
| Train | 11,959 | 11,950 |
| Validation | 1,712 | 1,709 |
| Test | 3,421 | 3,415 |

The original `bloodmnist.npz` dataset is **not committed**. Download it from its official public source using the notebook or `python code/04_download_bloodmnist.py`.

## Methods

### Random Forest (Layla)

- Input: flattened normalized RGB pixels (**2,352 features** per image).
- Two candidates: **100 trees** vs **160 trees**.
- Selected configuration: **160 trees**, using validation Macro F1.
- Validation metrics: accuracy **85.66%**, Macro F1 **83.36%**.
- Trained Random Forest included at [`models/random_forest.joblib`](models/random_forest.joblib).

### Small CNN (Rawad)

- Input: **28 × 28 × 3** RGB images with spatial structure preserved.
- Convolutional feature extraction with ReLU activations and a final eight-class classifier.
- Saved notebook includes training traces and evaluation outputs. The original trained CNN weights were **not available** in the supplied source package and are not claimed to be included.

## Final Test Comparison

Results below come from the **saved output of the team's complete notebook** on the **3,415-image cleaned test split**. These experiments were not rerun when preparing this repository.

| Metric | Random Forest | Small CNN |
|---|---:|---:|
| Accuracy | **83.84%** | **92.65%** |
| Balanced Accuracy | **79.55%** | **90.96%** |
| Macro F1 | **81.34%** | **91.32%** |
| Weighted F1 | **83.58%** | **92.69%** |

See [`results/CNN_and_Test_Comparison/final_test_model_comparison.csv`](results/CNN_and_Test_Comparison/final_test_model_comparison.csv), confusion matrices, and the full source notebook.

## Repository Structure

```text
.
├── README.md
├── CONTRIBUTORS.md
├── PROJECT_LINKS.md
├── .gitignore
├── requirements.txt
├── notebooks/
│   └── BloodMNIST_DSProject_Complete.ipynb
├── code/
│   ├── 01_data_preparation.py
│   ├── 02_eda_and_random_forest.py
│   ├── 03_cnn_and_model_comparison.py
│   ├── 04_download_bloodmnist.py
│   ├── 05_conclusions_and_references.py
│   └── all_notebook_code_export.py
├── data/
│   ├── raw/README.md
│   └── processed/part1/ and part2/
├── models/
│   └── random_forest.joblib
├── results/
│   ├── EDA_and_Random_Forest/
│   └── CNN_and_Test_Comparison/
├── Final_Submission/
│   └── Presentation/
│       ├── BloodMNIST_Group7_Final_Presentation.pptx
│       ├── BloodMNIST_Group7_Final_Presentation.pdf
│       └── README.md
└── references/
    └── SOURCES.md
```

## Running the Project

1. Open [`notebooks/BloodMNIST_DSProject_Complete.ipynb`](notebooks/BloodMNIST_DSProject_Complete.ipynb) in [Google Colab](https://colab.research.google.com/).
2. Install dependencies from `requirements.txt` if needed.
3. Use **Runtime → Run all** with internet access. GPU acceleration is recommended for the CNN.
4. The notebook loads the MedMNIST dataset, cleans it, runs EDA, trains and validates the Random Forest and CNN, then compares them on the held-out test split.
5. To fetch data separately, execute `python code/04_download_bloodmnist.py` in a suitable environment.

**Reproducibility note:** The extracted `code/` scripts are organized exports from the notebook; some stages depend on variables created earlier. The complete notebook is the authoritative runnable artifact. The saved output results are sourced from that notebook.

## Credits and Data Attribution

- BloodMNIST / MedMNIST: https://medmnist.com/
- This repository contains course project work by the three contributors credited above.
- Dataset licenses and additional references are documented in [`references/SOURCES.md`](references/SOURCES.md).

## Limitations

- Does not contain the official raw BloodMNIST image archive (`bloodmnist.npz`).
- Does not contain trained CNN `.pth` / `.pt` weights.
- The included PowerPoint is the genuine uploaded team presentation, with an accompanying PDF conversion; the original editable design also remains available through Canva.
- This is an academic image-classification project, **not a clinical diagnostic system**.
