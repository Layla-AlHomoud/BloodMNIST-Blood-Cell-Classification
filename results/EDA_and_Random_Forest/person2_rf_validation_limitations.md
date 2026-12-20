### Random Forest validation limitations
- The two lowest-recall classes are **basophil (52% recall); monocyte (64% recall)**.
- These results indicate missed examples in those classes even though overall accuracy is higher.
- A CNN may help by learning spatial patterns, but this must be checked using the same held-out test split in Part 3; improvement is not assumed.
- This is a benchmark on a curated image dataset, not a clinical diagnostic model.
