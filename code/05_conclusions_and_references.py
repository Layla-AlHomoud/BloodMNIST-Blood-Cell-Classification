# Code extracted from the attached BloodMNIST_DSProject.ipynb, Group 7.
# This is a sequential notebook source export, not a standalone executable script.
# Execute the full notebook in Colab, because later sections depend on earlier variables.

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

