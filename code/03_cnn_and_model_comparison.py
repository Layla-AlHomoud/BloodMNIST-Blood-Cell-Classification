# Code extracted from the attached BloodMNIST_DSProject.ipynb, Group 7.
# This is a sequential notebook source export, not a standalone executable script.
# Execute the full notebook in Colab, because later sections depend on earlier variables.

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

