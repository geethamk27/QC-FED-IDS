import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# -------------------------
# 1. Load Dataset
# -------------------------
df = pd.read_csv("data/windows10_dataset.csv")

# Drop leakage column
df = df.drop(columns=["type"])

# Convert object columns to numeric
for col in df.columns:
    if df[col].dtype == "object":
        df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.fillna(0)

X = df.drop(columns=["label"])
y = df["label"]

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_test = torch.tensor(X_test, dtype=torch.float32)

# -------------------------
# 2. Define Model (Same Architecture)
# -------------------------
class BinaryIDS(nn.Module):
    def __init__(self, input_size):
        super(BinaryIDS, self).__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 32)
        self.out = nn.Linear(32, 2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))
        return self.out(x)

model = BinaryIDS(X_test.shape[1])
model.load_state_dict(torch.load("binary_ton_model.pth"))
model.eval()

# -------------------------
# 3. Evaluate
# -------------------------
with torch.no_grad():
    outputs = model(X_test)
    _, predicted = torch.max(outputs, 1)

print("\nAccuracy:", accuracy_score(y_test, predicted.numpy()))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, predicted.numpy()))
print("\nClassification Report:\n",
      classification_report(y_test, predicted.numpy()))
