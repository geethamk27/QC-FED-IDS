import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

# -------------------------
# 1. Load Dataset
# -------------------------
df = pd.read_csv("data/windows10_dataset.csv")

# -------------------------
# 2. Drop leakage columns
# -------------------------
df = df.drop(columns=["type"])  # very important

# -------------------------
# 3. Convert object columns to numeric
# -------------------------
for col in df.columns:
    if df[col].dtype == "object":
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Fill any conversion NaNs (if any)
df = df.fillna(0)

# -------------------------
# 4. Split Features & Label
# -------------------------
X = df.drop(columns=["label"])
y = df["label"]

# -------------------------
# 5. Feature Scaling
# -------------------------
scaler = StandardScaler()
X = scaler.fit_transform(X)

# -------------------------
# 6. Train/Test Split (Stratified)
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -------------------------
# 7. Convert to Tensors
# -------------------------
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test  = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train.values, dtype=torch.long)
y_test  = torch.tensor(y_test.values, dtype=torch.long)

train_loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=64,
    shuffle=True
)

# -------------------------
# 8. Define Model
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

model = BinaryIDS(X_train.shape[1])

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# -------------------------
# 9. Training
# -------------------------
epochs = 10

for epoch in range(epochs):
    model.train()
    total_loss = 0

    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

# -------------------------
# 10. Save Model
# -------------------------
torch.save(model.state_dict(), "binary_ton_model.pth")
print("Model saved successfully!")
