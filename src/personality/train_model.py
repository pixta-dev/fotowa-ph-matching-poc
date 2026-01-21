import sqlite3
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler

# ==========================================
# 1. CONFIG
# ==========================================
DB_PATH = 'data/photographer.db'
NPZ_PATH = 'embeddings/image_features_clip_dfn5b.npz'
BATCH_SIZE = 64  # Larger batch size for GPU efficiency
EPOCHS = 50
LEARNING_RATE = 0.001

PREDEFINED_TAGS = [
    "sociable", "energetic", "quiet_observer", "punctual",
    "relaxed", "calm", "flexible", "adaptable", "careful",
    "meticulous", "good_with_kids", "communicative",
    "friendly_atmosphere", "listens_to_requests",
    "takes_lead", "sticks_to_plan", "multi-talented",
    "focused_expert"
]

# Check for GPU
device = torch.device("cuda:2" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ==========================================
# 2. LOAD DATA (Standard logic)
# ==========================================
print("Loading .npz features...")
data = np.load(NPZ_PATH)
image_id_map = {img_id: vector for img_id, vector in zip(data['ids'], data['features'])}

print("Connecting to DB...")
conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()
cursor.execute("SELECT id, photographer_id FROM portfolios_filled_llm_genres")
img_to_ph_rows = cursor.fetchall()

query_feedback = """
    SELECT p.photographer_id, f.text
    FROM feedbacks f
    JOIN projects p ON f.project_id = p.id
    WHERE f.text IS NOT NULL AND f.text != ''
"""
cursor.execute(query_feedback)
feedback_rows = cursor.fetchall()
conn.close()

# ==========================================
# 3. PROCESS TAGS
# ==========================================
print("Processing tags...")
ph_feedback_text = {}
for ph_id, text in feedback_rows:
    if ph_id not in ph_feedback_text:
        ph_feedback_text[ph_id] = []
    ph_feedback_text[ph_id].append(text)

def mock_llm_extraction(texts):
    # REPLACE WITH REAL LLM LOGIC
    combined = " ".join(texts).lower()
    found_tags = []
    # Simple keyword matching example
    if "kid" in combined: found_tags.append("good_with_kids")
    if "time" in combined: found_tags.append("punctual")
    if "fun" in combined: found_tags.append("energetic")
    if "quiet" in combined: found_tags.append("quiet_observer")
    
    # Temporary fallback for testing if LLM extraction is sparse
    if not found_tags: return ["communicative"]
    return list(set(found_tags))

ph_tags_map = {}
for ph_id, texts in ph_feedback_text.items():
    raw_tags = mock_llm_extraction(texts)
    clean_tags = [t for t in raw_tags if t in PREDEFINED_TAGS]
    if clean_tags:
        ph_tags_map[ph_id] = clean_tags

# ==========================================
# 4. BUILD DATASETS
# ==========================================
print("Building Training Set (Image-Level)...")

X_train_list = [] 
y_train_tags = [] 
missing_ph_vectors = {} 

for img_id, ph_id in img_to_ph_rows:
    if img_id not in image_id_map: continue
        
    vector = image_id_map[img_id]
    
    if ph_id in ph_tags_map:
        X_train_list.append(vector)
        y_train_tags.append(ph_tags_map[ph_id])
    else:
        if ph_id not in missing_ph_vectors:
            missing_ph_vectors[ph_id] = []
        missing_ph_vectors[ph_id].append(vector)

# Prepare Missing Data (Centroids)
X_missing_list = []
missing_ph_ids = []
for ph_id, vectors in missing_ph_vectors.items():
    centroid = np.mean(vectors, axis=0)
    X_missing_list.append(centroid)
    missing_ph_ids.append(ph_id)

X_train_np = np.array(X_train_list)
X_missing_np = np.array(X_missing_list)

print(f"Training Samples: {len(X_train_np)}")
print(f"Prediction Targets: {len(X_missing_np)}")

if len(X_train_np) == 0:
    raise ValueError("No training data found. Check LLM extraction logic.")

# ==========================================
# 5. PREPARE FOR PYTORCH
# ==========================================

# A. Encode Labels
mlb = MultiLabelBinarizer(classes=PREDEFINED_TAGS)
mlb.fit([PREDEFINED_TAGS])
y_train_encoded = mlb.transform(y_train_tags)

# B. Scale Features (Crucial for Neural Networks)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_np)
X_missing_scaled = scaler.transform(X_missing_np)

# C. Convert to Tensors and move to GPU
X_tensor = torch.tensor(X_train_scaled, dtype=torch.float32).to(device)
y_tensor = torch.tensor(y_train_encoded, dtype=torch.float32).to(device)

# D. Create DataLoader
dataset = TensorDataset(X_tensor, y_tensor)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# ==========================================
# 6. DEFINE PYTORCH MODEL
# ==========================================

class PersonalityNet(nn.Module):
    def __init__(self, input_size, num_classes):
        super(PersonalityNet, self).__init__()
        self.layer1 = nn.Linear(input_size, 256)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(0.3) # Prevent overfitting
        
        self.layer2 = nn.Linear(256, 128)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(0.2)
        
        self.output = nn.Linear(128, num_classes)
        # Note: No Sigmoid here because we use BCEWithLogitsLoss for numerical stability

    def forward(self, x):
        x = self.layer1(x)
        x = self.relu1(x)
        x = self.dropout1(x)
        
        x = self.layer2(x)
        x = self.relu2(x)
        x = self.dropout2(x)
        
        x = self.output(x)
        return x

input_dim = X_train_np.shape[1]
num_classes = len(PREDEFINED_TAGS)

model = PersonalityNet(input_dim, num_classes).to(device)
criterion = nn.BCEWithLogitsLoss() # Handles Sigmoid internally
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# ==========================================
# 7. TRAINING LOOP
# ==========================================
print("\nStarting Training on GPU...")
model.train()

for epoch in range(EPOCHS):
    running_loss = 0.0
    for batch_X, batch_y in dataloader:
        optimizer.zero_grad()           # Clear gradients
        outputs = model(batch_X)        # Forward pass
        loss = criterion(outputs, batch_y) # Calculate loss
        loss.backward()                 # Backward pass
        optimizer.step()                # Update weights
        
        running_loss += loss.item()
    
    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{EPOCHS}], Loss: {running_loss/len(dataloader):.4f}")

print("Training Complete.")

# ==========================================
# 8. PREDICTION
# ==========================================
print("Predicting missing tags...")
model.eval() # Set to evaluation mode

# Convert missing data to Tensor -> GPU
X_missing_tensor = torch.tensor(X_missing_scaled, dtype=torch.float32).to(device)

with torch.no_grad(): # Disable gradient calculation for inference
    logits = model(X_missing_tensor)
    probs = torch.sigmoid(logits) # Apply sigmoid to get probabilities
    probs_np = probs.cpu().numpy() # Move back to CPU for processing

# Extract Top Tags
print("\n--- Prediction Sample ---")
for i in range(min(5, len(missing_ph_ids))):
    # Logic: Get indices of top 3 probabilities
    top_indices = probs_np[i].argsort()[-3:][::-1]
    
    # Filter by threshold (e.g., must be at least 10% confident)
    valid_indices = [idx for idx in top_indices if probs_np[i][idx] > 0.10]
    
    predicted_tags = [PREDEFINED_TAGS[idx] for idx in valid_indices]
    print(f"PH {missing_ph_ids[i]} -> {predicted_tags}")