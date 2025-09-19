import pandas as pd
import pickle
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split

# Create necessary folders
os.makedirs("Model", exist_ok=True)
os.makedirs("Normalizer", exist_ok=True)
os.makedirs("Label_Encoders", exist_ok=True)

# Load cleaned dataset
df = pd.read_csv("Dataset.csv")

# Clean and preprocess
df['approx_cost(for two people)'] = df['approx_cost(for two people)'].astype(str).str.replace(',', '')
df['approx_cost(for two people)'] = pd.to_numeric(df['approx_cost(for two people)'], errors='coerce')
df['votes'] = pd.to_numeric(df['votes'], errors='coerce')
df['rate'] = df['rate'].astype(str).str.extract(r'([\d.]+)').astype(float)

df.dropna(subset=[
    'online_order', 'book_table', 'votes', 'location', 'cuisines',
    'approx_cost(for two people)', 'listed_in(type)', 'type', 'rate'
], inplace=True)

df['online_order'] = df['online_order'].map({'Yes': 1, 'No': 0})
df['book_table'] = df['book_table'].map({'Yes': 1, 'No': 0})

# Encode categorical variables
encoders = {}
for col in ['cuisines', 'listed_in(type)', 'location', 'type']:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

# Features and target
X = df[['online_order', 'book_table', 'votes', 'cuisines',
        'approx_cost(for two people)', 'listed_in(type)', 'type']]
y = df['rate']

# Normalize
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Train model
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save model and tools
with open("Model/model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("Normalizer/normalizer.pkl", "wb") as f:
    pickle.dump(scaler, f)

for name, encoder in encoders.items():
    with open(f"Label_Encoders/{name.replace('(', '').replace(')', '').replace(' ', '_')}_encoder.pkl", "wb") as f:
        pickle.dump(encoder, f)

print("✅ Training complete. Model and encoders saved.")
