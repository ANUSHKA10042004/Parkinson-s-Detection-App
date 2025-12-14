import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import xgboost as xgb
import joblib

# Load dataset
data = pd.read_csv('parkinsons.data')

# Prepare features and labels
X = data.drop(['name', 'status'], axis=1)
y = data['status']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# Train XGBoost
model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss')
model.fit(X_train, y_train)

# Test accuracy
y_pred = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")

# Save model
joblib.dump(model, 'xgb_parkinsons_model.pkl')
print("Model saved as xgb_parkinsons_model.pkl")
