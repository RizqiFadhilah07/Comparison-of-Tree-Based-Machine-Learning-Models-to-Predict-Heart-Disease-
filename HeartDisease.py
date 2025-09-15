import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, VotingClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from imblearn.over_sampling import SMOTE

# Load dataset
df = pd.read_csv("heart_disease_uci.csv")

# Drop kolom tidak diperlukan
if 'id' in df.columns:
    df = df.drop(columns=['id'])

# Pisahkan fitur dan target
X = df.drop(columns=['num'])
y = df['num']

# Encoding untuk data kategorikal
X = pd.get_dummies(X, drop_first=True)

# Normalisasi fitur
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_df = pd.DataFrame(X_scaled, columns=X.columns)

# Hapus baris yang mengandung NaN
mask = ~np.isnan(X_scaled).any(axis=1)
X_cleaned = X_df[mask]
y_cleaned = y.iloc[mask]

# SMOTE untuk menangani class imbalance
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_cleaned, y_cleaned)

# Feature Selection dengan XGBoost
xgb_fs = XGBClassifier(random_state=42, eval_metric='mlogloss')
xgb_fs.fit(X_resampled, y_resampled)
importances = xgb_fs.feature_importances_
feature_scores = pd.DataFrame({
    'Feature': X_resampled.columns,
    'Importance': importances
}).sort_values(by='Importance', ascending=False)

# Ambil top 20 fitur
top_features = feature_scores.head(20)['Feature'].tolist()
X_selected = X_resampled[top_features]

# Split data
X_train, X_test, y_train, y_test = train_test_split(X_selected, y_resampled, test_size=0.2, random_state=42)

# === Random Forest ===
param_grid_rf = {
    'n_estimators': [100, 200],
    'max_depth': [5, 10]
}
clf_rf = RandomForestClassifier(random_state=42)
start_rf = time.time()
grid_search_rf = GridSearchCV(clf_rf, param_grid_rf, cv=5, scoring='accuracy', n_jobs=-1)
grid_search_rf.fit(X_train, y_train)
end_rf = time.time()
best_rf = grid_search_rf.best_estimator_
print(f"Random Forest training time: {end_rf - start_rf:.2f} seconds")

# === XGBoost ===
param_grid_xgb = {
    'n_estimators': [100, 200],
    'max_depth': [5, 10],
    'learning_rate': [0.01, 0.1],
    'subsample': [0.8, 0.9],
    'colsample_bytree': [0.8, 1.0]
}
clf_xgb = XGBClassifier(random_state=42, eval_metric='mlogloss')
start_xgb = time.time()
grid_search_xgb = GridSearchCV(clf_xgb, param_grid_xgb, cv=3, scoring='accuracy', n_jobs=-1)
grid_search_xgb.fit(X_train, y_train)
end_xgb = time.time()
best_xgb = grid_search_xgb.best_estimator_
print(f"XGBoost training time: {end_xgb - start_xgb:.2f} seconds")
print("Best hyperparameters for XGBoost:")
print(grid_search_xgb.best_params_)

# === AdaBoost ===
param_grid_ada = {
    'n_estimators': [50, 100, 150],
    'learning_rate': [0.01, 0.1, 1.0]
}
clf_ada = AdaBoostClassifier(random_state=42)
start_ada = time.time()
grid_search_ada = GridSearchCV(clf_ada, param_grid_ada, cv=3, scoring='accuracy', n_jobs=-1)
grid_search_ada.fit(X_train, y_train)
end_ada = time.time()
best_ada = grid_search_ada.best_estimator_
print(f"AdaBoost training time: {end_ada - start_ada:.2f} seconds")
print("\nBest hyperparameters for AdaBoost:")
print(grid_search_ada.best_params_)

# === Voting Classifier: RF + AdaBoost ===
voting_rf_ada = VotingClassifier(
    estimators=[('rf', best_rf), ('ada', best_ada)],
    voting='soft'
)
voting_rf_ada.fit(X_train, y_train)
y_pred_rf_ada = voting_rf_ada.predict(X_test)

acc_rf_ada = accuracy_score(y_test, y_pred_rf_ada)
print("\n=== Voting Classifier: Random Forest + AdaBoost ===")
print(classification_report(y_test, y_pred_rf_ada))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_rf_ada))
print("Accuracy:", acc_rf_ada)

# === Voting Classifier: RF + XGBoost ===
voting_rf_xgb = VotingClassifier(
    estimators=[('rf', best_rf), ('xgb', best_xgb)],
    voting='soft'
)
voting_rf_xgb.fit(X_train, y_train)
y_pred_rf_xgb = voting_rf_xgb.predict(X_test)

acc_rf_xgb = accuracy_score(y_test, y_pred_rf_xgb)
print("\n=== Voting Classifier: Random Forest + XGBoost ===")
print(classification_report(y_test, y_pred_rf_xgb))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_rf_xgb))
print("Accuracy:", acc_rf_xgb)

# === Visualisasi perbandingan akurasi dengan skala yang lebih detail ===
plt.figure(figsize=(8, 5))
plt.bar(['RF + AdaBoost', 'RF + XGBoost'], [acc_rf_ada, acc_rf_xgb], color=['skyblue', 'lightgreen'])
plt.ylabel('Accuracy')
plt.title('Comparison of Ensemble Model Accuracy')
plt.ylim(0.80, 0.95)
plt.yticks(np.arange(0.80, 0.96, 0.01))
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()
