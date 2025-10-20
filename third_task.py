import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
df = pd.read_csv("covertype.csv")
df = df.sample(frac=0.3, random_state=42) 
print("✅ Dataset loaded successfully!")
print("Shape:", df.shape)
print(df.head())
print("\nChecking for missing values...")
print(df.isnull().sum().sum(), "missing values found.")
if 'Cover_Type' in df.columns:
    df.rename(columns={'Cover_Type': 'Target'}, inplace=True)
X = df.drop('Target', axis=1)
y = df['Target']
y = y - 1
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("\n✅ Data preprocessed successfully!")
print("Training set:", X_train.shape)
print("Testing set:", X_test.shape)
plt.figure(figsize=(8, 5))
sns.countplot(x=y, palette='viridis')
plt.title("Distribution of Forest Cover Types")
plt.xlabel("Cover Type")
plt.ylabel("Count")
plt.tight_layout()
plt.show()
print("\n🌳 Training Random Forest Classifier...")
rf = RandomForestClassifier(n_estimators=50, max_depth=15, n_jobs=-1, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
rf_acc = accuracy_score(y_test, y_pred_rf)
print("\n🌲 Random Forest Accuracy:", round(rf_acc, 4))
print(classification_report(y_test, y_pred_rf))
print("\n⚡ Training XGBoost Classifier...")
xgb = XGBClassifier(
    objective='multi:softmax',
    num_class=len(y.unique()) + 1,
    eval_metric='mlogloss',
    random_state=42
)
xgb.fit(X_train, y_train)
y_pred_xgb = xgb.predict(X_test)
xgb_acc = accuracy_score(y_test, y_pred_xgb)
print("\n⚡ XGBoost Accuracy:", round(xgb_acc, 4))
print(classification_report(y_test, y_pred_xgb))
models = pd.DataFrame({
    'Model': ['Random Forest', 'XGBoost'],
    'Accuracy': [rf_acc, xgb_acc]
})
plt.figure(figsize=(6, 4))
sns.barplot(x='Model', y='Accuracy', data=models, palette='coolwarm')
plt.title("Model Performance Comparison")
plt.ylim(0, 1)
plt.tight_layout()
plt.show()
cm = confusion_matrix(y_test, y_pred_xgb)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='plasma', cbar=True,
            xticklabels=[f"Class {i}" for i in range(cm.shape[0])],
            yticklabels=[f"Class {i}" for i in range(cm.shape[0])])
plt.title("XGBoost Confusion Matrix", fontsize=14, weight='bold')
plt.xlabel("Predicted label", fontsize=12)
plt.ylabel("True label", fontsize=12)
plt.tight_layout()
plt.show()