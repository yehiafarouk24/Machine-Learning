import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report
from imblearn.over_sampling import SMOTE
df = pd.read_csv('loan_approval_dataset.csv')
df.columns = df.columns.str.strip().str.lower()
print("Cleaned DataFrame Columns:")
print(df.columns)
print("-" * 30)
df_viz = df.copy()
print("\n--- Generating Data Visualizations ---")
sns.set_style("whitegrid")
plt.figure(figsize=(6, 5))
sns.countplot(x='loan_status', data=df_viz, palette='viridis')
plt.title('Distribution of Loan Status')
plt.xlabel('Loan Status (Approved/Rejected)')
plt.ylabel('Count')
plt.show()
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
sns.countplot(x='education', hue='loan_status', data=df_viz, palette='pastel', ax=axes[0])
axes[0].set_title('Loan Status by Education Level')
axes[0].tick_params(axis='x', rotation=45)
sns.countplot(x='self_employed', hue='loan_status', data=df_viz, palette='pastel', ax=axes[1])
axes[1].set_title('Loan Status by Employment Status')
axes[1].tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.show()
plt.figure(figsize=(10, 6))
sns.histplot(df_viz['income_annum'], kde=True, bins=30, color='skyblue')
plt.title('Annual Income Distribution')
plt.xlabel('Annual Income')
plt.ylabel('Frequency')
plt.show()
df_encoded_for_corr = df.copy()
for column in df_encoded_for_corr.select_dtypes(include=['object']).columns:
    df_encoded_for_corr[column] = LabelEncoder().fit_transform(df_encoded_for_corr[column])
plt.figure(figsize=(12, 10))
sns.heatmap(df_encoded_for_corr.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Heatmap of Features')
plt.show()
print("-" * 30)
if 'loan_id' in df.columns:
    df = df.drop('loan_id', axis=1)

for col in df.select_dtypes(include=['int64', 'float64']).columns:
    df[col] = df[col].fillna(df[col].mean())
for col in df.select_dtypes(include=['object']).columns:
    df[col] = df[col].fillna(df[col].mode()[0])


label_encoders = {}
for column in df.select_dtypes(include=['object']).columns:
    if column in df.columns:
        le = LabelEncoder()
        df[column] = le.fit_transform(df[column])
        label_encoders[column] = le

if 'loan_status' not in df.columns:
    print("Error: Target column 'loan_status' not found.")
    exit()
X = df.drop('loan_status', axis=1)
y = df['loan_status']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print("\n--- Model Training and Evaluation (Imbalanced Data) ---")

# Logistic Regression
print("\n--- Logistic Regression ---")
log_reg = LogisticRegression(random_state=42)
log_reg.fit(X_train, y_train)
print(classification_report(y_test, log_reg.predict(X_test)))

# Decision Tree
print("\n--- Decision Tree ---")
dec_tree = DecisionTreeClassifier(random_state=42)
dec_tree.fit(X_train, y_train)
print(classification_report(y_test, dec_tree.predict(X_test)))


# Handling Class Imbalance with SMOTE
print("\n--- Handling Class Imbalance with SMOTE ---")
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
print(f"Original training set shape: {y_train.value_counts().to_dict()}")
print(f"Resampled training set shape: {y_train_resampled.value_counts().to_dict()}")
print("\n--- Model Re-training and Evaluation (Balanced Data) ---")
# Logistic Regression with SMOTE
print("\n--- Logistic Regression with SMOTE ---")
log_reg_smote = LogisticRegression(random_state=42)
log_reg_smote.fit(X_train_resampled, y_train_resampled)
print(classification_report(y_test, log_reg_smote.predict(X_test)))

# Decision Tree with SMOTE
print("\n--- Decision Tree with SMOTE ---")
dec_tree_smote = DecisionTreeClassifier(random_state=42)
dec_tree_smote.fit(X_train_resampled, y_train_resampled)
print(classification_report(y_test, dec_tree_smote.predict(X_test)))