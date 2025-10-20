import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
df = pd.read_csv("StudentPerformanceFactors.csv")
print("✅ Dataset loaded successfully!")
print("Shape:", df.shape)
print(df.head())
df = df.dropna()
expected_cols = ['Hours_Studied', 'Attendance', 'Sleep_Hours',
                 'Previous_Scores', 'Tutoring_Sessions',
                 'Physical_Activity', 'Exam_Score']
print("\nColumns in dataset:", df.columns.tolist())
plt.style.use("seaborn-v0_8")
sns.set_palette("viridis")

plt.figure(figsize=(8,5))
sns.histplot(df['Exam_Score'], bins=20, kde=True, color='green')
plt.title("Distribution of Exam Scores", fontsize=14)
plt.show()

plt.figure(figsize=(7,5))
sns.scatterplot(x='Hours_Studied', y='Exam_Score', data=df, hue='Attendance', palette='coolwarm', s=70)
plt.title("Study Hours vs Exam Score", fontsize=14)
plt.show()

plt.figure(figsize=(8,6))
corr = df.corr(numeric_only=True)
sns.heatmap(corr, annot=True, cmap='YlGnBu', fmt=".2f", linewidths=0.5)
plt.title("Feature Correlation Heatmap", fontsize=15)
plt.show()
X = df[['Hours_Studied', 'Attendance', 'Previous_Scores', 'Tutoring_Sessions', 'Attendance']]
y = df['Exam_Score']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred = lr.predict(X_test)
r2_lin = r2_score(y_test, y_pred)
mse_lin = mean_squared_error(y_test, y_pred)
print("\n📈 Linear Regression Performance:")
print(f"R² Score: {r2_lin:.3f}")
print(f"Mean Squared Error: {mse_lin:.3f}")
poly = PolynomialFeatures(degree=2)
X_poly_train = poly.fit_transform(X_train)
X_poly_test = poly.transform(X_test)
poly_model = LinearRegression()
poly_model.fit(X_poly_train, y_train)
y_poly_pred = poly_model.predict(X_poly_test)
r2_poly = r2_score(y_test, y_poly_pred)
mse_poly = mean_squared_error(y_test, y_poly_pred)
print("\n🔹 Polynomial Regression Performance (degree=2):")
print(f"R² Score: {r2_poly:.3f}")
print(f"Mean Squared Error: {mse_poly:.3f}")
plt.figure(figsize=(7,5))
plt.scatter(y_test, y_pred, color='blue', label=f'Linear (R²={r2_lin:.2f})')
plt.xlabel("Actual Scores")
plt.ylabel("Predicted Scores")
plt.title("Actual vs Predicted Exam Scores")
plt.legend()
plt.show()
print("\n✅ Model comparison complete!")
if r2_poly > r2_lin:
    print("Polynomial Regression performed better 🎯")
else:
    print("Linear Regression performed better ⚡")