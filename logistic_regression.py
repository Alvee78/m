
# Logistic Regression - Social Network Ads Dataset

# 1. Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# 2. Load dataset
df = pd.read_csv("datasets/Social_Network_Ads.csv")

# 3. Display dataset
print("First 5 rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nStatistical Description:")
print(df.describe())

# 4. Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 5. Visualize dataset

# Age distribution
plt.figure(figsize=(7, 4))
plt.hist(df['Age'], bins=15, edgecolor='black')
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.title("Age Distribution")
plt.show()

# Salary distribution
plt.figure(figsize=(7, 4))
plt.hist(df['EstimatedSalary'], bins=15, edgecolor='black')
plt.xlabel("Estimated Salary")
plt.ylabel("Frequency")
plt.title("Estimated Salary Distribution")
plt.show()

# Purchased count
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x='Purchased')
plt.title("Purchase Distribution")
plt.xlabel("Purchased (0 = No, 1 = Yes)")
plt.ylabel("Count")
plt.show()

# Age vs Salary
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x='Age',
    y='EstimatedSalary',
    hue='Purchased',
    palette='Set1'
)
plt.title("Age vs Estimated Salary")
plt.show()

# 6. Select input and output
X = df[['Age', 'EstimatedSalary']]
y = df['Purchased']

# 7. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 8. Feature scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 9. Create Logistic Regression model
model = LogisticRegression()

# 10. Train model
model.fit(X_train, y_train)

# 11. Make predictions
y_pred = model.predict(X_test)

# 12. Evaluate model
print("\nModel Evaluation")
print("--------------------")

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)
print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 13. Visualize Confusion Matrix
plt.figure(figsize=(6, 4))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['Not Purchased', 'Purchased'],
    yticklabels=['Not Purchased', 'Purchased']
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# 14. Visualize Logistic Regression Results
plt.figure(figsize=(8, 5))

plt.scatter(
    X_test[:, 0],
    X_test[:, 1],
    c=y_pred,
    cmap='coolwarm',
    edgecolors='black'
)

plt.xlabel("Scaled Age")
plt.ylabel("Scaled Estimated Salary")
plt.title("Logistic Regression Predictions")
plt.colorbar(label="Predicted Class")
plt.show()

# 15. Predict for a new person
new_person = pd.DataFrame(
    [[35, 80000]],
    columns=['Age', 'EstimatedSalary']
)

new_person_scaled = scaler.transform(new_person)

prediction = model.predict(new_person_scaled)
probability = model.predict_proba(new_person_scaled)

print("\nNew Person Prediction")
print("--------------------")
print("Age:", 35)
print("Estimated Salary:", 80000)
print("Purchase Probability:", probability[0][1])

if prediction[0] == 1:
    print("Result: Person will purchase the product.")
else:
    print("Result: Person will NOT purchase the product.")
