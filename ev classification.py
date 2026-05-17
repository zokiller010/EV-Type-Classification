# ============================================
# EV Type Classification Project
# Final Python Code
# ============================================

# ============================================
# 1. Import Libraries
# ============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ============================================
# 2. Load Dataset
# ============================================

# Read dataset
df = pd.read_csv("Electric_Vehicle_Population_Data.csv")

# Show first rows
print("First 5 Rows:")
print(df.head())

# ============================================
# 3. Data Preprocessing
# ============================================

# Select important columns
df = df[[
    'Electric Range',
    'Model Year',
    'Make',
    'Electric Vehicle Type'
]]

# Handle missing numerical values
df['Electric Range'] = df['Electric Range'].fillna(
    df['Electric Range'].median()
)

df['Model Year'] = df['Model Year'].fillna(
    df['Model Year'].median()
)

# Handle missing categorical values
df['Make'] = df['Make'].fillna('Unknown')

# ============================================
# 4. Encode Categorical Variables
# ============================================

label_encoder = LabelEncoder()

# Encode Make column
df['Make'] = label_encoder.fit_transform(df['Make'])

# Encode Target Variable
df['Electric Vehicle Type'] = label_encoder.fit_transform(
    df['Electric Vehicle Type']
)

# ============================================
# 5. Descriptive Statistics
# ============================================

print("\n==============================")
print("Descriptive Statistics")
print("==============================")

print(df.describe())

# Frequency count
print("\nEV Type Frequencies:")
print(df['Electric Vehicle Type'].value_counts())

# ============================================
# 6. Correlation Analysis
# ============================================

correlation = df.corr()

print("\n==============================")
print("Correlation Matrix")
print("==============================")

print(correlation)

# Heatmap
plt.figure(figsize=(8,6))

sns.heatmap(
    correlation,
    annot=True,
    cmap='Blues'
)

plt.title("Correlation Heatmap")

plt.show()

# ============================================
# 7. Data Visualization
# ============================================

# Histogram
plt.figure(figsize=(8,5))

plt.hist(
    df['Electric Range'],
    bins=30
)

plt.title("Distribution of Electric Range")

plt.xlabel("Electric Range")
plt.ylabel("Frequency")

plt.show()

# Bar Chart
plt.figure(figsize=(6,4))

df['Electric Vehicle Type'].value_counts().plot(
    kind='bar'
)

plt.title("Distribution of Electric Vehicle Types")

plt.xlabel("EV Type")
plt.ylabel("Count")

plt.show()

# ============================================
# 8. Variable Selection
# ============================================

# Independent Variables
X = df[[
    'Electric Range',
    'Model Year',
    'Make'
]]

# Dependent Variable
y = df['Electric Vehicle Type']

# ============================================
# 9. Train-Test Split
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ============================================
# 10. Model Development
# ============================================

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train the model
model.fit(X_train, y_train)

# ============================================
# 11. Prediction
# ============================================

y_pred = model.predict(X_test)

# ============================================
# 12. Evaluation Metrics
# ============================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    average='weighted',
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    average='weighted',
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    average='weighted',
    zero_division=0
)

# Print results
print("\n==============================")
print("Model Evaluation")
print("==============================")

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1-Score:", f1)

# ============================================
# 13. Classification Report
# ============================================

print("\n==============================")
print("Classification Report")
print("==============================")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)

# ============================================
# 14. Confusion Matrix
# ============================================

cm = confusion_matrix(
    y_test,
    y_pred
)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Greens'
)

plt.title("Confusion Matrix")

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()

# ============================================
# End of Project
# ============================================
