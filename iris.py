
# ==========================================
# IRIS FLOWER CLASSIFICATION - MACHINE LEARNING
# ==========================================

# 1. Import Libraries

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# 2. Load Iris Dataset
# ==========================================

iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df["Species"] = iris.target_names[iris.target]

print("\nFirst 5 Rows:")
print(df.head())


# ==========================================
# 3. Dataset Information
# ==========================================

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())

print("\nSpecies Count:")
print(df["Species"].value_counts())


# ==========================================
# 4. Data Visualization
# ==========================================

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="petal length (cm)",
    y="petal width (cm)",
    hue="Species",
    s=80
)

plt.title("Iris Flower Classification")
plt.xlabel("Petal Length (cm)")
plt.ylabel("Petal Width (cm)")
plt.show()


# ==========================================
# 5. Split Dataset
# ==========================================

X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)


# ==========================================
# 6. Train KNN Model
# ==========================================

model = KNeighborsClassifier(n_neighbors=5)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)


# ==========================================
# 7. Model Accuracy
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")


# ==========================================
# 8. Test New Flower
# ==========================================

new_flower = [[5.1, 3.5, 1.4, 0.2]]

prediction = model.predict(new_flower)

print(
    "\nPredicted Flower:",
    iris.target_names[prediction[0]]
)


# ==========================================
# 9. Classification Report
# ==========================================

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=iris.target_names
    )
)


# ==========================================
# 10. Confusion Matrix
# ==========================================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names,
    cmap="Blues"
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted Species")
plt.ylabel("Actual Species")
plt.show()


# ==========================================
# 11. Find Best K Value
# ==========================================

k_values = range(1, 16)

accuracies = []

for k in k_values:

    knn = KNeighborsClassifier(n_neighbors=k)

    knn.fit(X_train, y_train)

    predictions = knn.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    accuracies.append(accuracy)

    print(f"K = {k}, Accuracy = {accuracy * 100:.2f}%")


# Find Best K

best_k = list(k_values)[np.argmax(accuracies)]

print("\nBest K Value:", best_k)

print(
    "Best Accuracy:",
    max(accuracies) * 100,
    "%"
)


# ==========================================
# 12. Visualize KNN Optimization
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    list(k_values),
    accuracies,
    marker="o"
)

plt.title("KNN Accuracy for Different K Values")
plt.xlabel("K Value")
plt.ylabel("Accuracy")

plt.xticks(list(k_values))
plt.grid(True)

plt.show()


# ==========================================
# 13. Train Final Model Using Best K
# ==========================================

final_model = KNeighborsClassifier(
    n_neighbors=best_k
)

final_model.fit(X_train, y_train)

print("\nFinal Model Trained Successfully!")

# Test final model
final_prediction = final_model.predict(new_flower)

print(
    "Final Prediction:",
    iris.target_names[final_prediction[0]]
)



# ==========================================
# 14. Compare ML Algorithms
# ==========================================

models = {
    "KNN": KNeighborsClassifier(n_neighbors=best_k),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

results = {}

for name, algorithm in models.items():

    algorithm.fit(X_train, y_train)

    predictions = algorithm.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    results[name] = accuracy * 100

    print(f"{name}: {accuracy * 100:.2f}%")


# Display comparison graph

plt.figure(figsize=(8, 5))

plt.bar(results.keys(), results.values())

plt.title("Machine Learning Model Comparison")
plt.xlabel("Algorithms")
plt.ylabel("Accuracy (%)")

plt.ylim(0, 105)

plt.show()


# Find best algorithm

best_model = max(results, key=results.get)

print("\nBest Algorithm:", best_model)
print("Best Accuracy:", results[best_model], "%")
