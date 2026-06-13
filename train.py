import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ( accuracy_score, classification_report, confusion_matrix )
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier


df = pd.read_csv("data/train.csv")

df = df.drop(
    columns=[
        "id",
        "CustomerId",
        "Surname"
    ]
)

df = df.dropna()

label_cols = df.select_dtypes(include="object").columns

encoders = {}

for col in label_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

target = "Exited"

X = df.drop(columns=[target])
y = df[target]

print("\nFeatures used for training:")
print(X.columns.tolist())

X_train, X_test, y_train, y_test = train_test_split(
X,
y,
test_size=0.2,
random_state=42
)

model = RandomForestClassifier(
n_estimators=100,
random_state=42
)

model.fit(X_train, y_train)

preds = model.predict(X_test)

acc = accuracy_score(y_test, preds)
class_report = classification_report(y_test, preds)
conf_matrix = confusion_matrix(y_test, preds)

plt.figure(figsize=(6, 4))
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("models/confusion_matrix.png")

print(f"Accuracy: {acc}")
print("Classification Report:")
print(class_report)
print("Confusion Matrix:")
print(conf_matrix)

# Feature importance
importance = model.feature_importances_

feature_importance = pd.DataFrame({
"Feature": X.columns,
"Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance", ascending=False
    )

print("\nFeature Importance:")
print(feature_importance)

# Save feature importance CSV
feature_importance.to_csv(
    "models/feature_importance.csv",
    index=False
    )

models = {
    "logistic":
        LogisticRegression(random_state=42),
        
    "decision_tree":
        DecisionTreeClassifier(random_state=42),
        
    "random_forest":
        RandomForestClassifier(n_estimators=100, max_depth=8,
                               min_sample_split=10,
                               min_sample_leaf=5,
                               random_state=42)
}

best_model = None
best_acc = 0

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"{name} Accuracy: {acc}")
    if acc > best_acc:
        best_acc = acc
        best_model = model

# Save model
joblib.dump(model, "models/model.pkl")
joblib.dump(encoders, "models/encoders.pkl")

print("Model saved!")
