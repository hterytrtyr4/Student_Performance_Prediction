import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
import pickle

# Student dataset
data = {
    "attendance": [90, 85, 60, 50, 95, 70, 45, 80, 65, 92,
                   55, 88, 75, 40, 98, 68, 58, 82, 73, 48],
    
    "previous_marks": [85, 80, 55, 45, 90, 65, 40, 78, 60, 88,
                       50, 82, 70, 35, 95, 58, 52, 75, 68, 42],
    
    "study_hours": [5, 4, 2, 1, 6, 3, 1, 4, 2, 5,
                    2, 5, 3, 1, 7, 2, 2, 4, 3, 1],
    
    "assignments_completed": [9, 8, 5, 3, 10, 6, 2, 8, 5, 9,
                              4, 9, 7, 2, 10, 5, 4, 8, 6, 3],
    
    "risk": [
        "Low", "Low", "Medium", "High", "Low",
        "Medium", "High", "Low", "Medium", "Low",
        "High", "Low", "Medium", "High", "Low",
        "Medium", "High", "Low", "Medium", "High"
    ]
}

# Create DataFrame
df = pd.DataFrame(data)

# Features and target
X = df[[
    "attendance",
    "previous_marks",
    "study_hours",
    "assignments_completed"
]]

y = df["risk"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create ML model
model = DecisionTreeClassifier(random_state=42)

# Train model
model.fit(X_train, y_train)

# Check accuracy
accuracy = model.score(X_test, y_test)

print("Model Accuracy:", accuracy)

# Save model
with open("model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Model trained successfully!")
print("Model saved as model.pkl")