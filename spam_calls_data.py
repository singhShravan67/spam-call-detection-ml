import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Load dataset
data = pd.read_csv('spam_calls.csv')
x=data.drop('label', axis=1)
y=data['label']
# Preprocess data
x = pd.get_dummies(x, drop_first=True)  
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(x_train, y_train)
# model prediction function
model.predict(x_test)
# Evaluate model
accuracy = model.score(x_test, y_test)
print(f'Model Accuracy: {accuracy*100:.2f}%')

print("model ans : ",model.predict([[10, 6, 25, 0, 0]])[0])  # Example prediction