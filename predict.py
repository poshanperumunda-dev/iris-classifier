import joblib

model = joblib.load("model.pkl")
classes = ["setosa", "versicolor", "virginica"]

# sepal length, sepal width, petal length, petal width
sample = [[5.1, 3.5, 1.4, 0.2]]
print("Predicted flower:", classes[model.predict(sample)[0]])