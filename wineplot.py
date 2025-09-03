import matplotlib.pyplot as plt
from knn import read_arff, knn_predict

train_file = "winetrain.arff"
test_file = "winetest.arff"

train_data, task_type, class_order = read_arff(train_file)
test_data, _, _ = read_arff(test_file)

k_values = [1, 3 ,5 ,7]
mae_values = []

for k in k_values:
    errors = []
    for features, actual in test_data:
        pred = knn_predict(train_data, features, k, task_type, class_order)
        errors.append(abs(pred - actual))
    mae = sum(errors) / len(test_data)
    mae_values.append(mae)

plt.figure(figsize=(8,5))
plt.plot(k_values, mae_values, marker='o', color='red')
plt.title("Wine dataset: Test-set MAE vs k")
plt.xlabel("k")
plt.ylabel("Mean Absolute Error")
plt.grid(True)
plt.show()
