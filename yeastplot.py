import matplotlib.pyplot as plt
from knn import read_arff, knn_predict

train_file = "yeasttrain.arff"
test_file = "yeasttest.arff"

train_data, task_type, class_order = read_arff(train_file)
test_data, _, _ = read_arff(test_file)

k_values = [1,3,5,7]
accuracies = []

for k in k_values:
    correct = 0
    for features, actual in test_data:
        pred = knn_predict(train_data, features, k, task_type, class_order)
        if pred == actual:
            correct += 1
    accuracy = correct / len(test_data)
    accuracies.append(accuracy)


plt.figure(figsize=(8,5))
plt.plot(k_values, accuracies, marker='o')
plt.title("Yeast dataset: Test-set Accuracy vs k")
plt.xlabel("k")
plt.ylabel("Accuracy")
plt.grid(True)
plt.show()
