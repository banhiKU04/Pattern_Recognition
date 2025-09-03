import matplotlib.pyplot as plt
import csv
import random
import math

dataset = []
with open("irish.csv", "r") as file:
    csv_reader = csv.reader(file)
    next(csv_reader)
    for row in csv_reader:
        features = list(map(float, row[:4]))
        label = row[4]
        dataset.append((features, label))


random.shuffle(dataset)
split_index = int(0.7 * len(dataset))
train_data = dataset[:split_index]
test_data = dataset[split_index:]



def distance(point1, point2):
    total = 0
    for i in range(len(point1)):
        total += (point1[i] - point2[i]) ** 2
    return math.sqrt(total)



def prediction(train, test_point, k):
    distances = []
    for features, label in train:
        dist = distance(test_point, features)
        distances.append((dist, label))

    distances.sort(key=lambda x: x[0])

    k_neighbors = [distances[i][1] for i in range(k)]

    prediction = max(set(k_neighbors), key=k_neighbors.count)
    return prediction


k_values = [1, 3, 5, 7, 9]
accuracy_list = []

for k in k_values:
    correct = 0
    for features, true_label in test_data:
        predicted = prediction(train_data, features, k)
        if predicted == true_label:
            correct += 1
    accuracy = correct / len(test_data)
    accuracy_list.append(accuracy)
    print(f"k = {k}, accuracy = {accuracy:.2f}")


plt.plot(k_values, accuracy_list, marker='o', color='blue')
plt.xlabel("k")
plt.ylabel("accuracy")
plt.grid(True)
plt.show()
