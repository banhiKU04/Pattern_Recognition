import numpy as np
import matplotlib.pyplot as plt
import math


np.random.seed(0)

num_points = 500
num_part1 = int(0.6 * num_points)
data_part1 = np.random.normal(0, 1, num_part1)
num_part2 = num_points - num_part1
data_part2 = np.random.normal(5, 1, num_part2)

data = np.concatenate([data_part1, data_part2])


def gaussian(u):
    return (1 / math.sqrt(2 * math.pi)) * math.exp(-0.5 * (u ** 2))


def parzen(x_value, dataset, h):
    total = 0
    n = len(dataset)
    for point in dataset:
        u = (x_value - point) / h
        total += gaussian(u)
    return total / (n * h)


x_values = np.linspace(-5, 10, 200)
bandwidths = [0.1, 0.9,0.5, 1]

plt.hist(data, bins=30, density=True, alpha=0.3, color='gray')

for h in bandwidths:
    y_values = []
    for x in x_values:
        y = parzen(x, data, h)
        y_values.append(y)
    plt.plot(x_values, y_values)


plt.xlabel("x")
plt.ylabel("Density")
plt.legend()
plt.show()
