import math
import random


file = "irish.csv"
data = []


f = open(file, "r")
rows = f.readlines()
f.close()

for r in rows:
    r = r.strip().split(",")
    if len(r) < 5:
        continue
    try:
        a = float(r[0])
        b = float(r[1])
        c = float(r[2])
        d = float(r[3])
        lab = r[4]
        data.append([a, b, c, d, lab])
    except:
        continue


n = len(data)
i = n - 1
while i > 0:
    j = int(random.random() * (i + 1))
    temp = data[i]
    data[i] = data[j]
    data[j] = temp
    i = i - 1


ratio = float(input("Training: "))
train_size = int(n * ratio)

train = []
test = []
i = 0
while i < n:
    if i < train_size:
        train.append(data[i])
    else:
        test.append(data[i])
    i = i + 1


setosa = []
versicolor = []
virginica = []

i = 0
while i < len(train):
    row = train[i]
    if row[4] == "Iris-setosa":
        setosa.append(row[:4])
    elif row[4] == "Iris-versicolor":
        versicolor.append(row[:4])
    else:
        virginica.append(row[:4])
    i = i + 1


def mean_std(lst):
    n = len(lst)
    total = 0
    i = 0
    while i < n:
        total = total + lst[i]
        i = i + 1
    mean_val = total / n

    var_tot = 0
    i = 0
    while i < n:
        diff = lst[i] - mean_val
        var_tot = var_tot + diff * diff
        i = i + 1
    var = var_tot / n


    std_val = math.sqrt(var)

    return mean_val, std_val


def class_stats(class_data):
    stats = []
    i = 0
    while i < 4:  # 4 features
        vals = []
        j = 0
        while j < len(class_data):
            vals.append(class_data[j][i])
            j = j + 1
        m, s = mean_std(vals)
        stats.append([m, s])
        i = i + 1
    return stats

setosa_stats = class_stats(setosa)
versicolor_stats = class_stats(versicolor)
virginica_stats = class_stats(virginica)



def gauss(x, mean, std):
    if std == 0:
        if x == mean:
            return 1
        else:
            return 0
    else:
        e = math.exp(-((x - mean) ** 2) / (2 * std * std))
        return (1 / (2 * 3.14159) ** 0.5 / std) * e


correct = 0
i = 0
while i < len(test):
    row = test[i]
    x = row[:4]
    act = row[4]


    p_setosa = 1
    p_versicolor = 1
    p_virginica = 1
    j = 0
    while j < 4:
        p_setosa *= gauss(x[j], setosa_stats[j][0], setosa_stats[j][1])
        p_versicolor *= gauss(x[j], versicolor_stats[j][0], versicolor_stats[j][1])
        p_virginica *= gauss(x[j], virginica_stats[j][0], virginica_stats[j][1])
        j = j + 1


    total = p_setosa + p_versicolor + p_virginica
    if total != 0:
        p_setosa /= total
        p_versicolor /= total
        p_virginica /= total

    pred = "Iris-setosa"
    max_p = p_setosa
    if p_versicolor > max_p:
        pred = "Iris-versicolor"
        max_p = p_versicolor
    if p_virginica > max_p:
        pred = "Iris-virginica"
        max_p = p_virginica


    if pred == act:
        res = "Correct"
        correct += 1
    else:
        res = "Wrong"


    print("Features:", x)
    print("Predicted:", pred)
    print("Iris-setosa:", round(p_setosa, 4))
    print("Iris-versicolor:", round(p_versicolor, 4))
    print("Iris-virginica:", round(p_virginica, 4))
    print("Actual:", act)
    print("Result:", res)
    print("\n")
    i += 1

accuracy = (correct / len(test)) * 100
print("Final Accuracy ", round(accuracy, 2), "%")
