import sys
import math

def read_arff(filename):
    data = []
    attr_names = []
    class_order = []
    task_type = None

    with open(filename, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('%'):
                continue
            if line.lower().startswith('@attribute'):
                parts = line.split()
                attr_name = parts[1]
                attr_names.append(attr_name)
                if attr_name.lower() == 'class':
                    task_type = 'classification'
                    if '{' in line and '}' in line:
                        class_order = [c.strip() for c in line[line.find('{')+1:line.find('}')].split(',')]
                elif attr_name.lower() == 'response':
                    task_type = 'regression'
            elif not line.startswith('@'):
                values = line.split(',')
                features = list(map(float, values[:-1]))
                label = values[-1].strip()
                if task_type == 'regression':
                    label = float(label)
                else:
                    label = str(label)
                data.append((features, label))

    return data, task_type, class_order


def euclidean(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def knn_predict(train_data, test_features, k, task_type, class_order=None):
    distances = []
    for idx, (features, label) in enumerate(train_data):
        dist = euclidean(features, test_features)
        distances.append((dist, label, idx))
    distances.sort(key=lambda x: (x[0], x[2]))
    neighbors = distances[:k]

    if task_type == 'classification':
        votes = {}
        for _, label, _ in neighbors:
            votes[label] = votes.get(label, 0) + 1
        max_vote = max(votes.values())
        tied = [cls for cls, v in votes.items() if v == max_vote]

        if class_order:
            for cls in class_order:
                if cls in tied:
                    return cls
        else:

            for _, lbl in train_data:
                if lbl in tied:
                    return lbl
    else:
        return sum(lbl for _, lbl, _ in neighbors) / k

if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: knn <train-set-file> <test-set-file> k")
        sys.exit(1)

    train_file, test_file, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
    train_data, task_type, class_order = read_arff(train_file)
    test_data, _, _ = read_arff(test_file)

    print(f"{k}")

    correct = 0
    total = len(test_data)
    errors = []

    for test_features, actual_label in test_data:
        pred = knn_predict(train_data, test_features, k, task_type, class_order)
        if task_type == 'classification':
            print(f"Predicted class : {pred}\tActual class : {actual_label}")
            if pred == actual_label:
                correct += 1
        else:
            print(f"Predicted response : {pred:.4f}\tActual response : {actual_label:.8f}")
            errors.append(abs(pred - actual_label))


    if task_type == 'classification':
        accuracy = correct / total
        print(f"\nNumber of correctly classified instances : {correct}")
        print(f"Total number of instances : {total}")
        print(f"Accuracy : {accuracy}")
    else:
        mae = sum(errors) / total
        print(f"\nMean Absolute Error : {mae:.8f}")
        print(f"Total number of instances : {total}")
