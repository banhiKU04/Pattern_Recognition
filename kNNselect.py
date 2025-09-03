import sys
from knn import read_arff, knn_predict

def cross_validation(train_data, k, task_type, class_order):
    total = len(train_data)
    errors = 0
    abs_errors = []

    for i in range(total):
        train_copy = train_data[:i] + train_data[i+1:]
        features, actual = train_data[i]
        pred = knn_predict(train_copy, features, k, task_type, class_order)

        if task_type == 'classification':
            if pred != actual:
                errors += 1
        else:
            abs_errors.append(abs(pred - actual))

    if task_type == 'classification':
        return errors
    else:
        return sum(abs_errors) / total

if __name__ == "__main__":
    if len(sys.argv) != 6:
        print("Usage: knnselect <train-set-file> <test-set-file> k1 k2 k3")
        sys.exit(1)

    train_file, test_file = sys.argv[1], sys.argv[2]
    k_values = [int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])]

    train_data, task_type, class_order = read_arff(train_file)
    test_data, _, _ = read_arff(test_file)

    best_k = None
    best_error = float('inf')


    for k in k_values:
        error = cross_validation(train_data, k, task_type, class_order)
        if task_type == 'classification':
            print(f"Number of incorrectly classified instances for k = {k} : {error}")
        else:
            print(f"Mean absolute error for k = {k} : {error:.4f}")

        if error < best_error:
            best_error = error
            best_k = k

    print(f"Best k value : {best_k}\n")

    correct = 0
    total = len(test_data)
    errors = []

    for test_features, actual_label in test_data:
        pred = knn_predict(train_data, test_features, best_k, task_type, class_order)
        if task_type == 'classification':
            print(f"Predicted class : {pred}\tActual class : {actual_label}")
            if pred == actual_label:
                correct += 1
        else:
            print(f"Predicted response : {pred:.8f}\tActual response : {actual_label:.8f}")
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
