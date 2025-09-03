from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from knn import read_arff, knn_predict
import matplotlib.pyplot as plt


train_file = "yeasttrain.arff"
test_file = "yeasttest.arff"

train_data, task_type, class_order = read_arff(train_file)
test_data, _, _ = read_arff(test_file)

for k in [1, 30]:
    y_true = []
    y_pred = []
    for features, actual in test_data:
        pred = knn_predict(train_data, features, k, task_type, class_order)
        y_true.append(actual)
        y_pred.append(pred)

    cm = confusion_matrix(y_true, y_pred, labels=class_order)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_order)
    disp.plot(cmap=plt.cm.Blues)
    plt.title(f"Yeast Confusion Matrix for k={k}")
    plt.show()
