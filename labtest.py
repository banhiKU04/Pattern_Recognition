import numpy as np
import matplotlib.pyplot as plt


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def simple_nn(X_train, Y_train, X_test, Y_test, hidden_neurons, epochs, learning_rate):
    num_features = X_train.shape[1]


    np.random.seed(42)
    weight_input_hidden = np.random.uniform(-1, 1, (num_features, hidden_neurons))
    weight_hidden_output = np.random.uniform(-1, 1, (hidden_neurons, 1))
    bias_hidden = np.random.uniform(-1, 1, (1, hidden_neurons))
    bias_output = np.random.uniform(-1, 1, (1, 1))


    for epoch in range(epochs):

        hidden_input = np.dot(X_train, weight_input_hidden) + bias_hidden
        hidden_output = sigmoid(hidden_input)

        output_input = np.dot(hidden_output, weight_hidden_output) + bias_output
        output = sigmoid(output_input)


        error = Y_train - output
        loss = np.sum(error**2)


        delta_output = error * output * (1 - output)
        delta_hidden = hidden_output * (1 - hidden_output) * np.dot(delta_output, weight_hidden_output.T)


        weight_hidden_output += learning_rate * np.dot(hidden_output.T, delta_output)
        bias_output += learning_rate * np.sum(delta_output, axis=0, keepdims=True)

        weight_input_hidden += learning_rate * np.dot(X_train.T, delta_hidden)
        bias_hidden += learning_rate * np.sum(delta_hidden, axis=0, keepdims=True)


        if epoch % 10 == 0:
            print(f"Epoch {epoch}, Loss={loss:.4f}")


    hidden_output_test = sigmoid(np.dot(X_test, weight_input_hidden) + bias_hidden)
    output_test = sigmoid(np.dot(hidden_output_test, weight_hidden_output) + bias_output)
    predictions = (output_test > 0.5).astype(int)
    accuracy = np.mean(predictions == Y_test) * 100
    print(f"\nAccuracy: {accuracy:.2f}%")


    xx, yy = np.meshgrid(np.linspace(X_train[:,0].min()-0.5, X_train[:,0].max()+0.5, 200),
                         np.linspace(X_train[:,1].min()-0.5, X_train[:,1].max()+0.5, 200))
    grid = np.c_[xx.ravel(), yy.ravel()]
    hidden_grid = sigmoid(np.dot(grid, weight_input_hidden) + bias_hidden)
    output_grid = sigmoid(np.dot(hidden_grid, weight_hidden_output) + bias_output)
    zz = output_grid.reshape(xx.shape)

    plt.contourf(xx, yy, zz, levels=[0,0.5,1], alpha=0.3, colors=['blue','red'])
    plt.scatter(X_train[:,0], X_train[:,1], c=Y_train[:,0], edgecolors='k', s=100, cmap=plt.cm.bwr)
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.show()



train_data = np.loadtxt("train.csv", delimiter=",", skiprows=1)
test_data = np.loadtxt("test.csv", delimiter=",", skiprows=1)

X_train = train_data[:, :-1]
Y_train = train_data[:, -1].reshape(-1,1)
X_test = test_data[:, :-1]
Y_test = test_data[:, -1].reshape(-1,1)


hidden_neurons = int(input("Hidden Layers: "))
epochs = int(input("Epochs: "))
learning_rate = float(input("Learning rate: "))


simple_nn(X_train, Y_train, X_test, Y_test,
          hidden_neurons=hidden_neurons,
          epochs=epochs,
          learning_rate=learning_rate)
