import json
import math
import random
import numpy as np
import matplotlib.pyplot as plt

def func(x : np.ndarray):
    return np.dot(x, x) + np.dot(x, [3, -2]) + 1

def generate_data(func : callable, num_samples=100):
    data = []
    for _ in range(num_samples):
        x = np.random.uniform(-5, 5, size=(2,))
        if func != None:
            y = func(x)
        else:
            raise ValueError("Unknown model_type")
        data.append({'in' : list(x), 'out': [y, 0]})
    return data

def save_data(data, filename):
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def plot_func():
    x1 = np.linspace(-5, 5, 100)
    x2 = np.linspace(-5, 5, 100)
    X1, X2 = np.meshgrid(x1, x2)
    Y_pred = np.zeros_like(X1)

    for i in range(X1.shape[0]):
        for j in range(X1.shape[1]):
            x = np.array([X1[i, j], X2[i, j]])
            Y_pred[i, j] = func(x)

    plt.figure(figsize=(8, 6))
    plt.contourf(X1, X2, Y_pred, levels=50, cmap='viridis')
    plt.colorbar(label='Predykcja (y_pred)')
    plt.xlabel('x1')
    plt.ylabel('x2')
    plt.title('Predykcja modelu na siatce [-10, 10] x [-10, 10]')
    plt.show()

if __name__ == "__main__":
    # dataset = generate_data(func, num_samples=1000)
    # save_data(dataset, f"data_quadratic.json")

