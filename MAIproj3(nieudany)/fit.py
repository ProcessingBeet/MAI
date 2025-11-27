from autograd.scipy import integrate
from autograd import numpy as np
import json
import matplotlib.pyplot as plt
import random


def dfun(x, t, W, b, V):
    return np.exp(-(W @ x.T)**2)*t + (1-t)*np.exp(-(V @ x.T)**2) + b.reshape(-1, 1)


def dfun2(x : np.ndarray , t, *args):
    res = np.zeros_like(x)
    dt = 1/(len(args)-1)
    for i, arg in enumerate(args):
        if i != len(args)-1:
            res = res + np.exp(-(x @ arg)**2) * (1 - i*dt)
        else:
            res = res + arg
    return res

def p_dfun2(x : np.ndarray , t, *args):
    res = np.zeros_like(x)
    dt = 1/(len(args)-1)
    for i, arg in enumerate(args):
        if i != len(args)-1:
            res = res + np.exp(-np.dot(arg, x)**2) * (1 - i*dt)
        else:
            res = res + arg
    return res


def p_dfun(x, t, W, b, V):
    return np.exp(-np.dot(W, x)**2)*t + (1-t)*np.exp(-np.dot(V, x)**2) + b

def gen_flat_fun(dfun : callable, x_shape):
    def flat_fun(x : np.ndarray, t, *args):
        return dfun(x.reshape(x_shape), t, *args).flatten()
    return flat_fun

def g_loss(y_true, y_pred):
    """
    Compute the loss gradient between true and predicted values. 
    For mean squared error. Also, it normalizes gradient, so it is more stable.
    Makes second variable zero.
    """
    res = 2 * (y_pred - y_true) / np.sqrt(np.diag((y_pred - y_true) @ (y_pred - y_true).T))[:, np.newaxis]  # Normalizacja przez normę kwadratową y_true
    # res[:, 1] = np.zeros_like(res[:, 1])
    return res

def plot_grid(func_args, dfun, t):
    # Tworzymy siatkę punktów
    x1 = np.linspace(-5, 5, 100)
    x2 = np.linspace(-5, 5, 100)
    X1, X2 = np.meshgrid(x1, x2)
    Y_pred = np.zeros_like(X1)

    for i in range(X1.shape[0]):
        for j in range(X1.shape[1]):
            x = np.array([X1[i, j], X2[i, j]])
            yt = integrate.odeint(dfun, x, t, func_args)
            Y_pred[i, j] = yt[-1, 0]  # pierwszy element końcowego stanu

    plt.figure(figsize=(8, 6))
    plt.contourf(X1, X2, Y_pred, levels=50, cmap='viridis')
    plt.colorbar(label='Predykcja (y_pred)')
    plt.xlabel('x1')
    plt.ylabel('x2')
    plt.title('Predykcja modelu na siatce [-10, 10] x [-10, 10]')
    plt.show()
    # plt.savefig('obrazekagumented.png')

def main():
    # Wczytaj dane: lista [x, y]
    with open("data/data_quadratic.json", "r") as f:
        data = json.load(f)

    # Inicjalizacja parametrów
    # func_args = (np.eye(2, dtype=float), np.array([1.,1.]), np.eye(2, dtype=float))
    func_args = (np.eye(2, dtype=float), np.eye(2, dtype=float), np.eye(2, dtype=float), np.eye(2, dtype=float), np.eye(2, dtype=float), np.eye(2, dtype=float), np.eye(2, dtype=float), np.eye(2, dtype=float), np.eye(2, dtype=float), np.eye(2, dtype=float), np.eye(2, dtype=float), np.array([1.,1.]))
    batch_size = len(data)
    lr = 0.2
    t = np.linspace(0, 1, 20)

    for epoch in range(100):
        total_loss = 0

        batch = random.sample(data, batch_size)

        x = np.array([thing['in'] for thing in batch])
        x_shape = x.shape
        y_true = np.array([thing['out'] for thing in batch])
        
        yt = integrate.odeint(gen_flat_fun(dfun2, x_shape), x.flatten(), t, func_args)
        
        y_pred = yt[-1].reshape(x_shape)
        total_loss = ((y_pred - y_true) ** 2).sum() / len(y_pred)
        g = np.zeros_like(yt)
        
        g[-1] = g_loss(y_true, y_pred).flatten()

        grad_func = integrate.grad_odeint(yt, gen_flat_fun(dfun2, x_shape), x.flatten(), t, func_args)
        vjp_results = grad_func(g)

        grads = vjp_results[3]
        func_args = tuple(param - lr * grad / batch_size for param, grad in zip(func_args, grads))

        
        if epoch % 1 == 0:
            print(f"Epoch {epoch}, loss: {total_loss / batch_size:.6f}")

    print(func_args)
    # Wykresy
    t = np.linspace(0, 1, 20)
    plot_grid(func_args, p_dfun2, t)

if __name__ == "__main__":
    main()
    print('koniec')