import numpy as np
import scipy.integrate as integrate
import matplotlib.pyplot as plt
import time 

def midpoint_integrator(func, y0, t, *args):
    """
    Prosty integrator ODE metodą punktu środkowego (midpoint).
    Obsługuje y0 jako wektor lub macierz (np. batch).
    """
    y = np.array(y0)
    ys = [y.copy()]
    for i in range(1, len(t)):
        dt = t[i] - t[i-1]
        y_curr = ys[-1]
        k1 = func(y_curr, t[i-1], *args)
        k2 = func(y_curr + 0.5 * dt * k1, t[i-1] + 0.5 * dt, *args)
        y_next = y_curr + dt * k2
        ys.append(y_next)
    return np.stack(ys)

def main():
    W = np.array([[1.0, 0.0], [0.0, 1.0]])
    V = np.array([[1.0, 0.0], [0.0, 1.0]])
    b = np.array([1.0, 0.0])

    def dfun(y, t, W, b, V): #taka funkcja osługuje mnożenie długich macierzy przez krótkie wektory
        return np.tanh(np.tanh(y @ W)*t + (1-t)*(y @ V)) + b 

    x = np.array([[1, 2], [3,4], [5,6], [7,8], [9,10]])

    # print(integrate.odeint(dfun, x, np.linspace(0, 10, 30), args=(W, b, V)))
    for i in x:
        print(integrate.odeint(dfun, i, np.linspace(0, 10, 30), args=(W, b, V))[-1])
    
    x = x.flatten()
    print(integrate.odeint(dfun, i, np.linspace(0, 10, 30), args=(W, b, V))[-1])
    



if __name__ == "__main__":
    main()