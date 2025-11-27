import numpy as np
import matplotlib.pyplot as plt

#tutaj można sobie zmieniać, K to parametr zaburzeń, N odpowiada dokładności kwadratury, x to punkt startowy.
K = 100000000
N = 10000
domanin = np.linspace(-2, 9, N)
x = 5.2



#szum browna do zaburzania funkcji
np.random.seed(438381)
brownian_noise = np.cumsum(np.random.randn(len(domanin)))
brownian_noise = brownian_noise / np.max(np.abs(brownian_noise)) * K #normalizzacja i przeskalowanie, żeby dobrze zaburzało rysunek


def sinK(x):
    """
    Nasz toy problem.
    """
    return x**2*(np.sin(K*x) + 2)

def step_noise(x, K=10):
    """
    Nasz toy problem z szumem.
    """
    return x**2 * (1 + 0.5 * np.sign(np.sin(K * np.floor(x))))

def brownian_perturbation(x, seed=42, K=1000):
    np.random.seed(seed)
    if np.isscalar(x):
        return np.random.randn() * 2
    noise = np.cumsum(np.random.randn(len(x)))
    noise = noise / np.max(np.abs(noise))
    return noise * 2 * K

def wild_poly(x):
    base_poly = 100 * (x + 2.4) * (x + 2.2) * x * (x - 4) * (x - 0.2) * (x - 5.5) * (x - 6.4) * (x - 7.1) * (x - 7.3) * (x - 9)
    # dodawanie szumu wygenerowanego wcześniej (wartości w punktach są interpolowane)
    return base_poly + np.interp(x, domanin, brownian_noise)


def S(function, e=1, M=3):
    """
    Funkcja wygładzająca funkcję za pomocą średniej.
    """
    def averaged_function(x):
        points = np.linspace(x - e, x + e, M)
        return np.mean([function(p) for p in points])
    return averaged_function

def d(f, h=1e-5):
    """
    Oblicza pochodną funkcji f w punkcie x za pomocą różnicy ilorazowej.
    """
    def df (x):
        return (f(x + h) - f(x - h)) / (2 * h)
    return df

def gd(f, df, x0, a=0.1, max_iter=100, eps=1e-6):
    """
    Gradient descent.
    """
    x = x0
    history = [x]
    a = 0.1
    for i in range(max_iter):
        grad = df(x)  # Oblicz gradient
        x_new = x - a * grad
        while f(x_new) > f(x): 
            a = 0.9*a
            x_new = x - a * grad

        history.append(x_new)
        
        # Sprawdzenie kryterium stopu
        if abs(x_new - x) < eps:
            break
        
        x = x_new
    
    
    return x, history




#ustawiamy historię, żeby prześledzić zmiany, musimy mieć też funkcję do optymalizacji. jest z dołu, bo tak działa składnia
#za fun można podstawiać inne funkcje
history = []; fun = wild_poly

for i in range(1, 9):
    x, h = gd(S(fun), d(S(fun, e= 10 - i, M=10+10*(10-i))), x, max_iter=100)
    history.extend(h)

x, h = gd(fun, d(fun), x, max_iter=100)
history.extend(h)   

print(f'Result {x} with starting point {history[0]}, archived in {len(history)} iterations.')
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 12))

# gradient descend dla funkcji fun
ax1.plot(domanin, fun(domanin), label="Original fun", color="black", linewidth=1)
ax1.scatter(history, fun(np.array(history)), color="red", label="Gradient Descent Points", zorder=2)
ax1.set_xlabel("x")
ax1.set_ylabel("y")
ax1.set_title("Gradient Descent on fun")
ax1.legend()
ax1.grid()

# wartości punktów z history
ax2.plot(range(len(history)), fun(np.array(history)), marker="o", color="blue", label="History of x values")
ax2.set_xlabel("Iteration")
ax2.set_ylabel("x value")
ax2.set_title("Convergence of Gradient Descent")
ax2.legend()
ax2.grid()

plt.tight_layout()
plt.show()