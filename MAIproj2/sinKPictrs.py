import numpy as np
import matplotlib.pyplot as plt

K = 10
N = 1000
domanin = np.linspace(-10, 10, N)


def sinK(x):
    return x**2*(np.sin(K*x) + 2)


def S(function, e=1, M=3):
    def averaged_function(x):
        points = np.linspace(x - e, x + e, M)
        return np.mean([function(p) for p in points])
    return averaged_function

# Parametry wygładzenia
e_values = [1, 2, 5, 10]  # Zakresy wokół punktu
N_values = [5, 10, 40, 100]   # Liczba punktów w zakresie

# Tworzenie siatki wykresów
fig, axes = plt.subplots(len(e_values), len(N_values), figsize=(15, 10), sharex=True, sharey=True)

# Rysowanie wykresów dla różnych parametrów
for i, e in enumerate(e_values):
    for j, n in enumerate(N_values):
        smoothed_sinK = S(sinK, e=e, M=n)
        smoothed_values = np.array([smoothed_sinK(x) for x in domanin])
        
        ax = axes[i, j]
        ax.plot(domanin, sinK(domanin), label="Original sinK", color="black", linewidth=1)
        ax.plot(domanin, smoothed_values, label=f"e={e}, N={n}", linestyle="--")
        ax.set_title(f"e={e}, N={n}")
        ax.grid()

# Dodanie wspólnych etykiet
fig.suptitle("Smoothing sinK with Different Parameters", fontsize=16)
fig.supxlabel("x")
fig.supylabel("y")

# Dodanie legendy
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper right")

plt.tight_layout(rect=[0, 0, 0.9, 0.95])
plt.show()

