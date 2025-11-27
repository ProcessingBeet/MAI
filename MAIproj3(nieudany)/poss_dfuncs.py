import matplotlib.pyplot as plt
import numpy as np 

def spike_dfun(x, t, S1 : np.ndarray, S2 : np.ndarray, u1, u2):
    return S2 @ np.tanh(x-u2) + S1 @ np.tanh(x-u1) 

data = np.array([[i, i+1] for i in range(8, 20, 2)])
x = np.array([[1,2,], [3,4]])
y = np.array([5,6])
print("Takie są dane: \n",data, "o wymiarach: ", data.shape)
flat_data = data.flatten()
print("Można spłaszczyć ", flat_data, "oraz powrócić\n", flat_data.reshape(data.shape))
# x @ y = np.dot(x, y)
print("Nie ma znaczenia jak się mnoży wektory: ",x @ y, y @ x, np.dot(x, y), np.dot(y, x))
print("natomiast można mnożeniem przekształcić dane (przemnożyć przez identycznośc je masowo): \n", (np.eye(2) @ data.T).T)
print("Albo zrobić serię norm, oczywiście przy okazji produkując wszystkie produkty wewnętrzne\n", np.diag(data @ data.T))
print("Pierwszy się zgadza: 8*8 + 9*9 =", 8*8 + 9*9)

def plot_dfun(fun : callable, *fun_arg):
    x1 = np.linspace(-10,  10, 100)
    x2 = np.linspace(-10, 10, 100)
    X1, X2 = np.meshgrid(x1, x2)
    Z1 = np.zeros_like(X1)
    Z2 = np.zeros_like(X1)

    for i in range(X1.shape[0]):
        for j in range(X1.shape[1]):
            x = np.array([X1[i, j], X2[i, j]])
            Z1[i, j], Z2[i,j] = fun(x, 0, *fun_arg)
            
    
    plt.figure(figsize=(8, 6))
    plt.contourf(X1, X2, Z1, levels=50, cmap='bwr')
    plt.colorbar()
    plt.xlabel('x1')
    plt.ylabel('x2')
    plt.show()

    plt.figure(figsize=(8, 6))
    plt.contourf(X1, X2, Z2, levels=50, cmap='bwr')
    plt.colorbar()
    plt.xlabel('x1')
    plt.ylabel('x2')
    plt.show()


fun_arg = (np.array([[-3,1],[3, 2]]), np.array([[2, 1], [-1, 4]]) , np.array([-5, 5]), np.array([5, 5]))
plot_dfun(spike_dfun, *fun_arg)