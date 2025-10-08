import numpy as np

# --- Definisi Fungsi dan Parameter Awal ---
def f1(x, y):
    return x**2 + x * y - 10

def f2(x, y):
    return y + 3 * x * y**2 - 57

x0, y0 = 1.5, 3.5
epsilon = 0.000001
max_iter = 100

# --- Matriks Jacobian Analitik ---
def J(x, y):
    return np.array([
        [2 * x + y, x],
        [3 * y**2, 1 + 6 * x * y]
    ])

# --- Fungsi Metode Newton-Raphson ---
def newton_raphson(x_k, y_k, tol):
    print("--- Hasil Metode Newton-Raphson ---")
    print("Iterasi\t x\t\t y\t\t Error")
    for i in range(max_iter):
        F = np.array([f1(x_k, y_k), f2(x_k, y_k)])
        # Hitung invers dari Jacobian dan update nilai x, y
        J_inv = np.linalg.inv(J(x_k, y_k))
        delta = -J_inv.dot(F)
        
        x_k1 = x_k + delta[0]
        y_k1 = y_k + delta[1]
        
        # Hitung error sebagai norma dari vektor perubahan
        error = np.linalg.norm(np.array([x_k1 - x_k, y_k1 - y_k]))
        print(f"{i+1}\t {x_k1:.8f}\t {y_k1:.8f}\t {error:.8f}")
        
        if error < tol:
            print(f"\nKonvergensi tercapai pada iterasi ke-{i+1}.")
            print(f"Solusi: x = {x_k1:.6f}, y = {y_k1:.6f}")
            return
            
        x_k, y_k = x_k1, y_k1
    print("\nMetode gagal konvergen.")

# Jalankan metode
newton_raphson(x0, y0, epsilon)