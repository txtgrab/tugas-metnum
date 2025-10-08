import numpy as np

# --- Definisi Fungsi dan Parameter Awal ---
def f1(x, y):
    """Fungsi pertama: x^2 + xy - 10 = 0"""
    return x**2 + x * y - 10

def f2(x, y):
    """Fungsi kedua: y + 3xy^2 - 57 = 0"""
    return y + 3 * x * y**2 - 57

# --- Parameter Awal ---
x0, y0 = 1.5, 3.5
epsilon = 0.000001
max_iter = 100

# --- Fungsi Jacobian Numerik ---
def J_numeric(x, y, h=1e-6):
    """Menghitung matriks Jacobian secara numerik."""
    df1_dx = (f1(x + h, y) - f1(x, y)) / h
    df1_dy = (f1(x, y + h) - f1(x, y)) / h
    df2_dx = (f2(x + h, y) - f2(x, y)) / h
    df2_dy = (f2(x, y + h) - f2(x, y)) / h
    return np.array([[df1_dx, df1_dy], [df2_dx, df2_dy]])

# --- Implementasi Metode Secant ---
def secant_method_fixed(x_k, y_k, tol):
    """Menjalankan iterasi metode Secant dengan penanganan error."""
    print("--- Hasil Metode Secant (Quasi-Newton) ---")
    print("Iterasi\t x\t\t y\t\t Error")
    for i in range(max_iter):
        F = np.array([f1(x_k, y_k), f2(x_k, y_k)])
        
        try:
            # Penanganan error: Jika matriks singular, np.linalg.inv akan gagal
            J_inv_num = np.linalg.inv(J_numeric(x_k, y_k))
        except np.linalg.LinAlgError:
            print("Error: Matriks Jacobian bersifat singular, tidak bisa di-invers.")
            print("Iterasi dihentikan.")
            return

        delta = -J_inv_num.dot(F)
        x_k1, y_k1 = x_k + delta[0], y_k + delta[1]
        
        error = np.linalg.norm(np.array([x_k1 - x_k, y_k1 - y_k]))
        print(f"{i+1}\t {x_k1:.8f}\t {y_k1:.8f}\t {error:.8f}")
        
        if error < tol:
            print(f"\n✅ Konvergensi tercapai pada iterasi ke-{i+1}.")
            print(f"Solusi: x = {x_k1:.6f}, y = {y_k1:.6f}")
            return
            
        x_k, y_k = x_k1, y_k1
        
    print("\n❌ Metode gagal konvergen dalam batas maksimum iterasi.")

# --- Jalankan Metode Secant ---
print("Menjalankan Metode Secant...")
secant_method_fixed(x0, y0, epsilon)