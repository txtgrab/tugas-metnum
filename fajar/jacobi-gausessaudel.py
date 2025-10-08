import numpy as np
import math # Digunakan untuk mengecek nilai 'inf' atau 'nan'


# --- Fungsi Iterasi g(x,y) ---
def g1(x, y):
    """Fungsi g1 dari f1: x = 10 / (x + y)"""
    # Penanganan error jika penyebutnya nol
    denominator = x + y
    if denominator == 0:
        return float('inf') # Mengembalikan nilai tak hingga jika error
    return 10 / denominator

def g2(x, y):
    """Fungsi g2 dari f2: y = 57 / (1 + 3xy)"""
    # Penanganan error jika penyebutnya nol
    denominator = 1 + 3 * x * y
    if denominator == 0:
        return float('inf')
    return 57 / denominator

# --- Parameter Awal Iterasi ---
X_AWAL = 1.5
Y_AWAL = 3.5
TOLERANSI = 0.000001
MAKS_ITERASI = 50


def jalankan_jacobi(x_k, y_k, tol, max_iter):
    """Menjalankan iterasi metode Jacobi."""
    print("--- Hasil Metode Iterasi Jacobi ---")
    print("Iterasi\t x_baru\t\t y_baru\t\t Error")

    for i in range(max_iter):
        # 1. Simpan nilai lama untuk menghitung error nanti
        x_lama, y_lama = x_k, y_k
        
        # 2. Hitung nilai baru HANYA dari nilai LAMA
        x_baru = g1(x_lama, y_lama)
        y_baru = g2(x_lama, y_lama)

        # 3. Cek apakah hasilnya valid
        if math.isinf(x_baru) or math.isinf(y_baru) or math.isnan(x_baru) or math.isnan(y_baru):
            print(f"❌ Error pada iterasi ke-{i+1}: Hasil tidak valid (divergen). Iterasi dihentikan.")
            return

        # 4. Hitung error
        error = np.linalg.norm(np.array([x_baru - x_lama, y_baru - y_lama]))
        print(f"{i+1}\t {x_baru:.8f}\t {y_baru:.8f}\t {error:.8f}")

        # 5. Cek konvergensi
        if error < tol:
            print(f"\n✅ Konvergensi tercapai pada iterasi ke-{i+1}.")
            print(f"Solusi: x = {x_baru:.6f}, y = {y_baru:.6f}")
            return
        
        # 6. Update nilai untuk iterasi berikutnya
        x_k, y_k = x_baru, y_baru
            
    print("\n❌ Gagal konvergen dalam batas maksimum iterasi.")


def jalankan_gauss_seidel(x_k, y_k, tol, max_iter):
    """Menjalankan iterasi metode Gauss-Seidel."""
    print("\n--- Hasil Metode Iterasi Gauss-Seidel ---")
    print("Iterasi\t x_baru\t\t y_baru\t\t Error")
    
    for i in range(max_iter):
        # 1. Simpan nilai lama untuk menghitung error nanti
        x_lama, y_lama = x_k, y_k
        
        # 2. Hitung x_baru dari nilai lama
        x_baru = g1(x_lama, y_lama)
        
        # 3. Hitung y_baru dari x_BARU dan y_LAMA (ini perbedaannya!)
        y_baru = g2(x_baru, y_lama)

        # 4. Cek apakah hasilnya valid
        if math.isinf(x_baru) or math.isinf(y_baru) or math.isnan(x_baru) or math.isnan(y_baru):
            print(f"❌ Error pada iterasi ke-{i+1}: Hasil tidak valid (divergen). Iterasi dihentikan.")
            return

        # 5. Hitung error
        error = np.linalg.norm(np.array([x_baru - x_lama, y_baru - y_lama]))
        print(f"{i+1}\t {x_baru:.8f}\t {y_baru:.8f}\t {error:.8f}")
        
        # 6. Cek konvergensi
        if error < tol:
            print(f"\n✅ Konvergensi tercapai pada iterasi ke-{i+1}.")
            print(f"Solusi: x = {x_baru:.6f}, y = {y_baru:.6f}")
            return
            
        # 7. Update nilai untuk iterasi berikutnya
        x_k, y_k = x_baru, y_baru
            
    print("\n❌ Gagal konvergen dalam batas maksimum iterasi.")


# Menjalankan Metode Jacobi
jalankan_jacobi(X_AWAL, Y_AWAL, TOLERANSI, MAKS_ITERASI)

# Pemisah
print("\n" + "="*50 + "\n")

# Menjalankan Metode Gauss-Seidel
jalankan_gauss_seidel(X_AWAL, Y_AWAL, TOLERANSI, MAKS_ITERASI)
