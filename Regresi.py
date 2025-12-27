import numpy as np
import matplotlib.pyplot as plt

# 1. Data Sampel (X = Jam Belajar, Y = Nilai Ujian)
x_jam = np.array([1, 2, 3, 4, 5, 6, 7, 8])
y_nilai = np.array([50, 55, 65, 70, 75, 85, 88, 92])

# 2. Implementasi Metode Numerik (Least Squares Regression)
# Mencari persamaan y = mx + c
n = len(x_jam)
sum_x = np.sum(x_jam)
sum_y = np.sum(y_nilai)
sum_xy = np.sum(x_jam * y_nilai)
sum_xx = np.sum(x_jam * x_jam)

# Hitung gradien (m) dan intersep (c) sesuai rumus numerik
m = (n * sum_xy - sum_x * sum_y) / (n * sum_xx - sum_x**2)
c = (sum_y - m * sum_x) / n

# 3. Membuat Prediksi
y_prediksi = m * x_jam + c

print(f"Persamaan Regresi: Y = {m:.2f}X + {c:.2f}")

# 4. Visualisasi (Untuk Demonstrasi Video)
plt.scatter(x_jam, y_nilai, color='blue', label='Data Aktual')
plt.plot(x_jam, y_prediksi, color='red', label='Garis Regresi')
plt.title('Penerapan Regresi Linear: Jam Belajar vs Nilai')
plt.xlabel('Jam Belajar')
plt.ylabel('Nilai Ujian')
plt.legend()
plt.grid(True)
plt.show()