import os
import random
import math
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# Фіксація генератора псевдовипадкових чисел
random.seed(1800)
np.random.seed(1800)

# Створення папки для графіків
os.makedirs("graphics", exist_ok=True)


# =============================================================================
# БЛОК 1: Перевірка закону розподілу за критерієм Пірсона х^2
# =============================================================================
def run_block_1():
    print("=== БЛОК 1: Критерій згоди Пірсона х^2 (Затримка API, n=200) ===")
    n = 200
    alpha = 0.05
    x_bar = 112.5
    S = 21.4
    
    # Границі інтервалів та спостережувані частоти O_i
    bins = [(60, 75), (75, 90), (90, 105), (105, 120),
            (120, 135), (135, 150), (150, 165), (165, 180)]
    O = np.array([8, 22, 44, 52, 40, 20, 10, 4], dtype=float)
    k = len(bins)
    
    # 1. Теоретичні ймовірності p_i та очікувані частоти E_i
    p = np.zeros(k)
    for i, (a_low, a_high) in enumerate(bins):
        # Для крайніх інтервалів беремо хвости до -inf та +inf, щоб сума p_i = 1
        z_low = -np.inf if i == 0 else (a_low - x_bar) / S
        z_high = np.inf if i == k - 1 else (a_high - x_bar) / S
        p[i] = stats.norm.cdf(z_high) - stats.norm.cdf(z_low)
        
    E = n * p
    
    # 2. Спостережуване значення статистики Пірсона х^2
    chi2_obs = np.sum(((O - E) ** 2) / E)
    
    # 3. Ступені свободи: df = k - 1 - 2 = 5 (оцінили 2 параметри: mu та sigma)
    df = k - 1 - 2
    
    # 4. Критичне значення та p-value
    chi2_crit = stats.chi2.ppf(1.0 - alpha, df=df)
    p_value = 1.0 - stats.chi2.cdf(chi2_obs, df=df)
    
    print(f"{'Інтервал':<10} | {'O_i':<6} | {'E_i':<8} | {'(O_i-E_i)^2/E_i':<15}")
    for i, (a_low, a_high) in enumerate(bins):
        contrib = ((O[i] - E[i]) ** 2) / E[i]
        print(f"[{a_low:>3}; {a_high:>3}) | {O[i]:<6.0f} | {E[i]:<8.2f} | {contrib:<15.4f}")
        
    print(f"\nх^2_спост = {chi2_obs:.4f} | х^2_крит (df={df}) = {chi2_crit:.4f} | p-value = {p_value:.4f}")
    if p_value >= alpha:
        print("Висновок: p-value >= 0.05 -> Немає підстав відхиляти H0 (розподіл нормальний).\n")
    else:
        print("Висновок: p-value < 0.05 -> Відхиляємо H0.\n")
        
    # Графік порівняння O_i та E_i
    labels = [f"[{a};{b})" for a, b in bins]
    x_idx = np.arange(k)
    plt.figure(figsize=(9, 5))
    plt.bar(x_idx - 0.18, O, width=0.36, color='steelblue', label='Спостережувані O_i')
    plt.bar(x_idx + 0.18, E, width=0.36, color='coral', label='Очікувані E_i (Нормальний закон)')
    plt.xticks(x_idx, labels)
    plt.title("Блок 1: Перевірка нормальності за критерієм Пірсона х^2")
    plt.xlabel("Інтервали затримки, мс")
    plt.ylabel("Частота")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    plt.savefig("graphics/block1_chi2_fit.png", dpi=300)
    plt.close()

# =============================================================================
# БЛОК 2: Варіант 2 (А/В тест QuickSort vs MergeSort та парна регресія)
# =============================================================================
def run_block_2():
    print("=== БЛОК 2: Варіант 2 (QuickSort vs MergeSort та парна регресія) ===")
    alpha = 0.05
    # Параметри Варіанта 2
    n1, x1_bar, S1 = 60, 12.4, 2.1   # A: QuickSort
    n2, x2_bar, S2 = 60, 14.1, 1.8   # B: MergeSort
    
    # 1. Двовибірковий t-критерій Стьюдента (за зведеними параметрами)
    Sp2 = ((n1 - 1) * (S1 ** 2) + (n2 - 1) * (S2 ** 2)) / (n1 + n2 - 2)
    Sp = math.sqrt(Sp2)
    t_obs = (x1_bar - x2_bar) / (Sp * math.sqrt(1.0 / n1 + 1.0 / n2))
    df = n1 + n2 - 2
    p_val_t = 2.0 * (1.0 - stats.t.cdf(abs(t_obs), df=df))
    cohen_d = (x1_bar - x2_bar) / Sp
    
    print(f"A (QuickSort): x1 = {x1_bar} мс, S1 = {S1} | B (MergeSort): x2 = {x2_bar} мс, S2 = {S2}")
    print(f"t_спост = {t_obs:.4f} (df={df}) | p-value = {p_val_t:.6f} | Cohen's d = {cohen_d:.4f}")
    if p_val_t < alpha:
        print("Висновок t-тесту: p-value < 0.05 -> Різниця між алгоритмами статистично значуща (QuickSort швидший).")
        
    # 2. Парна кореляція та лінійна регресія: час Y (мс) від розміру масиву X (тис. елементів)
    X_size = np.linspace(10, 200, 60)
    Y_time = 2.5 + 0.095 * X_size + np.random.normal(0, 1.4, 60)
    
    r_pearson, p_val_r = stats.pearsonr(X_size, Y_time)
    R2 = r_pearson ** 2
    beta1 = r_pearson * (np.std(Y_time, ddof=1) / np.std(X_size, ddof=1))
    beta0 = np.mean(Y_time) - beta1 * np.mean(X_size)
    Y_pred = beta0 + beta1 * X_size
    
    print(f"Парна регресія: Y_hat = {beta0:.4f} + {beta1:.4f} * X")
    print(f"Кореляція Пірсона r = {r_pearson:.4f} (p = {p_val_r:.2e}) | Детермінація R^2 = {R2:.4f}\n")
    
    # Графік регресії
    plt.figure(figsize=(8, 5))
    plt.scatter(X_size, Y_time, color='green', alpha=0.7, label='Експериментальні заміри')
    plt.plot(X_size, Y_pred, color='red', linewidth=2, label=f'Регресія: y = {beta0:.2f} + {beta1:.3f}x (R²={R2:.3f})')
    plt.title("Блок 2: Залежність часу сортування від розміру масиву")
    plt.xlabel("Розмір масиву X, тис. елементів")
    plt.ylabel("Час виконання Y, мс")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.savefig("graphics/block2_sorting_reg.png", dpi=300)
    plt.close()

if __name__ == "__main__":
    run_block_1()
    run_block_2()