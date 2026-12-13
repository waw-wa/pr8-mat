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

if __name__ == "__main__":
    run_block_1()