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

# =============================================================================
# БЛОК 3: Множинна лінійна регресія та дисперсійний аналіз ANOVA
# =============================================================================
def run_block_3():
    print("=== БЛОК 3: Множинна регресія (CPU, Запити БД -> Час відгуку) та ANOVA ===")
    n = 100
    # 1. Генерація даних: Y = 10 + 0.5*X1 + 1.2*X2 + eps
    X1 = np.random.uniform(20, 90, n)       # CPU (%)
    X2 = np.random.uniform(5, 50, n)        # Запити до БД
    eps = np.random.normal(0, 4.0, n)       # Шум N(0, 4^2)
    Y = 10.0 + 0.5 * X1 + 1.2 * X2 + eps
    
    # 2. Оцінка коефіцієнтів beta_0, beta_1, beta_2 методом найменших квадратів (МНК)
    X_design = np.column_stack([np.ones(n), X1, X2])
    betas, _, _, _ = np.linalg.lstsq(X_design, Y, rcond=None)
    b0, b1, b2 = betas
    Y_hat = X_design @ betas
    residuals = Y - Y_hat
    
    # 3. Коефіцієнт детермінації R^2 та скоригований R^2_adj
    p_vars = 2  # Кількість предикторів (X1, X2)
    SS_tot = np.sum((Y - np.mean(Y)) ** 2)
    SS_res = np.sum(residuals ** 2)
    SS_reg = SS_tot - SS_res
    
    R2 = 1.0 - (SS_res / SS_tot)
    R2_adj = 1.0 - (1.0 - R2) * (n - 1) / (n - p_vars - 1)
    
    # 4. Дисперсійний аналіз ANOVA (F-критерій Фішера)
    df_reg = p_vars
    df_res = n - p_vars - 1
    MS_reg = SS_reg / df_reg
    MS_res = SS_res / df_res
    F_stat = MS_reg / MS_res
    p_val_F = 1.0 - stats.f.cdf(F_stat, dfn=df_reg, dfd=df_res)
    
    print(f"Оцінена модель: Y_hat = {b0:.4f} + {b1:.4f}*X1 + {b2:.4f}*X2")
    print(f"R^2 = {R2:.4f} | Скоригований R^2_adj = {R2_adj:.4f}")
    print(f"ANOVA: F-статистика = {F_stat:.2f} (df1={df_reg}, df2={df_res}) | p-value = {p_val_F:.2e}")
    if p_val_F < 0.05:
        print("Висновок ANOVA: p-value < 0.05 -> Рівняння регресії статистично значуще.\n")
        
    # 5. Графіки Y vs Y_hat та залишків e_i = y_i - y_hat_i
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    ax1.scatter(Y, Y_hat, color='green', alpha=0.7)
    ax1.plot([Y.min(), Y.max()], [Y.min(), Y.max()], 'r--', label='Ідеальний прогноз Y = Y_hat')
    ax1.set_title("Фактичні Y vs Прогнозовані Y_hat")
    ax1.set_xlabel("Фактичний час відгуку Y, мс")
    ax1.set_ylabel("Прогноз моделі Y_hat, мс")
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend()
    
    ax2.scatter(Y_hat, residuals, color='orange', alpha=0.7)
    ax2.axhline(0, color='black', linestyle='--')
    ax2.set_title("Графік залишків моделі (e_i = y_i - y_hat_i)")
    ax2.set_xlabel("Прогнозоване значення Y_hat, мс")
    ax2.set_ylabel("Залишки e_i, мс")
    ax2.grid(True, linestyle='--', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig("graphics/block3_mult_reg.png", dpi=300)
    plt.close()

# =============================================================================
# БЛОК 4: Варіант 8 (Швидкість БД vs обсяг індексу, кореляція Спірмена)
# =============================================================================
def run_block_4():
    print("=== БЛОК 4: Варіант 8 (Швидкість БД vs обсяг індексу, n=25) ===")
    n = 25
    # Моделюємо розмір індексу X (ГБ) та нелінійно зростаючий час запиту Y (мс)
    index_size_gb = np.sort(np.random.uniform(0.5, 45.0, n))
    query_time_ms = 4.0 + 1.8 * np.sqrt(index_size_gb) + 0.04 * (index_size_gb ** 1.4) + np.random.normal(0, 1.2, n)
    
    # Рангова кореляція Спірмена
    rho_spearman, p_val_s = stats.spearmanr(index_size_gb, query_time_ms)
    
    print(f"Кількість досліджених таблиць БД: n = {n}")
    print(f"Коефіцієнт рангової кореляції Спірмена rho = {rho_spearman:.4f}")
    print(f"Рівень значущості p-value = {p_val_s:.2e}")
    if p_val_s < 0.05:
        print("Висновок: Існує сильний статистично значущий монотонний зв'язок між обсягом індексу та часом запиту.\n")
        
    # Графік
    plt.figure(figsize=(8, 5))
    plt.scatter(index_size_gb, query_time_ms, color='purple', s=50, alpha=0.8, label='Таблиці БД (n=25)')
    plt.title(f"Блок 4: Залежність часу запиту БД від розміру індексу (rho = {rho_spearman:.3f})")
    plt.xlabel("Розмір індексу X, ГБ")
    plt.ylabel("Час виконання запиту Y, мс")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.savefig("graphics/block4_spearman_db.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    run_block_1()
    run_block_2()
    run_block_3()
    run_block_4()