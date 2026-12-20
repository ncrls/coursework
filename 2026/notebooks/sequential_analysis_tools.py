"""
sequential_analysis_tools.py
============================

Инструменты для последовательного анализа (проверка простых гипотез
H0: θ = θ_0  против  H1: θ = θ_1, а также H0 против двух альтернатив θ_1, θ_2).

Содержание файла
----------------
1. Распределения и логарифм отношения правдоподобия (ЛОП)
2. Подход Вальда (границы, вероятности ошибок, среднее время остановки)
3. Границыи вероятности ошибок, полученные путём приближения случайного блуждания винеровским процессом
4. Моделирование одномерного блуждания и эмпирические ошибки
5. Вероятность выхода двумерного броуновского движения: f(C) и C(α)
6. Двумерное броуновское движение
7. Двумерное случайное блуждание (две альтернативы)
8. Графики

Общие соглашения
----------------
* Шаг ЛОП:  z_i = log f_{θ_1}(x_i) / f_{θ_0}(x_i),  S_n = z_1 + ... + z_n.
* Границы Вальда A > 0 и B > 0, продолжаем наблюдения, пока  -B < S_n < A.
    - S_n >= A   -> отвергаем H0;
    - S_n <= -B  -> принимаем H0.
  (B везде хранится положительным, нижняя граница -B.)
* Название распределения (строка): "bernoulli", "normal",
  "exponential" (параметр θ — интенсивность), "weibull" (θ — форма, масштаб = 1).
* rng — np.random.Generator (или None): источник случайности.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as sps
from scipy.optimize import least_squares, root_scalar
from scipy.special import digamma, gamma

# Распределения, у которых ЛОП-шаг линеен по наблюдению: z = k * x + b
AFFINE_DISTRIBUTIONS = ("bernoulli", "normal", "exponential")


# =====================================================================
# 1. РАСПРЕДЕЛЕНИЯ И ЛОГАРИФМ ОТНОШЕНИЯ ПРАВДОПОДОБИЯ
# =====================================================================

def sample_observations(
    distribution: str,
    theta: float,
    size,
    sigma: float = 1.0,
    scale: float = 1.0,
    rng: np.random.Generator | None = None
) -> np.ndarray:
    """
    Генерирует наблюдения x_i из распределения с истинным параметром theta.

    Параметры
    ----------
    distribution : "bernoulli" | "normal" | "exponential" | "weibull"
        bernoulli   : Bern(θ)
        normal      : N(θ, σ²), σ задаётся отдельно
        exponential : Exp(θ), θ — интенсивность (среднее 1/θ)
        weibull     : Weibull с формой θ и масштабом 1
    theta : истинное значение параметра.
    size : размер выборки (число или кортеж, например (num_paths, N)).
    sigma : σ для нормального распределения.
    rng : np.random.Generator / seed / None.
    """
    if rng is None:
        rng = np.random.default_rng()

    if distribution == "bernoulli":
        return sps.bernoulli.rvs(p=theta, size=size, random_state=rng) # type: ignore
    if distribution == "normal":
        return sps.norm.rvs(loc=theta, scale=sigma, size=size, random_state=rng) # type: ignore
    if distribution == "exponential":
        return sps.expon.rvs(scale=1.0 / theta, size=size, random_state=rng) # type: ignore
    if distribution == "weibull":
        return sps.weibull_min.rvs(c=theta, scale=scale, size=size, random_state=rng) # type: ignore
    raise ValueError(f"Неизвестное распределение: {distribution}")


def observation_mean_var(
    distribution: str, theta: float, sigma: float = 1.0
) -> tuple[float, float]:
    """
    Среднее и дисперсия одного наблюдения x (только для bernoulli,
    normal, exponential).

        bernoulli   : (θ, θ(1-θ))
        normal      : (θ, σ²)
        exponential : (1/θ, 1/θ²)
    """
    if distribution == "bernoulli":
        return theta, theta * (1 - theta)
    if distribution == "normal":
        return theta, sigma**2
    if distribution == "exponential":
        return 1.0 / theta, 1.0 / theta**2
    raise ValueError(f"Для {distribution} формула не задана")


def llr_coefficients(
    distribution: str, theta0: float, theta1: float, sigma: float = 1.0
) -> tuple[float, float]:
    """
    Коэффициенты (k, b) линейного шага ЛОП:  z = k * x + b.
    Подходит для bernoulli, normal, exponential.

    Формулы
    -------
    bernoulli  : b = ln((1-θ_1)/(1-θ_0)),   k = ln(θ_1/θ_0) - b
    normal     : k = (θ_1-θ_0)/σ²,          b = -(θ_1² - θ0²)/(2σ²)
    exponential: k = θ_0 - θ_1,             b = ln(θ_1/θ_0)
    """
    if distribution == "bernoulli":
        b = math.log((1 - theta1) / (1 - theta0))
        k = math.log(theta1 / theta0) - b
    elif distribution == "normal":
        k = (theta1 - theta0) / sigma**2
        b = -(theta1**2 - theta0**2) / (2 * sigma**2)
    elif distribution == "exponential":
        k = theta0 - theta1
        b = math.log(theta1 / theta0)
    else:
        raise ValueError(f"Для {distribution} шаг ЛОП не линеен по x")
    return k, b


def llr_step(
    distribution: str,
    x,
    theta0: float,
    theta1: float,
    sigma: float = 1.0,
):
    """
    Шаг ЛОП z = ln f_{θ_1}(x) / f_{θ_0}(x) для наблюдения(й) x.

    Для bernoulli / normal / exponential это k*x + b (см. llr_coefficients).
    Для Weibull (форма θ, масштаб 1):
        z = ln(θ_1/θ_0) + (θ_1-θ_0) ln x - x^θ_1 + x^θ_0.
    """
    if distribution in AFFINE_DISTRIBUTIONS:
        k, b = llr_coefficients(distribution, theta0, theta1, sigma)
        return k * np.asarray(x) + b
    if distribution == "weibull":
        x = np.asarray(x, dtype=float)
        return (
            math.log(theta1 / theta0)
            + (theta1 - theta0) * np.log(x)
            - x**theta1
            + x**theta0
        )
    raise ValueError(f"Неизвестное распределение: {distribution}")


def weibull_llr_cov(a_i: float, a_j: float) -> float:
    """
    Ковариация шагов ЛОП z_i, z_j для Вейбулла ПРИ ГИПОТЕЗЕ θ = θ_0.

    Здесь a_i = θ_i / θ_0,  a_j = θ_j / θ_0  (отношения параметров).
    Дисперсия шага — это weibull_llr_cov(a, a).

    Формула = A + B + C, где
        A = Γ(a_i+a_j+1) - Γ(a_i+1)Γ(a_j+1) - a_iΓ(a_i+1) - a_jΓ(a_j+1) + a_i + a_j - 1
        B = -(a_j-1)[Γ(a_i+1)ψ(a_i+1) + γ_E Γ(a_i+1)]
            -(a_i-1)[Γ(a_j+1)ψ(a_j+1) + γ_E Γ(a_j+1)]
        C = (a_i-1)(a_j-1) π²/6
    (Γ — гамма-функция, ψ — дигамма, γ_E — постоянная Эйлера).
    """
    gamma_e = np.euler_gamma

    A = (
        gamma(a_i + a_j + 1)
        - gamma(a_i + 1) * gamma(a_j + 1)
        - a_i * gamma(a_i + 1)
        - a_j * gamma(a_j + 1)
        + a_i
        + a_j
        - 1
    )

    term_i = gamma(a_i + 1) * digamma(a_i + 1) + gamma_e * gamma(a_i + 1)
    term_j = gamma(a_j + 1) * digamma(a_j + 1) + gamma_e * gamma(a_j + 1)
    B = -(a_j - 1) * term_i - (a_i - 1) * term_j

    C = (a_i - 1) * (a_j - 1) * (np.pi**2) / 6

    return A + B + C


def llr_mean_var(
    distribution: str,
    theta: float,
    theta0: float,
    theta1: float,
    sigma: float = 1.0,
) -> tuple[float, float]:
    """
    Среднее и дисперсия шага ЛОП z при истинном параметре theta.

    * bernoulli / normal / exponential: z = k x + b, поэтому
          E z = k E x + b,   Var z = k² Var x.
    * weibull: реализовано только для theta == theta0 (гипотеза):
          E z = 1 - Γ(a+1) - (a-1) γ_E + ln a,   a = θ_1/θ_0,
          Var z = weibull_llr_cov(a, a).
    """
    if distribution in AFFINE_DISTRIBUTIONS:
        k, b = llr_coefficients(distribution, theta0, theta1, sigma)
        mean_x, var_x = observation_mean_var(distribution, theta, sigma)
        return k * mean_x + b, k**2 * var_x

    if distribution == "weibull":
        if not math.isclose(theta, theta0):
            raise NotImplementedError(
                "Для Вейбулла моменты ЛОП реализованы только при θ = θ_0"
            )
        a = theta1 / theta0
        mean = 1 - gamma(a + 1) - (a - 1) * np.euler_gamma + math.log(a)
        var = weibull_llr_cov(a, a)
        return mean, var

    raise ValueError(f"Неизвестное распределение: {distribution}")


def llr_mean_cov_at_theta0(
    distribution: str,
    theta0: float,
    theta1: float,
    theta2: float,
    sigma: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Вектор средних (2,) и матрица ковариаций (2, 2) пары шагов ЛОП
        z^(1) = ln f_{θ_1}/f_{θ_0},   z^(2) = ln f_{θ_2}/f_{θ_0}
    при гипотезе θ = θ_0 (для двумерного блуждания).

    Для линейных шагов z^(i) = k_i x + b_i:
        Cov(z^(1), z^(2)) = k_1 k_2 Var(x)   — шаги жёстко скоррелированы.
    Для Вейбулла используется weibull_llr_cov.
    """
    if distribution in AFFINE_DISTRIBUTIONS:
        k1, b1 = llr_coefficients(distribution, theta0, theta1, sigma)
        k2, b2 = llr_coefficients(distribution, theta0, theta2, sigma)
        mean_x, var_x = observation_mean_var(distribution, theta0, sigma)

        mean = np.array([k1 * mean_x + b1, k2 * mean_x + b2])
        cov = var_x * np.array([[k1 * k1, k1 * k2], [k1 * k2, k2 * k2]])
        return mean, cov

    if distribution == "weibull":
        a1, a2 = theta1 / theta0, theta2 / theta0
        mean = np.array(
            [llr_mean_var("weibull", theta0, theta0, th, sigma)[0] for th in (theta1, theta2)]
        )
        cov = np.array(
            [
                [weibull_llr_cov(a1, a1), weibull_llr_cov(a1, a2)],
                [weibull_llr_cov(a1, a2), weibull_llr_cov(a2, a2)],
            ]
        )
        return mean, cov

    raise ValueError(f"Неизвестное распределение: {distribution}")


# =====================================================================
# 2. ПОДХОД ВАЛЬДА
# =====================================================================

def wald_borders(alpha: float, beta: float) -> tuple[float, float]:
    """
    Границы Вальда по заданным вероятностям ошибок.

        A = ln((1-β)/α),    B = ln((1-α)/β)       (обе положительные)

    Критерий: пока -B < S_n < A — продолжаем; S_n >= A — отвергаем H0;
    S_n <= -B — принимаем H0.
    """
    A = math.log((1 - beta) / alpha)
    B = math.log((1 - alpha) / beta)
    return A, B


def wald_error_probs(A: float, B: float) -> tuple[float, float]:
    """
    Крайние значения вероятностей ошибок (α, β) по границам Вальда A, B (обратная к wald_borders):

        α = (e^B - 1) / (e^{A+B} - 1),     β = (e^A - 1) / (e^{A+B} - 1).
    """
    denom = math.exp(A + B) - 1
    alpha = (math.exp(B) - 1) / denom
    beta = (math.exp(A) - 1) / denom
    return alpha, beta


def wald_expected_stopping_times(
    alpha: float, beta: float, mean0: float, mean1: float
) -> tuple[float, float]:
    """
    Приближённые средние времена остановки критерия Вальда (тождество Вальда
    E S_τ = E τ · E z, пренебрегая перескоком через границу).

    Параметры
    ----------
    mean0 : E_{θ_0} z  (< 0)  =  -KL(θ_0 || θ_1)
    mean1 : E_{θ_1} z  (> 0)  =   KL(θ_1 || θ_0)

    Возвращает (E_{θ_0} τ, E_{θ_1} τ):
        E_0 τ = [ α A - (1-α) B ] / mean0
        E_1 τ = [ (1-β) A - β B ] / mean1
    """
    A, B = wald_borders(alpha, beta)
    tau0 = (alpha * A - (1 - alpha) * B) / mean0
    tau1 = ((1 - beta) * A - beta * B) / mean1
    return tau0, tau1


# =====================================================================
# 3. ПРИБЛИЖЕНИЕ ВИНЕРОВСКИМ ПРОЦЕССОМ
# =====================================================================

def mart_drifts(mean0: float, mean1: float, var0: float, var1: float) -> tuple[float, float]:
    """
    Сносы μ_0, μ_1 для мартингальных формул: μ_i = E_{θ_i} z / Var_{θ_i} z.

    (Дисперсия берётся при гипотезе для обоих сносов — как в исходных
    ноутбуках.)
    """
    return mean0 / var0, mean1 / var1


def prob_mart(A: float, B: float, mu_0: float, mu_1: float) -> tuple[float, float]:
    """
    Вероятности ошибок (α, β) для границ A, B в мартингальном подходе
    (броуновское движение со сносом μ_i, выход из полосы (-B, A)):

        α = (1 - e^{2 μ0 B}) / (e^{-2 μ0 A} - e^{2 μ0 B})
        β = (e^{-2 μ1 A} - 1) / (e^{-2 μ1 A} - e^{2 μ1 B})
    """
    denom0 = np.exp(-2 * mu_0 * A) - np.exp(2 * mu_0 * B)
    denom1 = np.exp(-2 * mu_1 * A) - np.exp(2 * mu_1 * B)

    alpha = (1 - np.exp(2 * mu_0 * B)) / denom0
    beta = (np.exp(-2 * mu_1 * A) - 1) / denom1
    return alpha, beta


def border_mart(
    alpha: float,
    beta: float,
    mu_0: float,
    mu_1: float,
    init_A: float = 1.0,
    init_B: float = 1.0,
) -> tuple[float, float]:
    """
    Мартингальные границы (A, B) по заданным (α, β): численно решаем систему
        α(A, B) = alpha,   β(A, B) = beta       (формулы — в prob_mart).

    Решение ищется методом наименьших квадратов при A, B >= 1e-10
    (чтобы избежать деления на ноль).
    """

    def equations(vars_):
        A, B = vars_
        a, b = prob_mart(A, B, mu_0, mu_1)
        return [a - alpha, b - beta]

    res = least_squares(
        equations,
        x0=[init_A, init_B],
        bounds=([1e-10, 1e-10], [np.inf, np.inf]),
    )
    if not res.success:
        raise RuntimeError(f"Решение не найдено: {res.message}")
    return res.x[0], res.x[1]


# =====================================================================
# 4. ОДНОМЕРНОЕ БЛУЖДАНИЕ: МОДЕЛИРОВАНИЕ И ЭМПИРИЧЕСКИЕ ОШИБКИ
# =====================================================================

def simulate_llr_steps(
    distribution: str,
    theta_true: float,
    theta0: float,
    theta1: float,
    size,
    sigma: float = 1.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Шаги ЛОП z_i при истинном параметре theta_true:
    генерируем x_i ~ distribution(theta_true) и считаем z_i = llr_step(x_i).

    size : число шагов N или кортеж (num_paths, N).
    """
    if rng is None:
        rng = np.random.default_rng()

    x = sample_observations(distribution, theta_true, size, sigma, rng = rng)
    return llr_step(distribution, x, theta0, theta1, sigma)


def cumulative_path(steps: np.ndarray) -> np.ndarray:
    """
    Траектория блуждания из шагов: S_0 = 0, S_n = z_1 + ... + z_n.
    Работает по последней оси: (N,) -> (N+1,),  (M, N) -> (M, N+1).
    """
    steps = np.asarray(steps)
    path = np.zeros(steps.shape[:-1] + (steps.shape[-1] + 1,))
    path[..., 1:] = np.cumsum(steps, axis=-1)
    return path


def first_exit_1d(S: np.ndarray, A: float, B: float):
    """
    Момент первого выхода траектории(й) S из полосы (-B, A).

    Параметры
    ----------
    S : (N+1,) или (num_paths, N+1) — траектории с S_0 = 0.

    Возвращает (idx, side)
        idx  — номер шага остановки (если не вышла — N);
        side — +1: вышла через A (отвергаем H0),
               -1: вышла через -B (принимаем H0),
                0: не вышла за N шагов.
    """
    S = np.asarray(S)
    N = S.shape[-1] - 1

    crossed = (S >= A) | (S <= -B)
    stopped = crossed.any(axis=-1)

    idx = np.where(stopped, crossed.argmax(axis=-1), N)
    S_stop = np.take_along_axis(S, np.expand_dims(idx, -1), axis=-1)[..., 0]
    side = np.where(~stopped, 0, np.where(S_stop >= A, 1, -1))

    if idx.ndim == 0:  # одна траектория -> обычные числа
        return int(idx), int(side)
    return idx, side


def wald_empirical_errors(
    distribution: str,
    theta0: float,
    theta1: float,
    A: float,
    B: float,
    num_trials: int,
    N: int,
    sigma: float = 1.0,
    rng: np.random.Generator | None = None,
) -> dict:
    """
    Эмпирические вероятности ошибок 1 и 2 рода для границ (A, B) (подходят
    и границы Вальда, и мартингальные).

    Моделируем num_trials траекторий длины N при θ_0 и при θ_1:
        α̂ = доля траекторий при θ_0, вышедших через A;
        β̂ = доля траекторий при θ_1, вышедших через -B.
    (Доли считаются от всех траекторий; незавершённые — не ошибки.)

    Возвращает словарь: alpha_hat, beta_hat, tau0_mean, tau1_mean
    (средние времена остановки среди завершённых), not_stopped0, not_stopped1.
    """
    if rng is None:
            rng = np.random.default_rng()
    
    size = (num_trials, N)

    S0 = cumulative_path(simulate_llr_steps(distribution, theta0, theta0, theta1, size, sigma, rng))
    S1 = cumulative_path(simulate_llr_steps(distribution, theta1, theta0, theta1, size, sigma, rng))

    idx0, side0 = first_exit_1d(S0, A, B)
    idx1, side1 = first_exit_1d(S1, A, B)

    return {
        "alpha_hat": np.mean(side0 == 1),
        "beta_hat": np.mean(side1 == -1),
        "tau0_mean": idx0[side0 != 0].mean(), # type: ignore
        "tau1_mean": idx1[side1 != 0].mean(), # type: ignore
        "not_stopped0": np.mean(side0 == 0),
        "not_stopped1": np.mean(side1 == 0),
    }


# =====================================================================
# 5. ВЕРОЯТНОСТЬ ВЫХОДА 2D БРОУНОВСКОГО ДВИЖЕНИЯ: f(C) И C(α)
# =====================================================================

def prob_target_boundary(C: float, n_terms: int = 50) -> float:
    """
    Вероятность f(C) достижения «целевого» участка границы (p_2):

        f(C) = (4/π) Σ_{i>=0} (-1)^i / (2i+1) · exp( -B_i² / (C + sqrt(C² + B_i²)) ),
        B_i = π (2i+1) / 2.

    f возрастает от f(0) до 1 при C -> ∞. Ряд обрезается на n_terms слагаемых.
    """
    i = np.arange(n_terms)
    B_i = np.pi * (2 * i + 1) / 2
    exponent = -(B_i**2) / (C + np.sqrt(C**2 + B_i**2))
    terms = ((-1.0) ** i / (2 * i + 1)) * np.exp(exponent)
    return (4 / np.pi) * terms.sum()


def border_C(alpha: float = 0.05, n_terms: int = 50) -> float:
    """
    Порог C по ошибке первого рода: решает уравнение  f(C) = 1 - alpha
    (метод Брента на отрезке [1e-4, 1000]).

    Ошибка, если 1 - alpha <= f(0) (даже при C = 0 вероятность не меньше f(0))
    или если 1 - alpha >= 1.
    """
    target = 1 - alpha
    min_prob = prob_target_boundary(0.0, n_terms)

    if target <= min_prob:
        raise ValueError(
            f"1-alpha = {target} слишком мало: даже при C = 0 вероятность "
            f"не меньше {min_prob:.4f}"
        )
    if target >= 1.0:
        raise ValueError("Вероятность 1 достигается только при C -> inf")

    result = root_scalar(
        lambda C: prob_target_boundary(C, n_terms) - target,
        bracket=[1e-4, 1000],
        method="brentq",
    )
    if not result.converged:
        raise RuntimeError("Не удалось найти C")
    return result.root


# =====================================================================
# 6. ДВУМЕРНОЕ БРОУНОВСКОЕ ДВИЖЕНИЕ
# =====================================================================
# Область продолжения наблюдений для пары (X, Y) со сносом μ = (μ1, μ2):
#     |X μ2 - Y μ1| < C     (полоса вдоль направления сноса)   и
#      X μ1 + Y μ2  < C     (ограничение вдоль сноса)
#   * выход через полосу    (|X μ2 - Y μ1| >= C)  -> отвергаем H0  (side = +1);
#   * выход через «торец»   (X μ1 + Y μ2 >= C)    -> принимаем H0  (side = -1).

def brownian_motion_series(n: int, m: int, T: float = 1.0, rng: np.random.Generator | None = None) -> np.ndarray:
    """
    Одна траектория стандартного броуновского движения на [0, T] (n+1 узлов)
    через разложение по синусам с m гармониками:

        W_t = Z_0 t/√T + Σ_{k=1}^m Z_k · √(2T)/(π k) · sin(π k t / T),
        Z_k ~ N(0, 1) независимы.
    """
    if rng is None:
        rng = np.random.default_rng()
    t = np.linspace(0, T, n + 1)

    Z0 = rng.standard_normal()
    Zk = rng.standard_normal(m)

    k = np.arange(1, m + 1).reshape(m, 1)   # (m, 1)
    ak = np.sqrt(2 * T) / (np.pi * k)       # амплитуды, (m, 1)
    sin_matrix = np.sin(np.pi * k * t / T)  # (m, n+1)

    return Z0 * t / np.sqrt(T) + np.sum(Zk[:, None] * ak * sin_matrix, axis=0)


def simulate_drifted_bm_2d(
    mu1: float, mu2: float, T: float, n: int, num_paths: int = 1, rng: np.random.Generator | None = None
):
    """
    Двумерное броуновское движение со сносом (Эйлер, n шагов по dt = T/n):
        Z1_t = W1_t + μ1 t,   Z2_t = W2_t + μ2 t.

    Возвращает (t, Z1, Z2): t — (n+1,), Z1, Z2 — (num_paths, n+1).
    """
    if rng is None:
        rng = np.random.default_rng()
    dt = T / n
    t = dt * np.arange(n + 1)

    dW = rng.normal(0.0, np.sqrt(dt), size=(2, num_paths, n))
    W = np.zeros((2, num_paths, n + 1))
    W[:, :, 1:] = np.cumsum(dW, axis=2)

    return t, W[0] + mu1 * t, W[1] + mu2 * t


def first_exit_2d(X, Y, mu1: float, mu2: float, C: float):
    """
    Момент первого выхода пары траекторий (X, Y) из области продолжения
    (см. описание блока выше).

    X, Y : (N+1,) или (num_paths, N+1).

    Возвращает (idx, side)
        idx  — номер шага остановки (если не вышла — N);
        side — +1: выход через полосу (отвергаем H0),
               -1: выход через торец (принимаем H0),
                0: не вышла.
    При одновременном выходе считается выходом через торец (side = -1).
    """
    X, Y = np.asarray(X), np.asarray(Y)
    N = X.shape[-1] - 1

    band = np.abs(X * mu2 - Y * mu1) >= C
    target = X * mu1 + Y * mu2 >= C

    # N+1 — «не вышла» (чтобы строгое сравнение idx_band < idx_target было верным)
    idx_band = np.where(band.any(axis=-1), band.argmax(axis=-1), N + 1)
    idx_target = np.where(target.any(axis=-1), target.argmax(axis=-1), N + 1)

    idx = np.minimum(idx_band, idx_target)
    side = np.where(idx > N, 0, np.where(idx_band < idx_target, 1, -1))
    idx = np.minimum(idx, N)

    if idx.ndim == 0:
        return int(idx), int(side)
    return idx, side


def summarize_exits(idx, side, times=None) -> dict:
    """
    Сводка по выходам (для 1D и 2D, броуновского движения и блуждания).

    times : массив моментов времени для узлов (например t из
            simulate_drifted_bm_2d); если None, время = номер шага.

    Возвращает словарь:
        p_reject    — доля выходов через «отвергаем H0» среди вышедших траекторий
                      (при θ = θ_0 это α̂, при альтернативе — мощность 1-β̂),
        tau_mean    — среднее время остановки среди вышедших,
        not_reached — доля траекторий, не вышедших за отведённое время.
    """
    idx, side = np.asarray(idx), np.asarray(side)
    reached = side != 0
    tau = idx if times is None else np.asarray(times)[idx]

    return {
        "p_reject": (side[reached] == 1).mean() if reached.any() else np.nan,
        "tau_mean": tau[reached].mean() if reached.any() else np.nan,
        "not_reached": 1.0 - reached.mean(),
    }


# =====================================================================
# 7. ДВУМЕРНОЕ СЛУЧАЙНОЕ БЛУЖДАНИЕ (ДВЕ АЛЬТЕРНАТИВЫ θ_1, θ_2)
# =====================================================================
# Шаг: (z^(1), z^(2)) — ЛОП θ_1 против θ_0 и θ_2 против θ_0 по ОДНОМУ наблюдению.
# Снос при гипотезе: μ_i = E_0 z^(i) / Var_0 z^(i).
# Для Вейбулла шаги скоррелированы нетривиально -> поворачиваем в базис
# собственных векторов ковариационной матрицы (rotate=True).

def get_orthonormal_basis(sigma_11: float, sigma_22: float, sigma_12: float):
    """
    Ортонормированный базис из собственных векторов симметричной матрицы
    [[σ11, σ12], [σ12, σ22]].

    Возвращает (P, lambdas): P — матрица, столбцы которой — собственные
    векторы; lambdas — собственные значения (λ1 >= λ2).
    Переход в новый базис: v_new = P.T @ v_old.
    """
    # Матрица уже диагональна
    if np.isclose(sigma_12, 0):
        P = np.array([[1.0, 0.0], [0.0, 1.0]])
        lambdas = np.array([sigma_11, sigma_22])
        return P, lambdas

    # 1. Собственные значения
    trace = sigma_11 + sigma_22
    diff = sigma_11 - sigma_22
    discriminant = np.sqrt(diff**2 + 4 * sigma_12**2)

    lambda_1 = (trace + discriminant) / 2
    lambda_2 = (trace - discriminant) / 2

    # 2. Ненормированные собственные векторы
    v1 = np.array([sigma_12, lambda_1 - sigma_11])
    v2 = np.array([sigma_12, lambda_2 - sigma_11])

    # 3. Нормировка
    e1 = v1 / np.linalg.norm(v1)
    e2 = v2 / np.linalg.norm(v2)

    P = np.column_stack((e1, e2))
    lambdas = np.array([lambda_1, lambda_2])
    return P, lambdas


def drift_and_basis(
    distribution: str,
    theta0: float,
    theta1: float,
    theta2: float,
    sigma: float = 1.0,
    rotate: bool = False,
):
    """
    Вектор сноса μ (2,) и матрица поворота P (2, 2) для двумерного блуждания.

    rotate=False (Бернулли, нормальное, экспоненциальное — как в старых
        ноутбуках): μ_i = E_0 z^(i) / Var_0 z^(i),  P = единичная матрица.
    rotate=True (Вейбулл): переходим в собственный базис ковариации Σ:
        μ = (Pᵀ m) / λ,  где m — вектор средних, λ — собственные значения.
        Шаги надо поворачивать так же: z_new = Pᵀ z.
    """
    mean, cov = llr_mean_cov_at_theta0(distribution, theta0, theta1, theta2, sigma)

    if rotate:
        P, lambdas = get_orthonormal_basis(cov[0, 0], cov[1, 1], cov[0, 1])
        mu = (P.T @ mean) / lambdas
    else:
        P = np.eye(2)
        mu = mean / np.diag(cov)
    return mu, P


def simulate_steps_2d(
    distribution: str,
    theta_true: float,
    theta0: float,
    theta1: float,
    theta2: float,
    size,
    sigma: float = 1.0,
    P: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
):
    """
    Пара шагов (step_X, step_Y) двумерного блуждания при истинном theta_true.

    Одно наблюдение x даёт оба шага:
        z^(1) = llr_step(x; θ_0, θ_1),   z^(2) = llr_step(x; θ_0, θ_2),
    затем (при заданной P) поворот в новый базис: (step_X, step_Y) = Pᵀ (z^(1), z^(2)).

    size : N или (num_paths, N). Возвращает два массива формы size.
    """
    if rng is None:
        rng = np.random.default_rng()
    x = sample_observations(distribution, theta_true, size, sigma, rng = rng)
    z1 = llr_step(distribution, x, theta0, theta1, sigma)
    z2 = llr_step(distribution, x, theta0, theta2, sigma)

    if P is None:
        return z1, z2

    steps = np.tensordot(P.T, np.stack([z1, z2]), axes=([1], [0]))
    return steps[0], steps[1]


def mc_test_2d(
    distribution: str,
    theta_true: float,
    theta0: float,
    theta1: float,
    theta2: float,
    C: float,
    N: int,
    num_paths: int,
    sigma: float = 1.0,
    rotate: bool = False,
    rng: np.random.Generator | None = None,
) -> dict:
    """
    Монте-Карло для двумерного блуждания: доля выходов через «полосу».

    * theta_true = θ_0 -> p_reject = эмпирическая вероятность ошибки 1 рода α̂;
    * theta_true = θ_j, j =1,2 -> p_reject = эмпирическая мощность 1 - β̂.

    Возвращает словарь summarize_exits (p_reject, tau_mean, not_reached).
    """
    if rng is None:
            rng = np.random.default_rng()
    mu, P = drift_and_basis(distribution, theta0, theta1, theta2, sigma, rotate)
    sx, sy = simulate_steps_2d(
        distribution, theta_true, theta0, theta1, theta2, (num_paths, N), sigma, P, rng
    )
    X, Y = cumulative_path(sx), cumulative_path(sy)

    idx, side = first_exit_2d(X, Y, mu[0], mu[1], C)
    return summarize_exits(idx, side)

# =====================================================================
# 8. ГРАФИКИ
# =====================================================================

def plot_walk_with_borders(
    S,
    borders: dict[str, tuple[float, float]],
    title: str = "",
    ax=None,
    ylabel: str = "Значение статистики",
    show_after_stop: bool = True,
):
    """
    Одномерная траектория S_n и одна или несколько пар границ (A, -B).

    borders : словарь {"название": (A, B)}, например
              {"Вальд": (A_w, B_w), "Мартингальные": (A_m, B_m)}.
    Для каждой пары рисуются линии A и -B и точка остановки.
    До остановки по ПЕРВОЙ паре траектория синяя, после — зелёная.
    ax : куда рисовать (если None — создаётся новая фигура).
    show_after_stop : рисовать ли продолжение траектории после остановки
        (False — график обрезается по моменту остановки, масштаб удобнее).
    """
    own_fig = ax is None
    if own_fig:
        _, ax = plt.subplots(figsize=(8, 5))

    S = np.asarray(S)
    nodes = np.arange(len(S))
    colors = ["tab:green", "black", "tab:purple"]

    first_idx = None
    for (name, (A, B)), color in zip(borders.items(), colors):
        idx, side = first_exit_1d(S, A, B)
        if first_idx is None:
            first_idx = idx
        ax.axhline(A, color=color, linestyle="--", label=f"{name}: A={A:.2f}")
        ax.axhline(-B, color=color, linestyle="--", label=f"{name}: -B={-B:.2f}")
        if side != 0:
            ax.scatter(idx, S[idx], color=color, zorder=5, label=f"Остановка ({name}), n={idx}")

    ax.plot(nodes[: first_idx + 1], S[: first_idx + 1], color="blue", label="До остановки") # type: ignore
    if show_after_stop and first_idx < len(S) - 1: # type: ignore
        ax.plot(nodes[first_idx:], S[first_idx:], color="green", alpha=0.5, label="После остановки")

    ax.set_title(title)
    ax.set_xlabel("Номер наблюдения")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
    ax.grid(True)

    if own_fig:
        plt.show()


def plot_stopping_times(tau, title: str = "", expected: dict | None = None):
    """
    Гистограмма времён остановки и их среднее (красная пунктирная линия).
    expected : необязательный словарь {"подпись": значение} — дополнительные
               вертикальные линии (например теоретические средние).
    """
    tau = np.asarray(tau)
    plt.figure(figsize=(9, 5))
    plt.hist(tau, bins=30, alpha=0.7)
    plt.axvline(tau.mean(), color="r", linestyle="--", label=f"Среднее: {tau.mean():.2f}")
    for label, value in (expected or {}).items():
        plt.axvline(value, linestyle=":", color="k", label=f"{label}: {value:.2f}")
    plt.xlabel("Время остановки")
    plt.ylabel("Частота")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.show()


def plot_prob_target_curve(C_max: float = 5.0, num: int = 100, n_terms: int = 50):
    """График функции f(C) = prob_target_boundary(C) при C от 0.01 до C_max."""
    C_values = np.linspace(0.01, C_max, num)
    probs = [prob_target_boundary(C, n_terms) for C in C_values]

    plt.figure(figsize=(8, 5))
    plt.plot(C_values, probs, color="blue", linewidth=2)
    plt.title("Вероятность $p_2$")
    plt.xlabel("Масштаб границы C")
    plt.ylabel("Вероятность P")
    plt.ylim(0, 1.05)
    plt.xlim(0, C_max)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.show()


def plot_walk_2d(
    X,
    Y,
    mu,
    C: float,
    idx: int | None = None,
    title: str = "",
    ax=None,
    xlabel: str = r"$X_n$",
    ylabel: str = r"$Y_n$",
    show_after_stop: bool = True,
):
    """
    Двумерная траектория (X, Y) и границы области продолжения.

    Линии:
      * серая — «линия сдвига» (направление сноса μ через 0);
      * две красные, параллельные ей, на расстоянии C/|μ| (полоса);
      * красная, перпендикулярная ей, на расстоянии C/|μ| вдоль μ (торец).
    idx : номер шага остановки (из first_exit_2d). Если задан, до остановки
          траектория синяя, после — зелёная, и отмечена точка остановки.
    show_after_stop : рисовать ли продолжение траектории после остановки.
    """
    own_fig = ax is None
    if own_fig:
        _, ax = plt.subplots(figsize=(7, 7))

    mu = np.asarray(mu, dtype=float)
    mu_norm = np.linalg.norm(mu)
    u_dir = mu / mu_norm                                # вдоль сноса
    n_dir = np.array([-mu[1], mu[0]]) / mu_norm         # поперёк сноса

    p_top = C / mu_norm * n_dir
    p_bottom = -p_top
    p_stop = C / mu_norm * u_dir

    ax.axline((0, 0), mu, color="gray", linestyle="--", label="Линия сдвига") # type: ignore
    ax.axline(p_top, p_top + mu, color="red", linestyle="--", label=f"Порог C = {C:.3f}") # type: ignore
    ax.axline(p_bottom, p_bottom + mu, color="red", linestyle="--") # type: ignore
    ax.axline(p_stop, p_stop + n_dir, color="red", linestyle="--") # type: ignore

    if idx is None:
        ax.plot(X, Y, color="blue", label="Траектория")
    else:
        ax.plot(X[: idx + 1], Y[: idx + 1], color="blue", label="До остановки")
        ax.scatter(X[idx], Y[idx], color="red", zorder=5, label=f"Остановка, n = {idx}")
        if show_after_stop:
            ax.plot(X[idx:], Y[idx:], color="green", alpha=0.5, label="После остановки")

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
    ax.axis("equal")
    ax.grid(True)

    if own_fig:
        plt.show()


def plot_steps_2d(step_X, step_Y, mu, title: str = "", ax=None):
    """
    Шаги двумерного блуждания (точки, соединённые линией) и линия сдвига μ.
    Удобно, чтобы увидеть, что шаги лежат на одной прямой / в каком направлении
    идёт снос.
    """
    own_fig = ax is None
    if own_fig:
        _, ax = plt.subplots(figsize=(7, 7))

    ax.axline((0, 0), mu, color="gray", linestyle="--", label="Линия сдвига")
    ax.scatter(step_X, step_Y, color="black", s=10)
    ax.plot(step_X, step_Y, color="blue", alpha=0.4, label="Шаги")
    ax.set_title(title)
    ax.set_xlabel(r"$\tilde{X}$ (шаг)")
    ax.set_ylabel(r"$\tilde{Y}$ (шаг)")
    ax.legend(fontsize=8)
    ax.axis("equal")
    ax.grid(True)

    if own_fig:
        plt.show()

