"""
spectral_levy — компактная реализация спектрального метода ценообразования
европейских опционов в экспоненциальных моделях Леви (ядро ноутбука
``Spectral_Levy_final.ipynb``, вынесенное в отдельный модуль).

Идея метода. Функция e^{lambda x} — собственная функция генератора процесса Леви:
    L e^{lambda x} = psi(-i lambda) e^{lambda x}.
Если выплату (в переменной x = ln(S/K), нормированную на K) приблизить суммой
    G(x) ~ sum_k c_k e^{lambda_k x},
то цена получается в замкнутом виде для любого срока tau:
    V(x, tau) = K e^{-r tau} Re sum_k c_k exp(lambda_k x + psi(-i lambda_k) tau).
Коэффициенты c_k зависят только от выплаты и (L, N_h), считаются один раз и
не зависят ни от модели psi, ни от tau, S, K.

Соглашения (совпадают со статьёй):
    * psi(xi) — характеристический показатель: E exp(i xi X_t) = exp(t psi(xi));
    * все показатели риск-нейтральные: снос выбирается из условия psi(-i) = r;
    * L — полуширина отрезка подгонки [-L, L] по x (в статье всюду L = 4).

Пример:
    >>> import spectral_levy as sl
    >>> psi = sl.make_psi("Kou", r=0.05)
    >>> lam = sl.lambdas_for(30)
    >>> c = sl.fit(lam)
    >>> sl.put_price(S=100.0, K=100.0, tau=1.0, c=c, lam=lam, psi=psi, r=0.05)
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import quad

__all__ = [
    "DEFAULT_PARAMS", "raw_exponent", "make_psi", "make_mixture_psi",
    "lambdas_for", "fit", "put_price", "call_price",
    "lewis_call", "lewis_put", "psi_hat_q",
]

L_DEFAULT = 4.0

# Параметры моделей из п. 3.4 статьи.
DEFAULT_PARAMS = {
    "BS":     dict(sigma=0.20),
    "Merton": dict(sigma=0.15, lam=1.5, m=-0.05, delta=0.10),
    "Kou":    dict(sigma=0.15, lam=2.0, p=0.6, ep=10.0, em=8.0),
    "VG":     dict(sigma=0.30, theta=-0.10, nu=0.20),
}


# --------------------------------------------------------------------------
#  Модели
# --------------------------------------------------------------------------
def raw_exponent(model: str, xi, params: dict | None = None):
    """psi^0(xi) — показатель модели без слагаемого со сносом.
    xi может быть комплексным (нужны psi(-i) и psi(u - i/2))."""
    xi = np.asarray(xi, dtype=np.complex128)
    q = DEFAULT_PARAMS[model] if params is None else params
    if model == "BS":
        return -0.5*q["sigma"]**2*xi**2
    if model == "Merton":
        return (-0.5*q["sigma"]**2*xi**2
                + q["lam"]*(np.exp(1j*q["m"]*xi - 0.5*q["delta"]**2*xi**2) - 1))
    if model == "Kou":
        return (-0.5*q["sigma"]**2*xi**2
                + q["lam"]*(q["p"]*q["ep"]/(q["ep"] - 1j*xi)
                            + (1 - q["p"])*q["em"]/(q["em"] + 1j*xi) - 1))
    if model == "VG":
        return -np.log(1 - 1j*q["theta"]*q["nu"]*xi
                       + 0.5*q["sigma"]**2*q["nu"]*xi**2)/q["nu"]
    raise KeyError(f"неизвестная модель: {model!r}")


def make_psi(model: str, r: float = 0.05, params: dict | None = None):
    """Риск-нейтральный показатель: снос mu подбирается из psi(-i) = r."""
    mu = r - float(np.real(raw_exponent(model, -1j, params)))

    def psi(xi):
        xi = np.asarray(xi, dtype=np.complex128)
        return 1j*mu*xi + raw_exponent(model, xi, params)
    return psi


def make_mixture_psi(weights=(0.4, 0.3, 0.3), mu_p: float = 0.08, r: float = 0.05,
                     models=("Kou", "Merton", "VG"), params: dict | None = None):
    """Взвешенная сумма процессов Леви (разд. 4 статьи):
    psi^P(xi) = i mu^P xi + sum_j psi_j^0(w_j xi) — вес масштабирует аргумент.
    Возвращает (psi_P, psi_Q), psi_Q получен линейной коррекцией сноса до psi(-i) = r."""
    w = np.asarray(weights, float)
    params = params or {}

    def psi_p(xi):
        xi = np.asarray(xi, dtype=np.complex128)
        return 1j*mu_p*xi + sum(raw_exponent(m, wj*xi, params.get(m))
                                for m, wj in zip(models, w))
    corr = r - float(np.real(psi_p(-1j)))

    def psi_q(xi):
        xi = np.asarray(xi, dtype=np.complex128)
        return psi_p(xi) + 1j*xi*corr
    return psi_p, psi_q


# --------------------------------------------------------------------------
#  Спектральный базис и подгонка коэффициентов
# --------------------------------------------------------------------------
def lambdas_for(Nh: int, L: float = L_DEFAULT, beta: float = 1.0):
    """Показатели базиса {1, 0} U {+-i xi_n}, xi_n = pi n^beta / L, n = 1..N_h."""
    xi = np.pi*np.arange(1, Nh + 1)**beta/L
    return np.concatenate([[1.0, 0.0], 1j*xi, -1j*xi])


def put_payoff(x):
    """Нормированная выплата пута (1 - e^x)^+."""
    return np.maximum(1 - np.exp(x), 0.0)


def _gauss_legendre(L: float, n_half: int, panels: int = 8, kinks=(0.0,)):
    """Составная квадратура Гаусса–Лежандра на (-L, L); излом x = 0 — граница панелей."""
    t, w = np.polynomial.legendre.leggauss(max(n_half//panels, 2))
    edges = np.array([-L, *kinks, L]); xs, ws = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        e = np.linspace(a, b, panels + 1)
        for i in range(panels):
            h = (e[i + 1] - e[i])/2
            xs.append(h*t + (e[i + 1] + e[i])/2); ws.append(h*w)
    return np.concatenate(xs), np.concatenate(ws)


def fit(lam, G=put_payoff, L: float = L_DEFAULT):
    """Коэффициенты непрерывного МНК: min || sum_k c_k e^{lambda_k x} - G ||_{L2(-L, L)}
    (квадратура Гаусса–Лежандра, 2 x 8 панелей, 2*max(1000, 4 N_h) узлов)."""
    Nh = (len(lam) - 2)//2
    x, w = _gauss_legendre(L, max(1000, 4*Nh))
    sw = np.sqrt(w)
    A = np.exp(x[:, None]*lam[None, :])*sw[:, None]
    return np.linalg.lstsq(A, G(x)*sw, rcond=None)[0]


# --------------------------------------------------------------------------
#  Цены
# --------------------------------------------------------------------------
def put_price(S, K, tau, c, lam, psi, r: float = 0.05):
    """Спектральная цена пута. S может быть массивом. Использует сопряжённую
    симметрию c_{-n} = conj(c_n): N_h вычислений psi на вещественной оси."""
    x = np.log(np.atleast_1d(np.asarray(S, float))/K)
    Nh = (len(lam) - 2)//2
    xi = lam[2:2 + Nh].imag
    g = np.exp(tau*psi(xi))*c[2:2 + Nh]
    v = (np.real(c[0])*np.exp(x + r*tau)      # lambda = 1: psi(-i) = r
         + np.real(c[1])                      # lambda = 0: psi(0) = 0
         + 2*np.real(np.exp(1j*np.outer(x, xi)) @ g))
    return K*np.exp(-r*tau)*v


def call_price(S, K, tau, c, lam, psi, r: float = 0.05):
    """Колл через паритет — из тех же коэффициентов пута, без переподгонки."""
    S = np.atleast_1d(np.asarray(S, float))
    return put_price(S, K, tau, c, lam, psi, r) + S - K*np.exp(-r*tau)


# --------------------------------------------------------------------------
#  Эталон: формула Льюиса
# --------------------------------------------------------------------------
def lewis_call(S, K, tau, psi, r: float = 0.05, umax: float = 200.0):
    """Колл по формуле Льюиса (интеграл по прямой Im z = -1/2, scipy quad на [0, umax])."""
    x = np.log(S/K)
    f = lambda u: np.real(np.exp(1j*u*x + tau*psi(u - 0.5j)))/(u*u + 0.25)
    integral = quad(f, 0, umax, limit=500)[0]
    return S - np.sqrt(S*K)*np.exp(-r*tau)*integral/np.pi


def lewis_put(S, K, tau, psi, r: float = 0.05, umax: float = 200.0):
    return lewis_call(S, K, tau, psi, r, umax) + K*np.exp(-r*tau) - S


# --------------------------------------------------------------------------
#  Непараметрическая оценка характеристического показателя (разд. 4)
# --------------------------------------------------------------------------
def psi_hat_q(increments, dt: float, r: float = 0.05):
    """Непараметрическая риск-нейтральная оценка по приращениям логарифма цены:
        psi_hat^Q(xi) = (1/dt) mean(e^{i xi x~_k} - 1) + i xi (r - (1/dt) mean(e^{x~_k} - 1)),
    x~_k — центрированные приращения. psi_hat^Q(-i) = r выполняется точно.
    Возвращает функцию xi -> psi_hat^Q(xi)."""
    xt = np.asarray(increments, float)
    xt = xt - xt.mean()
    drift = r - np.mean(np.expm1(xt))/dt

    def psi(xi):
        xi = np.asarray(xi, dtype=np.complex128)
        return (np.mean(np.exp(1j*np.multiply.outer(xi, xt)) - 1, axis=-1)/dt
                + 1j*xi*drift)
    return psi
