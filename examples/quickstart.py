"""Быстрый пример: цены пута спектральным методом против формулы Льюиса.

Запуск из корня репозитория:
    python examples/quickstart.py
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import spectral_levy as sl  # noqa: E402

R, K, TAU, NH = 0.05, 100.0, 1.0, 30

lam = sl.lambdas_for(NH)          # базис: N_h = 30 гармоник, L = 4
c = sl.fit(lam)                   # коэффициенты пута: считаются один раз
spots = K*np.exp(np.linspace(-1, 1, 81))

print(f"Пут, K={K:g}, tau={TAU:g}, N_h={NH}, L=4; ошибка — относительно формулы Льюиса")
print(f"{'модель':8s} {'V(S=K)':>10s} {'макс. отн. ошибка':>18s} {'спектр., мс':>12s} {'Льюис, мс':>10s}")
for model in ["BS", "Merton", "Kou", "VG"]:
    psi = sl.make_psi(model, r=R)
    t0 = time.perf_counter(); spec = sl.put_price(spots, K, TAU, c, lam, psi, r=R); t1 = time.perf_counter()
    ref = np.array([sl.lewis_put(s, K, TAU, psi, r=R) for s in spots]); t2 = time.perf_counter()
    mask = np.abs(ref) > 0.1                       # порог 0.1% от S0, как в статье
    rel = np.max(np.abs(spec - ref)[mask]/np.abs(ref)[mask])
    atm = sl.put_price(K, K, TAU, c, lam, psi, r=R)[0]
    print(f"{model:8s} {atm:10.5f} {rel:18.2e} {1e3*(t1-t0):12.2f} {1e3*(t2-t1):10.1f}")

# Непараметрическая оценка psi по часовым приращениям (здесь — смоделированный Мертон).
# Одна реализация за 5 лет: ошибка цены определяется в основном малым числом скачков
# в выборке (см. разд. 4.3 статьи: ошибка убывает с ростом n).
rng = np.random.default_rng(0)
dt, n = 1/8760, 5*8760
q = sl.DEFAULT_PARAMS["Merton"]
jumps = rng.poisson(q["lam"]*dt, n)
x = (0.08*dt + q["sigma"]*np.sqrt(dt)*rng.standard_normal(n)
     + q["m"]*jumps + q["delta"]*np.sqrt(jumps)*rng.standard_normal(n))
psi_hat = sl.psi_hat_q(x, dt, r=R)
v_hat = sl.put_price(K, K, TAU, c, lam, psi_hat, r=R)[0]
v_true = sl.put_price(K, K, TAU, c, lam, sl.make_psi("Merton", r=R), r=R)[0]
print(f"\nНепараметрическая цена пута при деньгах (Мертон, n={n}): {v_hat:.4f}; по истинной psi: {v_true:.4f}")
