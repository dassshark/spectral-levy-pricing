# Спектральный метод ценообразования европейских опционов в экспоненциальных моделях Леви

Код и данные к статье

> О. Е. Кудрявцев, Д. В. Постолова. **Спектральный метод ценообразования европейских опционов в экспоненциальных моделях Леви с непараметрической оценкой характеристического показателя** // Вычислительные методы и программирование. 2026.

Репозиторий воспроизводит все рисунки и таблицы статьи: один ноутбук Jupyter считает все числа, сохраняет их в `results.json` и CSV-файлы, а рисунки в `figs/`.

[English summary below](#english-summary)

## О методе

Функция $e^{\lambda x}$ является собственной функцией инфинитезимального генератора процесса Леви: $\mathcal L e^{\lambda x} = \psi(-i\lambda)\,e^{\lambda x}$, где $\psi$ — характеристический показатель, $\mathbb E\,e^{i\xi X_t}=e^{t\psi(\xi)}$. Поэтому если функцию выплат в переменной $x=\ln(S/K)$ приблизить на отрезке $[-L,L]$ суммой

$$G(x)\approx\sum_k c_k e^{\lambda_k x},\qquad \lambda_k\in\{1,\,0,\,\pm i\pi n/L\},\ n=1,\dots,N_h,$$

то цена опциона выписывается в замкнутом виде для любого срока $\tau$:

$$V(x,\tau)=K e^{-r\tau}\,\mathrm{Re}\sum_k c_k \exp\big(\lambda_k x+\psi(-i\lambda_k)\tau\big).$$

Коэффициенты $c_k$ зависят только от выплаты и от $(L, N_h)$. Они считаются один раз и не меняются при смене модели, срока, спота и страйка. Колл получается из коэффициентов пута по паритету, стрэнгл — как сумма пута и колла с разными страйками. Базис из константы, $e^x$ и гармоник Фурье при $L=4$ хорошо обусловлен (число обусловленности $84$ при $N_h=30$). Гармоники попарно ортогональны, но $e^x$ не ортогональна константе, поэтому без масштабирования столбцов обусловленность растёт с $L$ как $e^L/(2\sqrt L)$.

Во второй части статьи предлагается **непараметрическая оценка** характеристического показателя по историческим логарифмическим доходностям,

$$\hat\psi^{\mathbb Q}(\xi)=\frac1{\Delta t}\,\frac1n\sum_{k}\big(e^{i\xi\tilde x_k}-1\big)+i\xi\Big(r-\frac1{\Delta t}\,\frac1n\sum_k\big(e^{\tilde x_k}-1\big)\Big),$$

где $\tilde x_k$ — центрированные приращения. Оценка сохраняет бесконечную делимость, а условие мартингальности $\hat\psi^{\mathbb Q}(-i)=r$ выполняется точно при любом объёме выборки. Это формула для соглашения о коррекции сноса, которое применяется, если пользователь предполагает наличие диффузионной компоненты. Для чисто скачкообразного случая в статье дано преобразование Эшера (формулы (16)–(17)): оно перевзвешивает эмпирические скачки множителями $e^{\theta\tilde x_k}$, а параметр $\theta$ существует и единствен для любой непостоянной выборки. Выбор соглашения данными не определяется. Подставляя $\hat\psi^{\mathbb Q}$ в формулу цены, получаем цену опциона без выбора параметрического семейства.

## Модели

Снос во всех моделях находится из условия мартингальности $\psi(-i)=r$; параметры ниже — из п. 3.4 статьи ($r=0.05$, $S_0=K=100$, $L=4$).

| Модель | Показатель без сноса $\psi^0(\xi)$ | Параметры |
|---|---|---|
| Блэк–Шоулз | $-\tfrac12\sigma^2\xi^2$ | $\sigma=0.20$ |
| Мертон | $-\tfrac12\sigma^2\xi^2+\lambda_J\big(e^{im\xi-\delta^2\xi^2/2}-1\big)$ | $\sigma=0.15,\ \lambda_J=1.5,\ m=-0.05,\ \delta=0.10$ |
| Коу | $-\tfrac12\sigma^2\xi^2+\lambda_J\Big(\dfrac{p\,\eta_+}{\eta_+-i\xi}+\dfrac{(1-p)\,\eta_-}{\eta_-+i\xi}-1\Big)$ | $\sigma=0.15,\ \lambda_J=2,\ p=0.6,\ \eta_+=10,\ \eta_-=8$ |
| Variance-Gamma | $-\dfrac1\nu\ln\big(1-i\theta\nu\xi+\tfrac12\sigma^2\nu\xi^2\big)$ | $\sigma=0.30,\ \theta=-0.10,\ \nu=0.20$ |
| Взвешенная сумма (разд. 4) | $i\mu^{\mathbb P}\xi+\sum_j\psi^0_j(w_j\xi)$ для Коу, Мертона и VG | $w=(0.4,\,0.3,\,0.3)$, $\mu^{\mathbb P}=0.08$ |

В п. 3.6 (малые сроки $\tau=0.01,\ 0.05,\ 0.1$) используются другие параметры, как и указано в статье: Мертон — $\sigma=0.18,\ \lambda_J=0.4,\ m=-0.10,\ \delta=0.20$; Коу — $\sigma=0.20,\ \lambda_J=1,\ p=0.4,\ \eta_+=10,\ \eta_-=5$; VG — те же.

## Состав репозитория

```
├── Spectral_Levy_final.ipynb   основной ноутбук: все расчёты статьи
├── spectral_levy.py            ядро метода отдельным модулем (модели, базис, подгонка, цены, Льюис, оценка psi)
├── examples/quickstart.py      короткий пример использования модуля
├── figs/                       рисунки статьи (результат прогона ноутбука)
├── results/                    числа статьи из того же прогона
│   ├── results.json                 все числа разд. 3–4
│   ├── merton_short_tau_*.csv       п. 3.6: Мертон, малые сроки (точность и время)
│   ├── kou_short_tau_*.csv          п. 3.6: Коу
│   └── vg_short_tau_*.csv           п. 3.6: VG
├── code/                       расчёты по повторной рецензии (раздел 9 ноутбука)
│   ├── core.py                      общее ядро (модели, базис, симуляция, оценка psi)
│   ├── mle.py                       ММП: табл. 6 и контрольный опыт Коу (табл. 7)
│   ├── esscher.py                   проверка преобразования Эшера на данных VG (табл. 7)
│   ├── misc.py                      ошибка подгонки выплаты, обусловленность (п. 3.2, 3.6)
│   └── vgcheck.py                   VG при tau = 0.01: проверка между узлами и эталона
├── results2/                   результаты скриптов из code/ (JSON)
├── requirements.txt
└── LICENSE
```

## Как запустить

Нужен Python 3.10 или новее (проверено на Python 3.13, NumPy 2.5, SciPy 1.18, pandas 3.0, Matplotlib 3.11).

```bash
git clone https://github.com/dassshark/spectral-levy-pricing.git
cd spectral-levy-pricing
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Весь ноутбук.** Откройте `Spectral_Levy_final.ipynb` в Jupyter и выполните ячейки сверху вниз (*Run All*) или запустите из командной строки:

```bash
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
    --output Spectral_Levy_executed.ipynb Spectral_Levy_final.ipynb
```

Полный прогон занимает около 30–40 минут на 4 ядрах, раздел 9 (скрипты из `code/`) — ещё около 10 минут. Дольше всего считаются обучаемый базис (рис. 1), сравнение с ММП (табл. 6–7) и VG при малых сроках. Скрипты из `code/` можно запускать и отдельно из корня репозитория, например `python code/mle.py kouadapt results2/kouadapt.json` или `python code/esscher.py results2/esscher.json`. Для быстрой проверки можно уменьшить `ANN_ITERS` в первой ячейке кода с 20000 до 5000. Ноутбук также запускается в Google Colab: загрузите файл и выполните *Runtime → Run all*.

Ноутбук записывает результаты в рабочую папку:

- `figs/` — рисунки 1–7;
- `results.json` — все числа разд. 3–4 (ключи перечислены ниже);
- `merton_results/`, `kou_results/`, `vg_results/` — расчёты п. 3.6: выбранные настройки (`selected_settings.csv`), время (`timing.csv`), сходимость, проверки эталона Льюиса;
- `merton_grid_diagnostics/` — диагностика сетки подгонки и длины $L$.

Файлы в `results/` репозитория — это результаты того прогона, по которому написан текст статьи; при повторном прогоне числа совпадают, кроме времени счёта, которое зависит от машины.

**Только модуль.** Для использования метода в своих задачах достаточно `spectral_levy.py`:

```python
import numpy as np
import spectral_levy as sl

psi = sl.make_psi("Kou", r=0.05)          # или свой psi: любая функция xi -> psi(xi), psi(-i) = r
lam = sl.lambdas_for(30)                  # N_h = 30 гармоник, L = 4
c = sl.fit(lam)                           # коэффициенты пута, один раз
S = np.linspace(80, 120, 5)
print(sl.put_price(S, K=100.0, tau=1.0, c=c, lam=lam, psi=psi, r=0.05))
print(sl.call_price(S, K=100.0, tau=0.5, c=c, lam=lam, psi=psi, r=0.05))   # те же c
```

```bash
python examples/quickstart.py
```

## Что воспроизводит каждый раздел ноутбука

| Раздел ноутбука | Статья | Выход |
|---|---|---|
| 0. Модели, базис, эталон Льюиса | п. 2–3, приложение | — |
| Ошибка аппроксимации функций выплат | п. 3.2 | вывод ячейки |
| 0a. Проверка формул приложения | приложение «Формулы Леви–Хинчина» | сверка сноса Мертона и Коу, интервал моментов VG |
| 1. Обусловленность: обучаемый базис против спектрального | п. 3.1, **рис. 1** | `figs/fig_cond_put.png`; `ann`, `spec_cond`, `spec_mse` |
| 2. Сходимость по $N_h$ | п. 3.3–3.4, **рис. 2**, **табл. 1** | `figs/fig_conv_put.png`; `conv_Nh`, `minNh_1e-3` |
| 3. Время, цена от спота, сроки без переподгонки | п. 3.4, **рис. 4**, **табл. 1**, **табл. 2** | `figs/fig_timing_price_put.png`; `timing`, `speedup_1000_eval_only`, `maturities`, `lewis_fft` |
| 4. Улыбка подразумеваемой волатильности | п. 3.4, **рис. 3** | `figs/fig_smile_put.png`; `iv_max_diff` |
| 5. Пут на взвешенной сумме Коу + Мертон + VG | п. 3.5, **рис. 5** | `figs/fig_put_mix.png`; `mix_put`, `coef_identity_maxdiff` |
| 6. Стрэнгл по коэффициентам пута | п. 3.5, **рис. 6** | `figs/fig_strangle_new.png`; `strangle_example`, `strangle_grid` |
| 7. Непараметрическая формула цены | п. 4.2–4.3 | `model_free`, `basis_error_atm`, `V_true` |
| 8. Моменты: кумулянты взвешенной суммы | п. 4.4, **рис. 7** | `figs/fig_cumulants_new.png`; `k2_check`, `cumulants_emp`, `cumulants_rn` |
| 7a. Сравнение с COS при $\tau=1$ | п. 3.6, **табл. 3** | `tau1_cos_comparison`, `tau1_timing_1000_strikes` |
| 7c. Диагностика «плато» ошибки | п. 3.3 | вывод ячейки |
| 7b. Непараметрическая оценка против ММП (прежний вариант) | п. 4.3 | вывод ячейки; в статье используется раздел 9 |
| Эксперименты для Мертона, VG, Коу (малые сроки) | п. 3.6, **табл. 4**, **табл. 5** | `merton_results/`, `vg_results/`, `kou_results/` → `results/*_short_tau_accuracy.csv`, `results/*_short_tau_timing.csv` (табл. 4 и 5 строятся по `*_short_tau_timing.csv`: проверка на 1000 точках) |
| 9. Расчёты по повторной рецензии | п. 3.2, 3.6, 4.2–4.3, **табл. 6**, **табл. 7** | `results2/mix025.json` (табл. 6), `mixadapt.json` (устойчивость к сетке), `kou025.json`, `kouadapt.json` (контрольный опыт Коу), `esscher.json` (Эшер), `misc.json` |

Во второй колонке «выход» имена без пути — ключи `results.json`.

## Соглашения и обозначения

- $x=\ln(S/K)$ — логарифмическая денежность, $\tau=T-t$ — срок до погашения.
- `L` — полуширина отрезка подгонки $[-L,L]$ по $x$ в спектральном методе, во всех расчётах $L=4$. Это не параметр усечения метода COS: у COS отрезок строится по кумулянтам, $x+c_1\mp L_{\cos}\sqrt{c_2+\sqrt{c_4}}$, его множитель в коде называется `L_cos` или `width`.
- $N_h$ — число гармоник (и число вычислений $\psi$ на вещественной оси), $N$ — число членов ряда COS; методы сравниваются по числу вычислений $\psi$.
- Время спектрального метода — только вычисление цен; однократная подгонка коэффициентов $c_k$ указана отдельно (`preparation_s` в CSV).
- Относительная ошибка $|V_{\text{spec}}-V_{\text{Lewis}}|/|V_{\text{Lewis}}|$ считается в точках, где $|V_{\text{Lewis}}|>10^{-3}S_0$.
- Эталон — формула Льюиса, вычисленная `scipy.integrate.quad`. В п. 3.6 она дополнительно сверяется с рядом Пуассона (Мертон), с представлением через гамма-распределение (VG) и с COS при $N=16384$ (Коу).
- Метки «зам. N» в комментариях кода — ссылки на пункты рецензии, по которым вносились изменения.

## Воспроизводимость

Все случайные выборки порождаются с фиксированными зёрнами (`numpy.random.default_rng`, `SeedSequence.spawn`), поэтому повторный прогон даёт те же числа. Средние ошибки в разд. 4 статьи приводятся с 95%-ными доверительными интервалами (50 реализаций в основном опыте, 20 — в опытах с ММП). Версия кода, соответствующая редакции статьи после повторной рецензии, помечена тегом [`v2.0`](https://github.com/dassshark/spectral-levy-pricing/tree/v2.0). Первая ячейка кода печатает версии Python и библиотек, платформу и все параметры. Время счёта зависит от машины; в статье оно измерено на Intel Xeon 2.1 ГГц, 4 ядра.

## Как цитировать

```bibtex
@article{KudryavtsevPostolova2026,
  author  = {Кудрявцев, О. Е. and Постолова, Д. В.},
  title   = {Спектральный метод ценообразования европейских опционов в экспоненциальных моделях Леви с непараметрической оценкой характеристического показателя},
  journal = {Вычислительные методы и программирование},
  year    = {2026}
}
```

## Лицензия

MIT, см. [LICENSE](LICENSE).

---

## English summary

Code accompanying the paper *O. E. Kudryavtsev, D. V. Postolova, “Spectral method for pricing European options in exponential Lévy models with nonparametric estimation of the characteristic exponent”, Numerical Methods and Programming, 2026.*

The payoff in log-moneyness $x=\ln(S/K)$ is approximated on $[-L,L]$ by a combination of a constant, $e^x$ and orthogonal Fourier harmonics. These are eigenfunctions of the generator of a Lévy process, so the option price for any maturity is available in closed form, $V=Ke^{-r\tau}\,\mathrm{Re}\sum_k c_k e^{\lambda_k x+\psi(-i\lambda_k)\tau}$. The coefficients $c_k$ are fitted once and do not depend on the model, maturity, spot or strike. The second part of the paper proposes a nonparametric estimator of the characteristic exponent from historical log-returns, mapped to a martingale measure by a chosen convention (drift correction if a diffusion component is assumed, or an Esscher transform in the pure-jump case).

- `Spectral_Levy_final.ipynb` reproduces every figure and table of the paper (Black–Scholes, Merton, Kou, Variance-Gamma and their weighted sum; put and strangle; comparison with the Lewis formula and the COS method; nonparametric estimator vs. maximum likelihood). A full run takes about 30–40 minutes on 4 cores.
- `spectral_levy.py` is a standalone module with the core method; see `examples/quickstart.py`.
- `code/` and `results2/` contain the experiments added after the second review (MLE control experiment, grid robustness, Esscher check); version tag `v2.0`.
- `figs/` and `results/` contain the figures and numbers used in the paper.

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 Spectral_Levy_final.ipynb
python examples/quickstart.py
```

Licensed under the MIT License.
