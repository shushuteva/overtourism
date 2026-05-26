from __future__ import annotations

"""
Числена реализация на игровотеоретичния модел за свръхтуризъм
=================================================================

Този файл реализира базовия двузонов модел от дипломната работа:

    U_C(x) = v_C - tau - alpha_C * x
    U_P(T-x) = v_P + s - alpha_P * (T - x)

където:
    - C е централната зона;
    - P е периферната / алтернативната зона;
    - T е общият брой туристически достъпи в разглеждания период;
    - x е броят туристически достъпи към централната зона;
    - tau е таксата за достъп до централната зона;
    - s е стимулът за периферията;
    - v_C и v_P са нетните базови стойности на зоните;
    - alpha_C и alpha_P измерват чувствителността към crowding.

Частното равновесие е:

    x_N(tau, s) = (Delta_v - tau - s + alpha_P * T) / (alpha_C + alpha_P)

където Delta_v = v_C - v_P.

Социалната функция на благосъстоянието е:

    SW(x) = x*v_C + (T-x)*v_P
            - (alpha_C/2)*x^2
            - (alpha_P/2)*(T-x)^2
            - (beta/2)*x^2

Социалният оптимум е:

    x_SO = (Delta_v + alpha_P * T) / (alpha_C + alpha_P + beta)

При вътрешно решение оптималната обща корекция е:

    tau + s = beta * x_SO

Скриптът включва:
    1) общ клас за модела;
    2) калибрация на казуса „Венеция“ от дипломната работа;
    3) сценарен анализ;
    4) чувствителност по ключови параметри;
    5) автоматично генериране на таблици и графики.

Как да използвате файла
-----------------------
1. Изтеглете файла.
2. Стартирайте в терминал / конзола:

       python overtourism_numerical_model.py

3. Скриптът ще създаде папка `outputs` до самия файл и в нея ще запише:
       - CSV таблица със сценарии;
       - CSV таблици за чувствителност;
       - PNG графики;
       - JSON файл с параметрите на калибрацията.

Зависимости:
    numpy, pandas, matplotlib

Кодът е написан така, че лесно да се променят параметрите и да се използва
за друга дестинация освен Венеция.
"""

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, Optional
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------
# Помощни функции
# ---------------------------------------------------------------

def _clip(value: float, lower: float, upper: float) -> float:
    """Ограничава стойност в интервал [lower, upper]."""
    return max(lower, min(upper, value))


# ---------------------------------------------------------------
# Резултати от сценарий
# ---------------------------------------------------------------

@dataclass(slots=True)
class ScenarioResult:
    """Контейнер за резултатите от един сценарий."""

    name: str
    tau: float
    subsidy: float
    total_correction: float
    capacity: Optional[float]
    x_private: float
    x_realized: float
    share_center: float
    share_periphery: float
    utility_center: float
    utility_periphery: float
    welfare: float
    welfare_index: float
    welfare_gain_pct: float
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------
# Основен модел
# ---------------------------------------------------------------

@dataclass(slots=True)
class OvertourismModel:
    """
    Двузонов модел на свръхтуризма.

    Параметри
    ---------
    T : float
        Общ брой туристически достъпи в разглеждания период.
        В приложението за Венеция работим в хиляди достъпи на charge-day.
    v_c : float
        Нетна базова полезност / стойност на централната зона.
    v_p : float
        Нетна базова полезност / стойност на периферната зона.
    alpha_c : float
        Чувствителност към crowding в центъра.
    alpha_p : float
        Чувствителност към crowding в периферията.
    beta : float
        Допълнителен социален външен ефект от концентрация в центъра.
    label : str
        Етикет на модела (например "Venice").
    units : str
        Описание на единиците за T и x.
    """

    T: float
    v_c: float
    v_p: float
    alpha_c: float
    alpha_p: float
    beta: float
    label: str = "Two-zone overtourism model"
    units: str = "хил. туристически достъпа"

    def __post_init__(self) -> None:
        if self.T <= 0:
            raise ValueError("T трябва да е положително число.")
        if self.alpha_c < 0 or self.alpha_p < 0:
            raise ValueError("alpha_c и alpha_p трябва да са неотрицателни.")
        if self.alpha_c + self.alpha_p <= 0:
            raise ValueError("alpha_c + alpha_p трябва да е положително.")
        if self.beta < 0:
            raise ValueError("beta трябва да е неотрицателно.")

    @property
    def delta_v(self) -> float:
        """Разлика в нетната базова стойност между центъра и периферията."""
        return self.v_c - self.v_p

    def utilities(self, x: float, tau: float = 0.0, subsidy: float = 0.0) -> tuple[float, float]:
        """Връща полезностите U_C и U_P при дадено x."""
        u_c = self.v_c - tau - self.alpha_c * x
        u_p = self.v_p + subsidy - self.alpha_p * (self.T - x)
        return u_c, u_p

    def private_equilibrium(self, tau: float = 0.0, subsidy: float = 0.0) -> float:
        """
        Частно равновесие x_N(tau, subsidy), ограничено в [0, T].
        """
        numerator = self.delta_v - tau - subsidy + self.alpha_p * self.T
        denominator = self.alpha_c + self.alpha_p
        x_n = numerator / denominator
        return _clip(x_n, 0.0, self.T)

    def social_optimum(self, capacity: Optional[float] = None) -> float:
        """
        Социален оптимум x_SO.
        Ако capacity е зададено, прилага x* = min(x_SO, capacity).
        """
        numerator = self.delta_v + self.alpha_p * self.T
        denominator = self.alpha_c + self.alpha_p + self.beta
        x_so = numerator / denominator
        x_so = _clip(x_so, 0.0, self.T)
        if capacity is not None:
            return min(x_so, capacity)
        return x_so

    def social_welfare(self, x: float) -> float:
        """
        Социално благосъстояние SW(x).
        """
        return (
            x * self.v_c
            + (self.T - x) * self.v_p
            - 0.5 * self.alpha_c * x**2
            - 0.5 * self.alpha_p * (self.T - x) ** 2
            - 0.5 * self.beta * x**2
        )

    def target_correction(self, x_target: float) -> float:
        """
        Общата корекция c = tau + subsidy, необходима за постигане на x_target.

        От x_N = (Delta_v - c + alpha_P*T)/(alpha_C + alpha_P) следва:
            c = Delta_v + alpha_P*T - x_target*(alpha_C + alpha_P)
        """
        correction = self.delta_v + self.alpha_p * self.T - x_target * (self.alpha_c + self.alpha_p)
        return correction

    def optimal_total_correction(self, capacity: Optional[float] = None) -> float:
        """
        Оптималната обща корекция tau + subsidy.

        При вътрешно решение тя съвпада с beta * x_SO.
        При зададен капацитет връща корекцията за x_target = min(x_SO, capacity).
        """
        x_target = self.social_optimum(capacity=capacity)
        return max(0.0, self.target_correction(x_target))

    def optimal_policy_split(
        self,
        capacity: Optional[float] = None,
        lambda_tau: Optional[float] = None,
        c_tau: Optional[float] = None,
        c_subsidy: Optional[float] = None,
    ) -> tuple[float, float]:
        """
        Разделя оптималната корекция между такса и стимул.

        Вариант 1: ако е зададен lambda_tau in [0,1], тогава:
            tau = lambda_tau * correction
            subsidy = (1-lambda_tau) * correction

        Вариант 2: ако са зададени административните разходи c_tau и c_subsidy,
        се използва разходно-минимизиращият микс:
            tau* = c_subsidy/(c_tau + c_subsidy) * correction
            subsidy* = c_tau/(c_tau + c_subsidy) * correction

        Ако нищо не е зададено, по подразбиране се приема само такса.
        """
        correction = self.optimal_total_correction(capacity=capacity)
        if correction <= 0:
            return 0.0, 0.0

        if lambda_tau is not None:
            if not 0.0 <= lambda_tau <= 1.0:
                raise ValueError("lambda_tau трябва да е в интервала [0,1].")
            tau = lambda_tau * correction
            subsidy = (1.0 - lambda_tau) * correction
            return tau, subsidy

        if c_tau is not None and c_subsidy is not None:
            if c_tau <= 0 or c_subsidy <= 0:
                raise ValueError("c_tau и c_subsidy трябва да са положителни.")
            tau = (c_subsidy / (c_tau + c_subsidy)) * correction
            subsidy = (c_tau / (c_tau + c_subsidy)) * correction
            return tau, subsidy

        return correction, 0.0

    def welfare_index(self, x: float, baseline_x: Optional[float] = None) -> float:
        """
        Индекс на благосъстоянието, нормализиран така, че базата да е 100.
        """
        if baseline_x is None:
            baseline_x = self.private_equilibrium()
        base_sw = self.social_welfare(baseline_x)
        current_sw = self.social_welfare(x)
        if np.isclose(base_sw, 0.0):
            raise ZeroDivisionError("Базовото благосъстояние е нула; индексът не може да се изчисли.")
        return 100.0 * current_sw / base_sw

    def price_of_anarchy(self, tau: float = 0.0, subsidy: float = 0.0) -> float:
        """
        Price of Anarchy = SW(x_SO) / SW(x_N).
        """
        x_n = self.private_equilibrium(tau=tau, subsidy=subsidy)
        x_so = self.social_optimum()
        return self.social_welfare(x_so) / self.social_welfare(x_n)

    def welfare_loss(self, tau: float = 0.0, subsidy: float = 0.0) -> float:
        """
        Абсолютна загуба на благосъстояние спрямо социалния оптимум.
        """
        x_n = self.private_equilibrium(tau=tau, subsidy=subsidy)
        x_so = self.social_optimum()
        return self.social_welfare(x_so) - self.social_welfare(x_n)

    def scenario(
        self,
        name: str,
        tau: float = 0.0,
        subsidy: float = 0.0,
        capacity: Optional[float] = None,
        note: str = "",
    ) -> ScenarioResult:
        """
        Изчислява резултата от един сценарий.

        capacity, ако е зададен, действа като твърд лимит x = min(x_N, capacity).
        """
        x_private = self.private_equilibrium(tau=tau, subsidy=subsidy)
        x_realized = min(x_private, capacity) if capacity is not None else x_private
        u_c, u_p = self.utilities(x_realized, tau=tau, subsidy=subsidy)
        welfare = self.social_welfare(x_realized)
        baseline_x = self.private_equilibrium()
        welfare_index = self.welfare_index(x_realized, baseline_x=baseline_x)
        welfare_gain_pct = welfare_index - 100.0
        return ScenarioResult(
            name=name,
            tau=tau,
            subsidy=subsidy,
            total_correction=tau + subsidy,
            capacity=capacity,
            x_private=x_private,
            x_realized=x_realized,
            share_center=x_realized / self.T,
            share_periphery=(self.T - x_realized) / self.T,
            utility_center=u_c,
            utility_periphery=u_p,
            welfare=welfare,
            welfare_index=welfare_index,
            welfare_gain_pct=welfare_gain_pct,
            note=note,
        )

    def scenarios_to_frame(self, scenarios: Iterable[ScenarioResult]) -> pd.DataFrame:
        """Преобразува списък от сценарии в DataFrame."""
        frame = pd.DataFrame([s.to_dict() for s in scenarios])
        numeric_cols = [
            "tau",
            "subsidy",
            "total_correction",
            "capacity",
            "x_private",
            "x_realized",
            "share_center",
            "share_periphery",
            "utility_center",
            "utility_periphery",
            "welfare",
            "welfare_index",
            "welfare_gain_pct",
        ]
        for col in numeric_cols:
            if col in frame.columns:
                frame[col] = pd.to_numeric(frame[col], errors="coerce")
        return frame

    def parameter_sensitivity(
        self,
        parameter: str,
        values: Iterable[float],
        tau: float = 0.0,
        subsidy: float = 0.0,
        capacity: Optional[float] = None,
    ) -> pd.DataFrame:
        """
        Чувствителност на модела спрямо един параметър.

        Връща таблица със:
            - стойност на параметъра;
            - x_N;
            - x_SO;
            - необходима оптимална корекция;
            - социално благосъстояние при x_N и x_SO;
            - PoA.
        """
        rows = []
        for value in values:
            params = asdict(self)
            params[parameter] = float(value)
            candidate = OvertourismModel(**params)
            x_n = candidate.private_equilibrium(tau=tau, subsidy=subsidy)
            x_r = min(x_n, capacity) if capacity is not None else x_n
            x_so = candidate.social_optimum(capacity=capacity)
            rows.append(
                {
                    parameter: float(value),
                    "x_private": x_n,
                    "x_realized": x_r,
                    "x_social_optimum": x_so,
                    "optimal_total_correction": candidate.optimal_total_correction(capacity=capacity),
                    "sw_private": candidate.social_welfare(x_r),
                    "sw_social_optimum": candidate.social_welfare(x_so),
                    "price_of_anarchy": candidate.social_welfare(x_so) / candidate.social_welfare(x_r),
                }
            )
        return pd.DataFrame(rows)

    def correction_sweep(
        self,
        correction_values: Iterable[float],
        capacity: Optional[float] = None,
    ) -> pd.DataFrame:
        """
        Променя общата корекция c = tau + subsidy и следи резултата.
        За удобство приемаме tau = c и subsidy = 0 при изчислението.
        """
        rows = []
        baseline_x = self.private_equilibrium()
        for c in correction_values:
            x_n = self.private_equilibrium(tau=float(c), subsidy=0.0)
            x_r = min(x_n, capacity) if capacity is not None else x_n
            rows.append(
                {
                    "correction": float(c),
                    "x_private": x_n,
                    "x_realized": x_r,
                    "share_center": x_r / self.T,
                    "welfare": self.social_welfare(x_r),
                    "welfare_index": self.welfare_index(x_r, baseline_x=baseline_x),
                }
            )
        return pd.DataFrame(rows)

    @classmethod
    def calibrate_from_observed_equilibrium(
        cls,
        T: float,
        observed_x_private: float,
        alpha_c: float,
        alpha_p: float,
        beta: float,
        v_p: float = 10.0,
        tau: float = 0.0,
        subsidy: float = 0.0,
        label: str = "Calibrated model",
        units: str = "хил. туристически достъпа",
    ) -> "OvertourismModel":
        """
        Калибрира v_c от наблюдавано частно равновесие x_N.

        От равновесието:
            observed_x_private = (Delta_v - tau - subsidy + alpha_P*T)/(alpha_C + alpha_P)

        следва:
            Delta_v = observed_x_private*(alpha_C + alpha_P) - alpha_P*T + tau + subsidy

        Понеже само разликата Delta_v влияе върху x_N и x_SO, задаваме v_p,
        а после определяме v_c = v_p + Delta_v.

        Параметърът v_p играе ролята на нормировъчна константа и променя нивото
        на SW, но не променя x_N и x_SO.
        """
        delta_v = observed_x_private * (alpha_c + alpha_p) - alpha_p * T + tau + subsidy
        v_c = v_p + delta_v
        return cls(
            T=T,
            v_c=v_c,
            v_p=v_p,
            alpha_c=alpha_c,
            alpha_p=alpha_p,
            beta=beta,
            label=label,
            units=units,
        )


# ---------------------------------------------------------------
# Калибрация за Венеция (от дипломната работа)
# ---------------------------------------------------------------

def build_venice_model() -> OvertourismModel:
    """
    Създава числения модел за казуса „Венеция“.

    Използвани стойности (в хиляди туристически достъпа на charge-day):
        T = 64.9
        observed_x_private = 46.1
        alpha_C = alpha_P = 0.20
        beta = 0.15
        v_P = 10.0  (нормировка на нивото на благосъстояние)

    От тези стойности следва:
        Delta_v = 5.46
        v_C = 15.46
        x_SO ≈ 33.53
        optimal_total_correction ≈ 5.03 евро
    """
    return OvertourismModel.calibrate_from_observed_equilibrium(
        T=64.9,
        observed_x_private=46.1,
        alpha_c=0.20,
        alpha_p=0.20,
        beta=0.15,
        v_p=10.0,
        label="Venice calibration",
        units="хил. туристически достъпа на charge-day",
    )


# ---------------------------------------------------------------
# Сценарии
# ---------------------------------------------------------------

def default_scenarios(model: OvertourismModel) -> list[ScenarioResult]:
    """Стандартни сценарии от дипломната работа."""
    return [
        model.scenario(
            name="1) Без интервенция",
            tau=0.0,
            subsidy=0.0,
            note="Базово децентрализирано равновесие.",
        ),
        model.scenario(
            name="2) Само такса 2 евро",
            tau=2.0,
            subsidy=0.0,
            note="Умерен ценови сигнал към централната зона.",
        ),
        model.scenario(
            name="3) Само такса 5 евро",
            tau=5.0,
            subsidy=0.0,
            note="Корекция, близка до оптималната за калибрацията.",
        ),
        model.scenario(
            name="4) Такса 2 + стимул 2 евро",
            tau=2.0,
            subsidy=2.0,
            note="Смесена политика: наказание + положителен стимул.",
        ),
        model.scenario(
            name="5) Твърд капацитет K=30",
            tau=0.0,
            subsidy=0.0,
            capacity=30.0,
            note="Количествен лимит за най-натоварените дни.",
        ),
    ]


# ---------------------------------------------------------------
# Разширения на модела: сезонност и краткосрочни наеми
# ---------------------------------------------------------------

def seasonal_outcomes(
    T_peak: float,
    T_offpeak: float,
    delta_v_peak: float,
    delta_v_offpeak: float,
    alpha_peak: float,
    alpha_offpeak: float,
    beta_peak: float,
    beta_offpeak: float,
    v_p: float = 10.0,
) -> pd.DataFrame:
    """
    Двупериоден сезонен пример.

    Идеята следва разширението от дипломната работа:
        x_t^N = (Delta_v_t - tau_t - s_t + alpha_{P,t} * T_t) / (alpha_{C,t} + alpha_{P,t})
        x_t^SO = (Delta_v_t + alpha_{P,t} * T_t) / (alpha_{C,t} + alpha_{P,t} + beta_t)

    Тук разглеждаме пиков и непиков период при симетрични crowding параметри.
    """
    periods = []
    for period_name, T, delta_v, alpha, beta in [
        ("Peak", T_peak, delta_v_peak, alpha_peak, beta_peak),
        ("Off-peak", T_offpeak, delta_v_offpeak, alpha_offpeak, beta_offpeak),
    ]:
        model = OvertourismModel(
            T=T,
            v_c=v_p + delta_v,
            v_p=v_p,
            alpha_c=alpha,
            alpha_p=alpha,
            beta=beta,
            label=f"Seasonal example: {period_name}",
            units="хил. туристически достъпа",
        )
        x_n = model.private_equilibrium()
        x_so = model.social_optimum()
        periods.append(
            {
                "period": period_name,
                "T": T,
                "delta_v": delta_v,
                "alpha": alpha,
                "beta": beta,
                "x_private": x_n,
                "x_social_optimum": x_so,
                "optimal_total_correction": model.optimal_total_correction(),
                "welfare_index_at_optimum": model.welfare_index(x_so),
            }
        )
    return pd.DataFrame(periods)


def short_term_rental_extension(
    base_model: OvertourismModel,
    q_values: Iterable[float],
    lambda_q: float,
    rho_q: float,
) -> pd.DataFrame:
    """
    Илюстрация на разширението с регулация на краткосрочните наеми.

    В дипломната работа е въведено:
        Delta_v(q) = Delta_v0 - lambda_q * q
        beta(q)    = beta0    - rho_q * q

    където q in [0,1] е интензивност на регулацията.
    По-високо q намалява предимството на центъра и допълнителния социален разход.
    """
    rows = []
    delta_v0 = base_model.delta_v
    beta0 = base_model.beta
    for q in q_values:
        q = float(q)
        delta_v_q = delta_v0 - lambda_q * q
        beta_q = max(0.0, beta0 - rho_q * q)
        candidate = OvertourismModel(
            T=base_model.T,
            v_c=base_model.v_p + delta_v_q,
            v_p=base_model.v_p,
            alpha_c=base_model.alpha_c,
            alpha_p=base_model.alpha_p,
            beta=beta_q,
            label=f"STR regulation q={q:.2f}",
            units=base_model.units,
        )
        x_n = candidate.private_equilibrium()
        x_so = candidate.social_optimum()
        rows.append(
            {
                "q": q,
                "delta_v(q)": delta_v_q,
                "beta(q)": beta_q,
                "x_private": x_n,
                "x_social_optimum": x_so,
                "optimal_total_correction": candidate.optimal_total_correction(),
                "welfare_index_at_private": candidate.welfare_index(x_n),
                "welfare_index_at_optimum": candidate.welfare_index(x_so),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------
# Графики
# ---------------------------------------------------------------

def make_plots(model: OvertourismModel, output_dir: Path) -> None:
    """Генерира основните графики за приложния анализ."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1) Поток към центъра при различна корекция
    corrections = np.linspace(0.0, 10.0, 201)
    sweep = model.correction_sweep(corrections)
    x_so = model.social_optimum()
    c_star = model.optimal_total_correction()

    fig = plt.figure(figsize=(10, 6))
    plt.plot(sweep["correction"], sweep["x_realized"], label="x_N(c)")
    plt.axhline(y=x_so, linestyle="--", label=f"x_SO = {x_so:.2f}")
    plt.axvline(x=c_star, linestyle="--", label=f"c* = {c_star:.2f}")
    plt.xlabel("Обща корекция c = τ + s (евро)")
    plt.ylabel(f"Поток към центъра x ({model.units})")
    plt.title("Централен поток при промяна на общата корекция")
    plt.legend()
    plt.tight_layout()
    fig.savefig(output_dir / "01_flow_vs_correction.png", dpi=200)
    plt.close(fig)

    # 2) Индекс на благосъстоянието при различна корекция
    fig = plt.figure(figsize=(10, 6))
    plt.plot(sweep["correction"], sweep["welfare_index"], label="Индекс на благосъстоянието")
    plt.axvline(x=c_star, linestyle="--", label=f"c* = {c_star:.2f}")
    plt.axhline(y=100.0, linestyle=":", label="База = 100")
    plt.xlabel("Обща корекция c = τ + s (евро)")
    plt.ylabel("Индекс на благосъстоянието")
    plt.title("Благосъстояние спрямо ценовата / стимулната корекция")
    plt.legend()
    plt.tight_layout()
    fig.savefig(output_dir / "02_welfare_vs_correction.png", dpi=200)
    plt.close(fig)

    # 3) Чувствителност по beta
    beta_values = np.linspace(0.05, 0.35, 121)
    beta_df = model.parameter_sensitivity("beta", beta_values)
    fig = plt.figure(figsize=(10, 6))
    plt.plot(beta_df["beta"], beta_df["x_social_optimum"], label="x_SO(beta)")
    plt.plot(beta_df["beta"], beta_df["optimal_total_correction"], label="c*(beta)")
    plt.xlabel("β")
    plt.ylabel("Стойност")
    plt.title("Чувствителност към социалния външен ефект β")
    plt.legend()
    plt.tight_layout()
    fig.savefig(output_dir / "03_sensitivity_beta.png", dpi=200)
    plt.close(fig)

    # 4) Чувствителност по T
    T_values = np.linspace(45.0, 85.0, 161)
    T_df = model.parameter_sensitivity("T", T_values)
    fig = plt.figure(figsize=(10, 6))
    plt.plot(T_df["T"], T_df["x_private"], label="x_N(T)")
    plt.plot(T_df["T"], T_df["x_social_optimum"], label="x_SO(T)")
    plt.xlabel("T")
    plt.ylabel(f"Поток към центъра ({model.units})")
    plt.title("Чувствителност към общия туристически поток T")
    plt.legend()
    plt.tight_layout()
    fig.savefig(output_dir / "04_sensitivity_T.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------
# Запис на резултати
# ---------------------------------------------------------------

def save_results(model: OvertourismModel, output_dir: Path) -> None:
    """Изчислява и записва всички основни резултати."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1) Параметри на модела
    params = {
        **asdict(model),
        "delta_v": model.delta_v,
        "x_private_baseline": model.private_equilibrium(),
        "x_social_optimum": model.social_optimum(),
        "optimal_total_correction": model.optimal_total_correction(),
        "price_of_anarchy": model.price_of_anarchy(),
        "welfare_loss_vs_optimum": model.welfare_loss(),
    }
    with open(output_dir / "venice_model_parameters.json", "w", encoding="utf-8") as f:
        json.dump(params, f, ensure_ascii=False, indent=2)

    # 2) Сценарен анализ
    scenarios = default_scenarios(model)
    scenario_df = model.scenarios_to_frame(scenarios)
    scenario_df.to_csv(output_dir / "venice_scenarios.csv", index=False, encoding="utf-8-sig")

    # 3) Чувствителности
    beta_values = np.linspace(0.05, 0.35, 121)
    beta_df = model.parameter_sensitivity("beta", beta_values)
    beta_df.to_csv(output_dir / "sensitivity_beta.csv", index=False, encoding="utf-8-sig")

    alpha_values = np.linspace(0.05, 0.40, 141)
    alpha_df = model.parameter_sensitivity("alpha_c", alpha_values)
    alpha_df.to_csv(output_dir / "sensitivity_alpha_c.csv", index=False, encoding="utf-8-sig")

    T_values = np.linspace(45.0, 85.0, 161)
    T_df = model.parameter_sensitivity("T", T_values)
    T_df.to_csv(output_dir / "sensitivity_T.csv", index=False, encoding="utf-8-sig")

    # 4) Разширения
    seasonal_df = seasonal_outcomes(
        T_peak=70.0,
        T_offpeak=40.0,
        delta_v_peak=model.delta_v,
        delta_v_offpeak=model.delta_v * 0.8,
        alpha_peak=0.20,
        alpha_offpeak=0.15,
        beta_peak=0.15,
        beta_offpeak=0.08,
        v_p=model.v_p,
    )
    seasonal_df.to_csv(output_dir / "seasonal_extension.csv", index=False, encoding="utf-8-sig")

    q_values = np.linspace(0.0, 1.0, 21)
    str_df = short_term_rental_extension(
        base_model=model,
        q_values=q_values,
        lambda_q=2.0,
        rho_q=0.08,
    )
    str_df.to_csv(output_dir / "short_term_rental_extension.csv", index=False, encoding="utf-8-sig")

    # 5) Sweep по корекцията
    correction_values = np.linspace(0.0, 10.0, 201)
    sweep_df = model.correction_sweep(correction_values)
    sweep_df.to_csv(output_dir / "correction_sweep.csv", index=False, encoding="utf-8-sig")

    # 6) Графики
    make_plots(model, output_dir)


# ---------------------------------------------------------------
# Текстов отчет в конзолата
# ---------------------------------------------------------------

def print_report(model: OvertourismModel) -> None:
    """Отпечатва кратък текстов отчет в конзолата."""
    x_n = model.private_equilibrium()
    x_so = model.social_optimum()
    correction = model.optimal_total_correction()
    poa = model.price_of_anarchy()

    print("=" * 72)
    print("ЧИСЛЕНА РЕАЛИЗАЦИЯ НА МОДЕЛА ЗА СВРЪХТУРИЗЪМ")
    print("=" * 72)
    print(f"Модел: {model.label}")
    print(f"Единици: {model.units}")
    print()
    print("Параметри")
    print("-" * 72)
    print(f"T        = {model.T:.3f}")
    print(f"v_C      = {model.v_c:.3f}")
    print(f"v_P      = {model.v_p:.3f}")
    print(f"Delta_v  = {model.delta_v:.3f}")
    print(f"alpha_C  = {model.alpha_c:.3f}")
    print(f"alpha_P  = {model.alpha_p:.3f}")
    print(f"beta     = {model.beta:.3f}")
    print()
    print("Основни резултати")
    print("-" * 72)
    print(f"Частно равновесие x_N(0,0)        = {x_n:.3f}")
    print(f"Социален оптимум x_SO            = {x_so:.3f}")
    print(f"Оптимална обща корекция c*       = {correction:.3f} евро")
    print(f"Price of Anarchy                 = {poa:.4f}")
    print(f"Абсолютна загуба на благосъстояние = {model.welfare_loss():.3f}")
    print()

    scenarios = default_scenarios(model)
    frame = model.scenarios_to_frame(scenarios)
    display_cols = [
        "name",
        "tau",
        "subsidy",
        "capacity",
        "x_realized",
        "share_center",
        "welfare_index",
        "welfare_gain_pct",
    ]
    print("Сценарии")
    print("-" * 72)
    print(frame[display_cols].round(3).to_string(index=False))
    print("=" * 72)


# ---------------------------------------------------------------
# Основна функция
# ---------------------------------------------------------------

def main() -> None:
    """Стартира стандартния сценарен анализ за Венеция."""
    model = build_venice_model()
    print_report(model)
    output_dir = Path(__file__).resolve().parent / "outputs"
    save_results(model, output_dir)
    print(f"\nФайловете са записани в: {output_dir}")


if __name__ == "__main__":
    main()
