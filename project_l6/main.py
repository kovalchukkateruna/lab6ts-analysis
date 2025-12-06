import pandas as pd
import os
from smoothing import exp_smoothing, plot_results
from utils import rmse, mape

# ===== Абсолютний шлях =====
BASE_DIR = r"D:\Desktop\project_l6"
DATA_PATH = os.path.join(BASE_DIR, "data", "Oschadbank_USD_EUR_PLN.xlsx")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")

os.makedirs(PLOTS_DIR, exist_ok=True)

# ===== 1. Завантаження даних =====
df = pd.read_excel(DATA_PATH)
df.columns = df.columns.str.strip()  # ВИДАЛЯЄМО ЗАЙВІ ПРОБІЛИ

print("Колонки знайдені у файлі:")
print(df.columns.tolist())

# ===== 2. Автоматичний пошук колонок =====
def find_column(df, keyword):
    for col in df.columns:
        if keyword.lower() in col.lower():   # нечутливість до регістру
            return col
    raise ValueError(f"Колонка з '{keyword}' не знайдена!")

usd_col = find_column(df, "USD")
eur_col = find_column(df, "EUR")
pln_col = find_column(df, "PLN")

print("\nВизначені колонки:")
print("USD:", usd_col)
print("EUR:", eur_col)
print("PLN:", pln_col)

series = df[usd_col].dropna().values

# ===== 3. Експоненціальне згладжування =====
model, forecast = exp_smoothing(series, horizon=30)

# ===== 4. KPI =====
real_last = series[-30:]
pred_last = model.fittedvalues[-30:]

print("\n=== KPI ===")
print("RMSE:", rmse(real_last, pred_last))
print("MAPE:", mape(real_last, pred_last))

# ===== 5. Графік =====
plot_results(
    series,
    model,
    forecast,
    save_path=os.path.join(PLOTS_DIR, "smoothing_forecast.png")
)
