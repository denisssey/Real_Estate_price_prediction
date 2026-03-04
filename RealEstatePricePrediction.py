import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns

# путь к исходному файлу
path = "housing_train.xlsx"
df = pd.read_excel(path)

target_col = "Цена"

# делим на строки с известной и пропущенной ценой
df_train = df[df[target_col].notna()].copy()
df_missing = df[df[target_col].isna()].copy()

X_train = df_train.drop(columns=[target_col])
y_train = df_train[target_col]
X_missing = df_missing.drop(columns=[target_col])

def split_floor_col(df_in: pd.DataFrame) -> pd.DataFrame:
    df = df_in.copy()
    if "Этаж/Дом" in df.columns:
        floor = []
        total = []
        for val in df["Этаж/Дом"].astype(str):
            if "/" in val:
                f, t = val.split("/", 1)
                try:
                    floor.append(float(f))
                except ValueError:
                    floor.append(np.nan)
                try:
                    total.append(float(t))
                except ValueError:
                    total.append(np.nan)
            else:
                try:
                    floor.append(float(val))
                except ValueError:
                    floor.append(np.nan)
                total.append(np.nan)
        df["Этаж"] = floor
        df["Этажей_в_доме"] = total
        df = df.drop(columns=["Этаж/Дом"])
    return df

# обработка признака "Этаж/Дом"
X_train = split_floor_col(X_train)
X_missing = split_floor_col(X_missing)

# объединяем, чтобы one-hot кодирование было согласованным
X_all = pd.concat([X_train, X_missing], axis=0)

# one-hot для категориальных признаков
X_all_enc = pd.get_dummies(X_all, dummy_na=True)

# заполняем оставшиеся NaN медианами по числовым столбцам
medians = X_all_enc.median(numeric_only=True)
X_all_enc = X_all_enc.fillna(medians)

# возвращаемся к разбиению на train / missing
X_train_enc = X_all_enc.loc[X_train.index]
X_missing_enc = X_all_enc.loc[X_missing.index]

# Разделим обучающую выборку на train/validation для оценки качества
from sklearn.model_selection import train_test_split
X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
    X_train_enc, y_train, test_size=0.2, random_state=42
)

# модель градиентного бустинга
model = GradientBoostingRegressor(random_state=42)
model.fit(X_train_split, y_train_split)

# Предсказания на валидационной выборке
y_pred_val = model.predict(X_val_split)

# Оценка качества модели
mse = mean_squared_error(y_val_split, y_pred_val)
rmse = np.sqrt(mse)
r2 = r2_score(y_val_split, y_pred_val)

print(f"RMSE: {rmse:.2f}")
print(f"R²: {r2:.4f}")

# Построение графиков для оценки качества регрессии
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 1. График предсказаний vs фактические значения
axes[0, 0].scatter(y_val_split, y_pred_val, alpha=0.6)
axes[0, 0].plot([y_val_split.min(), y_val_split.max()], [y_val_split.min(), y_val_split.max()], 'r--', lw=2)
axes[0, 0].set_xlabel('Фактические значения')
axes[0, 0].set_ylabel('Предсказанные значения')
axes[0, 0].set_title('Предсказания vs Фактические значения')
axes[0, 0].grid(True, alpha=0.3)

# 2. Распределение ошибок
errors = y_pred_val - y_val_split
axes[0, 1].hist(errors, bins=30, alpha=0.7, color='blue', edgecolor='black')
axes[0, 1].axvline(x=0, color='red', linestyle='--')
axes[0, 1].set_xlabel('Ошибка предсказания')
axes[0, 1].set_ylabel('Частота')
axes[0, 1].set_title('Распределение ошибок')
axes[0, 1].grid(True, alpha=0.3)

# 3. Q-Q plot для проверки нормальности ошибок
from scipy import stats
stats.probplot(errors, dist="norm", plot=axes[1, 0])
axes[1, 0].set_title('Q-Q plot ошибок')

# 4. Важность признаков
feature_importance = pd.DataFrame({
    'feature': X_train_enc.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False).head(10)

axes[1, 1].barh(feature_importance['feature'], feature_importance['importance'])
axes[1, 1].set_xlabel('Важность')
axes[1, 1].set_title('Топ-10 важных признаков')
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Дополнительный график: Learning curve
from sklearn.model_selection import learning_curve

train_sizes, train_scores, test_scores = learning_curve(
    model, X_train_enc, y_train, cv=5,
    train_sizes=np.linspace(0.1, 1.0, 10),
    scoring='neg_mean_squared_error'
)

plt.figure(figsize=(10, 6))
plt.plot(train_sizes, -np.mean(train_scores, axis=1), 'o-', label='Обучающая')
plt.plot(train_sizes, -np.mean(test_scores, axis=1), 'o-', label='Валидационная')
plt.xlabel('Размер обучающей выборки')
plt.ylabel('MSE')
plt.title('Кривая обучения')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# предсказания для пропусков
pred_missing = model.predict(X_missing_enc)

# вариант 1 — сохранить только предсказания для пропусков
pred_df = pd.DataFrame({
    "row_index": X_missing.index,
    "predicted_Цена": pred_missing
})
pred_df.to_excel("housing_missing_price_predictions.xlsx", index=False)

# вариант 2 — сразу подставить предсказания в исходный датафрейм
df.loc[df[target_col].isna(), target_col] = pred_missing
df.to_excel("housing_with_predicted_prices.xlsx", index=False)

print("Графики построены и файлы сохранены!")