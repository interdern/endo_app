import tkinter as tk
from tkinter import messagebox
import numpy as np
import joblib
import sys
import os

# Определяем базовую папку для данных
if getattr(sys, 'frozen', False):
    # Если запущено как .exe, пробуем получить путь к распакованным данным
    try:
        base_dir = sys._MEIPASS  # папка, куда PyInstaller распаковывает --add-data
    except AttributeError:
        base_dir = os.path.dirname(sys.executable)
else:
    base_dir = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(base_dir, 'endothelium_model.pkl')
scaler_path = os.path.join(base_dir, 'scaler.pkl')
mapping_path = os.path.join(base_dir, 'label_mapping.pkl')

try:
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    label_mapping = joblib.load(mapping_path)
    inv_mapping = {v: k for k, v in label_mapping.items()}
except Exception as e:
    root = tk.Tk()
    root.withdraw()
    messagebox.showerror("Ошибка", f"Не удалось загрузить модель.\nПроверьте наличие файлов:\n{model_path}\n\nОшибка: {e}")
    sys.exit(1)

def predict():
    try:
        ecd = float(entry_ecd.get())
        cv = float(entry_cv.get())
        hex_val = float(entry_hex.get())
        age = float(entry_age.get())
    except ValueError:
        messagebox.showerror("Ошибка", "Введите корректные числовые значения")
        return

    input_data = np.array([[ecd, cv, hex_val, age]])
    input_scaled = scaler.transform(input_data)
    proba = model.predict_proba(input_scaled)[0]
    pred_class = np.argmax(proba)
    pred_label = inv_mapping[pred_class]

    result_text = f"Диагноз: {pred_label}\n\nВероятности:\n"
    for label, prob in zip(inv_mapping.values(), proba):
        result_text += f"{label}: {prob*100:.1f}%\n"

    label_result.config(text=result_text)

# --- GUI ---
root = tk.Tk()
root.title("Диагностика эндотелия роговицы")
root.geometry("420x450")

tk.Label(root, text="ECD (клеток/мм²)", font=("Arial", 10)).pack(pady=2)
entry_ecd = tk.Entry(root, width=20)
entry_ecd.pack(pady=2)
entry_ecd.insert(0, "2500")

tk.Label(root, text="CV (%)", font=("Arial", 10)).pack(pady=2)
entry_cv = tk.Entry(root, width=20)
entry_cv.pack(pady=2)
entry_cv.insert(0, "30.0")

tk.Label(root, text="HEX (%)", font=("Arial", 10)).pack(pady=2)
entry_hex = tk.Entry(root, width=20)
entry_hex.pack(pady=2)
entry_hex.insert(0, "55.0")

tk.Label(root, text="Возраст (лет)", font=("Arial", 10)).pack(pady=2)
entry_age = tk.Entry(root, width=20)
entry_age.pack(pady=2)
entry_age.insert(0, "50")

btn = tk.Button(root, text="Прогноз", command=predict, bg="#4CAF50", fg="white", width=15)
btn.pack(pady=15)

label_result = tk.Label(root, text="", justify=tk.LEFT, font=("Arial", 10), wraplength=350)
label_result.pack(pady=10)

root.mainloop()