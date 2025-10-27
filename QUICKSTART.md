# 🚀 Quick Start Guide

Самый быстрый способ начать участие в VK RecSys Challenge LSVD.

## ⚡ 5-минутный старт

### 1. Установка

```bash
# Клонировать/скачать репозиторий
git clone <this-repo>
cd "AI VK"

# Установить зависимости
pip install -r requirements.txt
```

### 2. Baseline submission (1 команда!)

```bash
python run_full_pipeline.py --subsample up0.001_ip0.001 --use-baseline
```

Это:
- ✅ Скачает данные (~2-5 минут)
- ✅ Обучит baseline модель (< 1 минуты)
- ✅ Сгенерирует submission
- ✅ Проверит формат

**Результат**: `submissions/final_submission.parquet` готов к отправке!

### 3. Отправка на платформу

1. Перейдите на [ODS.AI Competition](https://ods.ai/competitions/vkrecsyschallengelsvd)
2. Войдите и нажмите "Участвовать"
3. Загрузите `submissions/final_submission.parquet`
4. Ждите результаты! 🎉

---

## 📊 Улучшенное решение (Ensemble)

Для лучшего качества используйте все модели:

```bash
python run_full_pipeline.py \
    --subsample up0.01_ip0.01 \
    --use-baseline \
    --use-content-based \
    --use-collaborative \
    --calculate-validation
```

**Время**: ~15-30 минут  
**Качество**: Значительно выше baseline

---

## 🎓 Альтернатива: Jupyter Notebook

Если предпочитаете интерактивный подход:

```bash
jupyter notebook quick_start.ipynb
```

Запустите все ячейки по порядку - получите baseline submission!

---

## 📁 Структура файлов после запуска

```
AI VK/
├── data/
│   └── raw/
│       └── VK-LSVD/          # Скачанные данные
├── submissions/
│   └── final_submission.parquet  # Готовый submission
├── models/                    # (опционально) Сохраненные модели
└── ...
```

---

## ❓ Что дальше?

### Оптимизация гиперпараметров

```bash
# Больше CF факторов
python train_and_submit.py --cf-factors 128

# Большая размерность эмбеддингов  
python train_and_submit.py --embedding-dim 64

# Больше итераций
python train_and_submit.py --cf-iterations 30
```

### Настройка весов ensemble

```bash
python train_and_submit.py \
    --use-baseline --use-content-based --use-collaborative \
    --ensemble-weights "0.1,0.3,0.6"
```

### Использование полного датасета

```bash
# Внимание: требует 32GB+ RAM, несколько часов
python run_full_pipeline.py --subsample whole
```

---

## 🔧 Troubleshooting

### "ModuleNotFoundError"
```bash
pip install -r requirements.txt
```

### "Out of memory"
Используйте меньший subsample:
```bash
python run_full_pipeline.py --subsample up0.001_ip0.001
```

### "No training files found"
Удалите `--skip-download` или запустите:
```bash
python download_data.py --subsample up0.01_ip0.01
```

### Validation failed
Проверьте submission:
```bash
python validate_submission.py submissions/final_submission.parquet
```

---

## 📚 Больше информации

- **Полная документация**: [README.md](README.md)
- **Описание решения**: [SOLUTION.md](SOLUTION.md)
- **FAQ**: [FAQ.md](FAQ.md)
- **Официальная страница**: [ODS.AI](https://ods.ai/competitions/vkrecsyschallengelsvd)

---

## 🏆 Советы для топа

1. ✅ Начните с baseline - проверьте что всё работает
2. ✅ Используйте ensemble всех трёх моделей
3. ✅ Оптимизируйте веса на validation set
4. ✅ Попробуйте разные гиперпараметры
5. ✅ Финальный submission делайте на большом subsample
6. ✅ Используйте все 5 дневных submissions мудро!

**Удачи в соревновании! 🚀**

