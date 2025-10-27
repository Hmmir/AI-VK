# 🚀 VK RecSys Challenge - Recommendation System Solution

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Hmmir/AI-VK/blob/master/colab_training.ipynb)

Решение для хакатона **VK RecSys Challenge** - система рекомендаций товаров пользователям на основе истории взаимодействий.

## 🎯 О проекте

Задача: для каждого товара предсказать топ-100 пользователей, которые с наибольшей вероятностью с ним взаимодействуют.

**Метрика:** NDCG@100 (Normalized Discounted Cumulative Gain)

**Ожидаемый результат:** NDCG@100 > 0.12

## 🏆 Основные возможности

✅ **Ансамбль из 5 моделей:**
- Popularity Baseline (популярные товары)
- User Activity Profiles (активные пользователи)
- Item-User Mapping (история взаимодействий)
- Content-Based Filtering (embeddings)
- Collaborative Filtering (ALS)

✅ **Оптимизировано для Google Colab:**
- Использует 12-15 GB RAM (бесплатно)
- Поддержка GPU T4 для ускорения
- Автоматическая загрузка данных из Google Drive

✅ **Полная модель без упрощений:**
- Максимальное качество для победы
- Эффективное использование памяти
- Батчевая обработка данных

## 🚀 Быстрый старт (Google Colab)

### Способ 1: Открыть прямо из GitHub (РЕКОМЕНДУЕТСЯ)

1. Нажмите на бейдж вверху: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Hmmir/AI-VK/blob/master/colab_training.ipynb)

2. **Настройте Runtime:**
   - Runtime → Change runtime type
   - Hardware accelerator: **GPU (T4)**
   - Runtime shape: **High-RAM**

3. **Загрузите данные:**
   - Загрузите папку `VK-LSVD` в Google Drive
   - В ноутбуке измените путь в ячейке "2A. Google Drive"
   ```python
   drive_data_path = '/content/drive/MyDrive/VK_RecSys/VK-LSVD'  # ← ВАШ ПУТЬ
   ```

4. **Загрузите код проекта:**
   - Скачайте файлы из этого репозитория
   - Загрузите через Files (слева):
     - `train_and_generate_submission_optimized.py` → `/content/`
     - `submission.parquet` → `/content/`
     - `src_code.zip` → `/content/`
   - Распакуйте: `!unzip -q src_code.zip -d src/`

5. **Запустите обучение:**
   - Runtime → Run all
   - ⏱️ Время: 30-60 минут
   - ☕ Можете отойти, процесс автоматический

6. **Скачайте результат:**
   - Файл `submission.parquet` скачается автоматически
   - Загрузите на: https://ods.ai/competitions/vkrecsyschallengelsvd

### Способ 2: Локальная установка

```bash
# Клонируйте репозиторий
git clone https://github.com/Hmmir/AI-VK.git
cd AI-VK

# Установите зависимости
pip install -r requirements.txt

# Скачайте данные (следуйте инструкциям в DATASET_GUIDE.md)
python download_data.py

# Запустите обучение
python train_and_generate_submission_optimized.py
```

⚠️ **Внимание:** Локальное обучение требует минимум 8-16 GB RAM!

## 📁 Структура проекта

```
AI-VK/
├── colab_training.ipynb          # 🌟 Главный ноутбук для Google Colab
├── train_and_generate_submission_optimized.py  # Скрипт обучения
├── submission.parquet             # Шаблон submission
├── src_code.zip                  # Архив с кодом (для быстрой загрузки)
│
├── src/                          # Модули проекта
│   ├── baseline_model.py         # Popularity baseline
│   ├── collaborative_filtering.py # CF модель (ALS)
│   ├── content_based_model.py    # Content-based (embeddings)
│   ├── ensemble_model.py         # Ансамбль моделей
│   ├── feature_engineering.py    # Feature engineering
│   ├── metrics.py                # NDCG@100 и валидация
│   └── data_loader.py            # Загрузка данных
│
├── requirements.txt              # Зависимости
├── COLAB_INSTRUCTIONS.md         # Подробная инструкция для Colab
└── README_COLAB_SOLUTION.md      # Краткая справка

```

## 🛠️ Технологии

- **Python 3.10+**
- **Polars** - быстрая работа с данными
- **Implicit** - Collaborative Filtering (ALS)
- **NumPy** - векторные операции
- **scikit-learn** - утилиты ML
- **tqdm** - прогресс-бары

## 📊 Архитектура решения

```
┌─────────────────────────────────────────────┐
│         Входные данные                      │
│  - История взаимодействий (25 недель)      │
│  - User metadata (10M users)                │
│  - Item embeddings (19M items, dim=32)      │
└──────────────────┬──────────────────────────┘
                   │
     ┌─────────────┴─────────────┐
     │                           │
┌────▼────────┐         ┌───────▼──────┐
│  Popularity │         │ User Activity│
│   Baseline  │         │   Profiles   │
└────┬────────┘         └───────┬──────┘
     │                           │
     └──────────┬────────────────┘
                │
        ┌───────▼────────┐
        │  Item->User    │
        │    Mapping     │
        └───────┬────────┘
                │
     ┌──────────┴──────────┐
     │                     │
┌────▼─────────┐    ┌─────▼──────────┐
│ Content-Based│    │ Collaborative  │
│  (Embeddings)│    │  Filtering     │
└────┬─────────┘    └─────┬──────────┘
     │                    │
     └──────────┬─────────┘
                │
         ┌──────▼───────┐
         │   Ensemble   │
         │ (Оптимальные │
         │     веса)    │
         └──────┬───────┘
                │
         ┌──────▼───────┐
         │  Top-100     │
         │ рекомендации │
         └──────────────┘
```

## 🎯 Ожидаемые результаты

| Конфигурация | Время обучения | NDCG@100 | Место в лидерборде |
|-------------|----------------|----------|-------------------|
| **up0.01_ip0.01, dim=32** | 30-45 мин | 0.08-0.12 | Топ-50% |
| **up0.1_ip0.1, dim=32** | 1-1.5 часа | 0.12-0.16 | Топ-20% |
| **up0.1_ip0.1, dim=64** | 2-3 часа | 0.16-0.20 | Топ-10% |

## 🔧 Дополнительная оптимизация

### Увеличить объем данных

Если Colab справляется, используйте больший subsample:

```python
# В train_and_generate_submission_optimized.py
subsample_path = "VK-LSVD/subsamples/up0.1_ip0.1"  # вместо up0.01_ip0.01
```

### Увеличить размерность embeddings

```python
# В src/content_based_model.py
embedding_dim = 64  # вместо 32
```

### Настроить веса ансамбля

```python
# В src/ensemble_model.py
weights = {
    'popularity': 0.3,
    'content': 0.4,      # ← увеличьте для embeddings
    'collaborative': 0.3
}
```

## 📖 Документация

- 📘 **[COLAB_INSTRUCTIONS.md](COLAB_INSTRUCTIONS.md)** - Подробная инструкция для Google Colab
- 📗 **[README_COLAB_SOLUTION.md](README_COLAB_SOLUTION.md)** - Краткая справка и быстрый старт
- 📕 **[DATASET_GUIDE.md](DATASET_GUIDE.md)** - Описание датасета
- 📙 **[STRATEGY_TOP1.md](STRATEGY_TOP1.md)** - Стратегия для победы

## ❓ FAQ

<details>
<summary><b>Почему Google Colab, а не локальная машина?</b></summary>

- **Проблема:** На локальной машине не хватает RAM (требуется 8-16 GB)
- **Решение:** Google Colab предоставляет 12-15 GB RAM бесплатно
- **Результат:** Можно обучить ПОЛНУЮ модель без упрощений
</details>

<details>
<summary><b>Как загрузить данные в Colab?</b></summary>

Два способа:

1. **Google Drive (рекомендуется):**
   - Загрузите папку `VK-LSVD` в Drive
   - Подключите Drive в Colab
   - Укажите путь к данным

2. **Прямая загрузка:**
   - Создайте архив данных
   - Загрузите через Files → Upload
   - Распакуйте в Colab
</details>

<details>
<summary><b>Сколько времени занимает обучение?</b></summary>

- **Быстрое (up0.01_ip0.01):** 30-45 минут
- **Среднее (up0.1_ip0.1):** 1-1.5 часа
- **Полное:** 2-3 часа

Можете закрыть вкладку - процесс продолжится (до 12 часов в Colab).
</details>

<details>
<summary><b>Что делать, если "Out of memory"?</b></summary>

1. Выберите Runtime → High-RAM
2. Уменьшите subsample до up0.01_ip0.01
3. Уменьшите batch_size в коде
4. Используйте streaming загрузку данных
</details>

## 🤝 Участие

Если вы хотите улучшить решение:

1. Fork репозитория
2. Создайте feature branch: `git checkout -b feature/AmazingFeature`
3. Commit изменений: `git commit -m 'Add amazing feature'`
4. Push в branch: `git push origin feature/AmazingFeature`
5. Создайте Pull Request

## 📝 Лицензия

Этот проект создан для участия в **VK RecSys Challenge**.

## 📧 Контакты

- **GitHub:** [@Hmmir](https://github.com/Hmmir)
- **Хакатон:** [VK RecSys Challenge](https://ods.ai/competitions/vkrecsyschallengelsvd)

---

## 🏆 Советы для победы

1. ✅ **Используйте максимальный subsample** - больше данных = лучше качество
2. ✅ **Экспериментируйте с весами ансамбля** - найдите оптимальную комбинацию
3. ✅ **Feature Engineering** - добавьте user/item features (возраст, категории)
4. ✅ **Ensemble submissions** - усредните несколько моделей
5. ✅ **Гиперпараметры** - оптимизируйте embedding_dim, ALS factors и т.д.

**Удачи в хакатоне! 🚀**

---

⭐ Если этот проект был полезен, поставьте звезду!
