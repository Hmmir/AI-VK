# 📊 VK-LSVD Dataset - Полное руководство

## Обзор датасета

**VK-LSVD** - крупнейший открытый промышленный датасет коротких видео:

- **40B+ взаимодействий** (40,774,024,903)
- **10M пользователей** (10,000,000)
- **20M видео** (19,627,601)
- **6 месяцев** непрерывных данных
- **Density**: 0.0208%

---

## 🗂️ Структура данных

### 1. Interactions (главные данные)

**Путь**: `interactions/train/week_XX.parquet` (weeks 0-24)

```python
Fields:
- user_id (uint32): ID пользователя
- item_id (uint32): ID видео
- place (uint8): Место (feed/search/group) - 24 категории
- platform (uint8): Платформа (Android/Web/TV) - 11 категорий
- agent (uint8): Клиент (browser/app) - 29 категорий
- timespent (uint8): Время просмотра (0-255 секунд)
- like (bool): Лайк
- dislike (bool): Дизлайк
- share (bool): Поделиться
- bookmark (bool): В закладки
- click_on_author (bool): Клик на автора
- open_comments (bool): Открыл комментарии
```

**Важно**:
- **45.6B rows** в train
- **2.23B rows** в validation (week 25)
- Global Temporal Split (GTS) - train → validation → test

### 2. Users Metadata

**Путь**: `metadata/users_metadata.parquet`

```python
Fields:
- user_id (uint32)
- age (uint8): 18-70 лет
- gender (uint8)
- geo (uint8): Локация - 80 регионов
- train_interactions_rank (uint32): Популярность (меньше = активнее)
```

**10M users** с демографией

### 3. Items Metadata

**Путь**: `metadata/items_metadata.parquet`

```python
Fields:
- item_id (uint32)
- author_id (uint32): ID автора
- duration (uint8): Длительность видео (секунды)
- train_interactions_rank (uint32): Популярность (меньше = популярнее)
```

**20M items** с метаданными

### 4. Item Embeddings

**Путь**: `metadata/item_embeddings.npz`

```python
Fields:
- item_id (uint32)
- embedding (float16[64]): Контентный эмбеддинг
```

**Особенности**:
- Обучены **только на контенте** (видео/аудио/описание)
- **НЕТ collaborative signal**
- Размерность **1-64** (можно выбирать)
- Упорядочены: первые N компонент ≈ cosine similarity

---

## 📥 Как загрузить данные

### Вариант 1: Полный датасет (whole)

```python
from huggingface_hub import hf_hub_download

# Train data (weeks 0-24)
for week in range(25):
    hf_hub_download(
        repo_id='deepvk/VK-LSVD',
        repo_type='dataset',
        filename=f'interactions/train/week_{week:02d}.parquet',
        local_dir='data/raw/VK-LSVD'
    )

# Validation (week 25)
hf_hub_download(
    repo_id='deepvk/VK-LSVD',
    repo_type='dataset',
    filename='interactions/validation/week_25.parquet',
    local_dir='data/raw/VK-LSVD'
)
```

### Вариант 2: Subsample

```python
subsample = 'up0.01_ip0.01'  # 100K users, 196K items

# Train
for week in range(25):
    hf_hub_download(
        repo_id='deepvk/VK-LSVD',
        repo_type='dataset',
        filename=f'subsamples/{subsample}/train/week_{week:02d}.parquet',
        local_dir='data/raw/VK-LSVD'
    )

# Validation
hf_hub_download(
    repo_id='deepvk/VK-LSVD',
    repo_type='dataset',
    filename=f'subsamples/{subsample}/validation/week_25.parquet',
    local_dir='data/raw/VK-LSVD'
)
```

### Вариант 3: Metadata и Embeddings

```python
# Users metadata
hf_hub_download(
    repo_id='deepvk/VK-LSVD',
    repo_type='dataset',
    filename='metadata/users_metadata.parquet',
    local_dir='data/raw/VK-LSVD'
)

# Items metadata
hf_hub_download(
    repo_id='deepvk/VK-LSVD',
    repo_type='dataset',
    filename='metadata/items_metadata.parquet',
    local_dir='data/raw/VK-LSVD'
)

# Embeddings
hf_hub_download(
    repo_id='deepvk/VK-LSVD',
    repo_type='dataset',
    filename='metadata/item_embeddings.npz',
    local_dir='data/raw/VK-LSVD'
)
```

---

## 🎯 Subsamples (готовые нарезки)

| Subsample | Users | Items | Interactions | Density | Use Case |
|-----------|-------|-------|--------------|---------|----------|
| `up0.001_ip0.001` | 10K | 19.6K | 48M | 24.44% | **Быстрые тесты** |
| `ur0.01_ip0.01` | 90K | 125K | 4M | 0.04% | Эксперименты |
| `up0.01_ip0.01` | 100K | 196K | 1.4B | 7.22% | **Submission** |
| `ur0.1` | 1M | 18.7M | 4B | 0.02% | Большой тест |
| `whole` | 10M | 19.6M | 40B+ | 0.02% | **TOP-1** |

**Рекомендации**:
- Разработка: `up0.001_ip0.001`
- Тестирование: `up0.01_ip0.01`
- **Финальный submission**: `whole`

---

## 📊 Статистика реакций

```python
Total watch time: 858B секунд (27,200 лет!)

Реакции:
- Likes:           1,171,423,458 (2.87%)
- Dislikes:           11,860,138 (0.03%)
- Shares:            262,734,328 (0.64%)
- Bookmarks:          40,124,463 (0.10%)
- Click on author:    84,632,666 (0.21%)
- Open comments:     481,251,593 (1.18%)
```

---

## 🔬 Важные features для моделей

### Сильные сигналы (high correlation)

1. **timespent** ⭐⭐⭐⭐⭐
   - Сколько секунд смотрел
   - Completion rate = timespent / duration
   - Главный implicit signal

2. **share** ⭐⭐⭐⭐⭐
   - Самая сильная реакция
   - Weight: 2.0

3. **bookmark** ⭐⭐⭐⭐
   - Высокая заинтересованность
   - Weight: 1.5

4. **like** ⭐⭐⭐
   - Стандартная позитивная реакция
   - Weight: 1.0

5. **click_on_author** ⭐⭐⭐
   - Интерес к контенту автора
   - Weight: 0.8

6. **open_comments** ⭐⭐
   - Engagement signal
   - Weight: 0.5

### Контекстные features

7. **place** (24 категории)
   - feed vs search vs group
   - Разные паттерны поведения

8. **platform** (11 категорий)
   - Android vs iOS vs Web
   - Разные демографии

9. **agent** (29 категорий)
   - Браузер vs приложение
   - Технический контекст

### Demographic features

10. **age** (18-70)
    - Возрастные предпочтения

11. **gender**
    - Гендерные паттерны

12. **geo** (80 регионов)
    - Региональные тренды

---

## 💡 Как использовать features

### Взвешенная реакция

```python
def calculate_reaction_weight(row):
    weight = 0.0
    
    if row['share']:
        weight += 2.0
    if row['bookmark']:
        weight += 1.5
    if row['like']:
        weight += 1.0
    if row['click_on_author']:
        weight += 0.8
    if row['open_comments']:
        weight += 0.5
    if row['dislike']:
        weight -= 0.5
    
    # Implicit signal
    if weight == 0:
        # Используем timespent
        completion = row['timespent'] / (row['duration'] + 1e-8)
        weight = min(completion, 1.0)
    
    return weight
```

### Позитивные vs негативные взаимодействия

```python
# Positive reactions для метрики NDCG
positive_reactions = {
    'like', 'share', 'bookmark', 
    'open_comments', 'click_on_author'
}

# Фильтр позитивных
positive = interactions.filter(
    (pl.col('like')) |
    (pl.col('share')) |
    (pl.col('bookmark')) |
    (pl.col('open_comments')) |
    (pl.col('click_on_author')) |
    (pl.col('timespent') > threshold)  # High engagement
)
```

---

## ⏰ Temporal Split

**ВАЖНО для валидации!**

```
Weeks 0-24:  TRAIN    (45.6B interactions)
Week 25:     VALIDATION (2.23B interactions)
Week 26+:    TEST      (скрыт для соревнования)
```

**Стратегия валидации**:

```python
# Правильно (temporal)
train_weeks = list(range(24))      # 0-23
val_week = 24                      # 24
test_week = 25                     # 25 (на платформе)

# Неправильно (random split)
# НЕ ИСПОЛЬЗУЙТЕ random split!
# Это приведет к data leakage
```

---

## 🎯 Best Practices

### 1. Загрузка данных

```python
# Streaming для экономии памяти
train = pl.concat([
    pl.scan_parquet(f) for f in train_files
]).collect(streaming=True)

# НЕ загружайте все в RAM сразу!
```

### 2. Feature Engineering

```python
# Используйте ВСЕ доступные features
features = {
    'user': ['age', 'gender', 'geo', 'train_interactions_rank'],
    'item': ['duration', 'author_id', 'train_interactions_rank'],
    'interaction': ['place', 'platform', 'agent', 'timespent'],
    'reactions': ['like', 'share', 'bookmark', 'click_on_author', 'open_comments'],
    'embeddings': item_embeddings[:, :64]
}
```

### 3. Validation

```python
# Time-based validation
train = interactions.filter(pl.col('week') < 24)
val = interactions.filter(pl.col('week') == 24)

# Оценка на validation
ndcg_val = evaluate(model, val)
```

### 4. Embeddings

```python
# Выбор размерности
embedding_dims = {
    'fast': 16,      # Быстро, меньше памяти
    'balanced': 32,  # Баланс
    'quality': 64    # Максимальное качество
}

# Для TOP-1 используйте 64!
embeddings = embeddings[:, :64]
```

---

## 📈 Ожидаемые метрики

| Data Size | NDCG@100 (Baseline) | NDCG@100 (Ensemble) |
|-----------|---------------------|---------------------|
| up0.001_ip0.001 | 0.01-0.02 | 0.05-0.08 |
| up0.01_ip0.01 | 0.01-0.02 | 0.08-0.12 |
| whole | 0.02-0.03 | 0.12-0.15+ |

---

## 🔗 Полезные ссылки

- **HuggingFace**: https://huggingface.co/datasets/deepvk/VK-LSVD
- **Соревнование**: https://ods.ai/competitions/vkrecsyschallengelsvd
- **Размер**: 435 GB (полный датасет)

---

## 💾 Требования к диску

| Subsample | Download Size | RAM |
|-----------|--------------|-----|
| up0.001_ip0.001 | ~500 MB | 4 GB |
| up0.01_ip0.01 | ~10 GB | 16 GB |
| whole | 435 GB | 64 GB+ |

---

**Готовы начать? Смотрите `TOP1_README.md` для полного решения!** 🚀

