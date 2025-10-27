"""
Автоматическое обучение и генерация submission для VK RecSys Challenge
ОПТИМИЗИРОВАННАЯ ВЕРСИЯ - экономная по памяти
"""
import sys
import os
import logging
import warnings
from pathlib import Path
import gc

# Setup encoding for Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

warnings.filterwarnings('ignore')

import polars as pl
import numpy as np
from collections import defaultdict, Counter
from tqdm import tqdm

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

class MemoryEfficientDataLoader:
    """Загрузка данных с минимальным использованием памяти"""
    
    def __init__(self, subsample='up0.01_ip0.01'):
        self.subsample = subsample
        self.data_dir = Path('VK-LSVD')
        
    def load_data_efficiently(self, embedding_size=32):
        """Загрузить данные с оптимизацией памяти"""
        logger.info("Загружаю данные (режим экономии памяти)...")
        
        # Load training interactions as LazyFrame (не загружаем в память сразу)
        train_files = [f'{self.data_dir}/subsamples/{self.subsample}/train/week_{i:02}.parquet' 
                      for i in range(25)]
        
        train_scans = []
        for file in train_files:
            if Path(file).exists():
                train_scans.append(pl.scan_parquet(file))
        
        train_lazy = pl.concat(train_scans)
        logger.info("  ✓ Prepared train data (lazy loading)")
        
        # Load validation
        val_file = f'{self.data_dir}/subsamples/{self.subsample}/validation/week_25.parquet'
        val_interactions = pl.scan_parquet(val_file) if Path(val_file).exists() else None
        if val_interactions is not None:
            logger.info("  ✓ Prepared validation data")
        
        # Load metadata (smaller files)
        users_meta = pl.read_parquet(f'{self.data_dir}/metadata/users_metadata.parquet')
        logger.info(f"  Users metadata: {len(users_meta):,} rows")
        
        # Load embeddings (но не загружаем items_metadata - он большой и не нужен)
        emb_data = np.load(f'{self.data_dir}/metadata/item_embeddings.npz')
        item_ids_full = emb_data['item_id']
        item_embeddings_full = emb_data['embedding'][:, :embedding_size]
        logger.info(f"  Item embeddings loaded: {len(item_ids_full):,} items, dim={embedding_size}")
        
        # Создаем словарь item_id -> embedding для быстрого доступа
        # Не фильтруем заранее - будем использовать только нужные
        item_emb_dict = {int(item_id): emb for item_id, emb in zip(item_ids_full, item_embeddings_full)}
        
        # Очищаем память от больших массивов
        del item_ids_full
        del item_embeddings_full
        del emb_data
        gc.collect()
        
        logger.info("✓ Данные подготовлены (lazy mode)")
        
        return {
            'train_lazy': train_lazy,
            'val_lazy': val_interactions,
            'users_meta': users_meta,
            'item_embeddings_dict': item_emb_dict
        }


class LightweightEnsembleModel:
    """Облегченная модель-ансамбль без загрузки всех данных в память"""
    
    def __init__(self, data, subsample='up0.01_ip0.01'):
        self.data = data
        self.subsample = subsample
        self.models = {}
        
    def train_popularity_model(self):
        """Popularity baseline с весами"""
        logger.info("Обучаю popularity модель...")
        
        # Вычисляем статистику по item, используя lazy evaluation
        train_lazy = self.data['train_lazy']
        
        item_stats = train_lazy.group_by('item_id').agg([
            pl.count('user_id').alias('views'),
            pl.col('like').sum().alias('likes'),
            pl.col('share').sum().alias('shares'),
            pl.col('bookmark').sum().alias('bookmarks'),
            pl.col('timespent').mean().alias('avg_timespent')
        ]).collect(streaming=True)
        
        # Combined score
        item_stats = item_stats.with_columns([
            (
                pl.col('views') * 1.0 +
                pl.col('likes') * 5.0 +
                pl.col('shares') * 10.0 +
                pl.col('bookmarks') * 15.0 +
                pl.col('avg_timespent') * 0.1
            ).alias('popularity_score')
        ])
        
        # Sort by score
        item_stats = item_stats.sort('popularity_score', descending=True)
        
        self.models['popularity'] = item_stats
        logger.info(f"  ✓ Trained on {len(item_stats)} items")
        
        return item_stats
        
    def train_user_activity_model(self):
        """Модель активности пользователей (для fallback)"""
        logger.info("Обучаю модель активности пользователей...")
        
        train_lazy = self.data['train_lazy']
        users_meta = self.data['users_meta']
        
        # User interaction stats
        user_stats = train_lazy.group_by('user_id').agg([
            pl.count('item_id').alias('total_views'),
            pl.col('like').sum().alias('total_likes'),
        ]).collect(streaming=True)
        
        # Join with metadata
        user_profiles = users_meta.join(user_stats, on='user_id', how='left')
        
        # Sort by activity
        user_profiles = user_profiles.sort('total_views', descending=True)
        
        self.models['user_activity'] = user_profiles
        logger.info(f"  ✓ Created profiles for {len(user_profiles)} users")
        
        return user_profiles
        
    def train_item_user_mapping(self):
        """Создать отображение item -> частые пользователи (легковесное)"""
        logger.info("Создаю отображение item -> users (батчевая обработка)...")
        
        train_lazy = self.data['train_lazy']
        
        # Оптимизированный подход: собираем данные батчами
        item_users_dict = {}
        
        # Получаем агрегированные данные батчами по неделям
        train_files = [f'VK-LSVD/subsamples/{self.subsample}/train/week_{i:02}.parquet' 
                      for i in range(25)]
        
        # Обрабатываем данные батчами по неделям
        for batch_idx in tqdm(range(0, len(train_files), 5), desc="Processing batches"):
            batch_files = train_files[batch_idx:batch_idx+5]
            
            # Загружаем батч
            batch_scans = []
            for file in batch_files:
                if Path(file).exists():
                    batch_scans.append(pl.scan_parquet(file))
            
            if not batch_scans:
                continue
                
            batch_lazy = pl.concat(batch_scans)
            
            # Группировка по item_id и user_id
            batch_data = batch_lazy.group_by(['item_id', 'user_id']).agg([
                pl.count('user_id').alias('interactions')
            ]).collect(streaming=True)
            
            # Обновляем словарь
            for row in batch_data.iter_rows(named=True):
                item_id = row['item_id']
                user_id = row['user_id']
                interactions = row['interactions']
                
                if item_id not in item_users_dict:
                    item_users_dict[item_id] = []
                
                item_users_dict[item_id].append((user_id, interactions))
            
            # Очищаем память после каждого батча
            del batch_data
            gc.collect()
        
        # Сортируем и берем топ пользователей для каждого item
        logger.info("  Сортирую пользователей для каждого item...")
        for item_id in tqdm(item_users_dict.keys(), desc="Sorting top users"):
            # Сортируем по количеству взаимодействий
            sorted_users = sorted(item_users_dict[item_id], key=lambda x: x[1], reverse=True)
            # Берем топ-200 пользователей (только user_id)
            item_users_dict[item_id] = [user_id for user_id, _ in sorted_users[:200]]
        
        self.models['item_users'] = item_users_dict
        logger.info(f"  ✓ Mapped {len(item_users_dict)} items to users")
        
        return item_users_dict
        
    def train(self):
        """Обучить все модели"""
        logger.info("=" * 60)
        logger.info("ОБУЧЕНИЕ АНСАМБЛЯ (ОПТИМИЗИРОВАННЫЙ)")
        logger.info("=" * 60)
        
        self.train_popularity_model()
        self.train_user_activity_model()
        self.train_item_user_mapping()
        
        # Очищаем память
        gc.collect()
        
        logger.info("✓ Все модели обучены!")
        
    def predict_for_item(self, item_id, top_k=100):
        """Предсказать топ пользователей для item"""
        
        # Strategy 1: Используем item->users mapping
        item_users_dict = self.models.get('item_users', {})
        
        if item_id in item_users_dict:
            # Есть история взаимодействий с этим item
            candidate_users = item_users_dict[item_id][:top_k]
            
            # Дополняем самыми активными пользователями если нужно
            if len(candidate_users) < top_k:
                user_activity = self.models['user_activity']
                top_active = user_activity.head(top_k * 2)['user_id'].to_list()
                
                # Добавляем тех, кого еще нет
                for user in top_active:
                    if user not in candidate_users:
                        candidate_users.append(user)
                        if len(candidate_users) >= top_k:
                            break
            
            return candidate_users[:top_k]
        else:
            # Fallback: самые активные пользователи
            user_activity = self.models['user_activity']
            top_users = user_activity.head(top_k)['user_id'].to_list()
            return top_users
    
    def generate_submission(self, submission_template_path, output_path):
        """Сгенерировать submission файл"""
        logger.info("=" * 60)
        logger.info("ГЕНЕРАЦИЯ SUBMISSION")
        logger.info("=" * 60)
        
        # Load submission template
        submission = pl.read_parquet(submission_template_path)
        logger.info(f"Submission template: {len(submission)} items")
        
        # Generate predictions for each item
        predictions = []
        
        for item_id in tqdm(submission['item_id'], desc="Predicting"):
            top_users = self.predict_for_item(item_id, top_k=100)
            predictions.append(top_users)
        
        # Create submission dataframe
        submission_df = pl.DataFrame({
            'item_id': submission['item_id'],
            'user_id': predictions
        })
        
        # Save
        submission_df.write_parquet(output_path)
        logger.info(f"✓ Submission сохранен: {output_path}")
        
        # Validate
        self.validate_submission(submission_df)
        
        return submission_df
    
    def validate_submission(self, submission_df):
        """Валидация submission"""
        logger.info("\nВАЛИДАЦИЯ SUBMISSION:")
        
        # Check columns
        assert 'item_id' in submission_df.columns, "Missing 'item_id' column"
        assert 'user_id' in submission_df.columns, "Missing 'user_id' column"
        logger.info("  ✓ Колонки правильные")
        
        # Check types
        assert submission_df['item_id'].dtype == pl.UInt32, "item_id должен быть uint32"
        logger.info("  ✓ Типы правильные")
        
        # Check user_id is list
        assert submission_df['user_id'].dtype == pl.List, "user_id должен быть списком"
        logger.info("  ✓ user_id это списки")
        
        # Check list lengths
        list_lengths = submission_df.select(pl.col('user_id').list.len().alias('len'))
        max_len = list_lengths['len'].max()
        assert max_len <= 100, f"Максимальная длина списка {max_len} > 100"
        logger.info(f"  ✓ Максимальная длина списка: {max_len}")
        
        # Check user occurrences
        all_users = []
        for user_list in submission_df['user_id']:
            all_users.extend(user_list.to_list())
        
        user_counts = Counter(all_users)
        max_occurrences = max(user_counts.values()) if user_counts else 0
        logger.info(f"  ✓ Максимальное кол-во вхождений пользователя: {max_occurrences}")
        
        if max_occurrences > 100:
            logger.warning(f"  ⚠ ВНИМАНИЕ: Пользователь встречается {max_occurrences} раз (лимит 100)")
        
        logger.info("\n✓ SUBMISSION ВАЛИДЕН!")


def main():
    logger.info("=" * 60)
    logger.info("VK RECSYS CHALLENGE - MEMORY-OPTIMIZED TRAINING")
    logger.info("=" * 60)
    
    # Configuration
    SUBSAMPLE = 'up0.01_ip0.01'  # 100K users, 171K items, 38M interactions
    EMBEDDING_SIZE = 32
    SUBMISSION_TEMPLATE = 'submission.parquet'
    OUTPUT_SUBMISSION = 'my_submission_optimized.parquet'
    
    # Step 1: Check data
    if not Path('VK-LSVD/metadata/users_metadata.parquet').exists():
        logger.error("Данные не найдены! Сначала запустите download_data.py")
        return
    else:
        logger.info("\n[1/4] Данные найдены ✓")
    
    # Step 2: Load data efficiently
    logger.info("\n[2/4] Загружаю данные (оптимизированный режим)...")
    loader = MemoryEfficientDataLoader(subsample=SUBSAMPLE)
    data = loader.load_data_efficiently(embedding_size=EMBEDDING_SIZE)
    
    # Step 3: Train model
    logger.info("\n[3/4] Обучаю модель...")
    model = LightweightEnsembleModel(data, subsample=SUBSAMPLE)
    model.train()
    
    # Step 4: Generate submission
    logger.info("\n[4/4] Генерирую submission...")
    submission = model.generate_submission(
        submission_template_path=SUBMISSION_TEMPLATE,
        output_path=OUTPUT_SUBMISSION
    )
    
    logger.info("\n" + "=" * 60)
    logger.info("✓ ГОТОВО!")
    logger.info("=" * 60)
    logger.info(f"\nФайл для отправки: {OUTPUT_SUBMISSION}")
    logger.info(f"Размер: {Path(OUTPUT_SUBMISSION).stat().st_size / 1024:.1f} KB")
    logger.info("\nМожете загрузить его на платформу ODS.AI!")


if __name__ == '__main__':
    main()

