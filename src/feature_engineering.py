"""
Advanced Feature Engineering для топ-1
"""

import polars as pl
import numpy as np
from typing import Dict, List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Продвинутый feature engineering для рекомендательной системы
    """
    
    def __init__(self):
        self.user_features = None
        self.item_features = None
        self.interaction_features = None
        
    def fit_transform(
        self,
        interactions: pl.DataFrame,
        users_metadata: pl.DataFrame,
        items_metadata: pl.DataFrame
    ) -> Dict[str, pl.DataFrame]:
        """
        Создать все фичи
        
        Returns:
            Dict с фичами: {'user_features', 'item_features', 'interaction_stats'}
        """
        logger.info("Feature engineering started...")
        
        # User features
        self.user_features = self._create_user_features(interactions, users_metadata)
        
        # Item features  
        self.item_features = self._create_item_features(interactions, items_metadata)
        
        # Interaction stats
        self.interaction_features = self._create_interaction_features(interactions)
        
        logger.info("Feature engineering completed!")
        
        return {
            'user_features': self.user_features,
            'item_features': self.item_features,
            'interaction_features': self.interaction_features
        }
    
    def _create_user_features(
        self,
        interactions: pl.DataFrame,
        users_metadata: pl.DataFrame
    ) -> pl.DataFrame:
        """Создать user features"""
        
        logger.info("Creating user features...")
        
        # Базовые статистики
        user_stats = (
            interactions
            .groupby('user_id')
            .agg([
                pl.count('item_id').alias('n_interactions'),
                pl.col('timespent').mean().alias('avg_timespent'),
                pl.col('timespent').std().alias('std_timespent'),
                pl.col('like').mean().alias('like_rate'),
                pl.col('share').mean().alias('share_rate'),
                pl.col('bookmark').mean().alias('bookmark_rate'),
                pl.col('click_on_author').mean().alias('author_click_rate'),
                pl.col('open_comments').mean().alias('comments_rate'),
                pl.col('item_id').n_unique().alias('unique_items'),
            ])
        )
        
        # Diversity score
        user_stats = user_stats.with_columns(
            (pl.col('unique_items') / pl.col('n_interactions')).alias('diversity_score')
        )
        
        # Activity level
        user_stats = user_stats.with_columns(
            pl.when(pl.col('n_interactions') > pl.col('n_interactions').quantile(0.9))
            .then(pl.lit('very_active'))
            .when(pl.col('n_interactions') > pl.col('n_interactions').quantile(0.7))
            .then(pl.lit('active'))
            .when(pl.col('n_interactions') > pl.col('n_interactions').quantile(0.3))
            .then(pl.lit('moderate'))
            .otherwise(pl.lit('low'))
            .alias('activity_level')
        )
        
        # Engagement score (взвешенная сумма реакций)
        user_stats = user_stats.with_columns(
            (
                pl.col('like_rate') * 1.0 +
                pl.col('share_rate') * 2.0 +
                pl.col('bookmark_rate') * 1.5 +
                pl.col('author_click_rate') * 0.8 +
                pl.col('comments_rate') * 0.5
            ).alias('engagement_score')
        )
        
        # Временные паттерны (если есть timestamp)
        if 'timestamp' in interactions.columns or 'place' in interactions.columns:
            # Place может быть proxy для времени/контекста
            user_place_stats = (
                interactions
                .groupby(['user_id', 'place'])
                .agg(pl.count('item_id').alias('n'))
                .groupby('user_id')
                .agg([
                    pl.col('place').mode().first().alias('favorite_place'),
                    pl.col('n').std().alias('place_diversity')
                ])
            )
            user_stats = user_stats.join(user_place_stats, on='user_id', how='left')
        
        # Merge с metadata
        features = users_metadata.join(user_stats, on='user_id', how='left')
        
        # Fill NA
        features = features.fill_null(0)
        
        logger.info(f"Created {len(features.columns)} user features")
        
        return features
    
    def _create_item_features(
        self,
        interactions: pl.DataFrame,
        items_metadata: pl.DataFrame
    ) -> pl.DataFrame:
        """Создать item features"""
        
        logger.info("Creating item features...")
        
        # Item statistics
        item_stats = (
            interactions
            .groupby('item_id')
            .agg([
                pl.count('user_id').alias('n_views'),
                pl.col('timespent').mean().alias('avg_watch_time'),
                pl.col('timespent').std().alias('std_watch_time'),
                pl.col('like').sum().alias('n_likes'),
                pl.col('share').sum().alias('n_shares'),
                pl.col('bookmark').sum().alias('n_bookmarks'),
                pl.col('dislike').sum().alias('n_dislikes'),
                pl.col('user_id').n_unique().alias('unique_viewers'),
            ])
        )
        
        # Engagement rates
        item_stats = item_stats.with_columns([
            (pl.col('n_likes') / pl.col('n_views')).alias('like_rate'),
            (pl.col('n_shares') / pl.col('n_views')).alias('share_rate'),
            (pl.col('n_bookmarks') / pl.col('n_views')).alias('bookmark_rate'),
            (pl.col('n_dislikes') / pl.col('n_views')).alias('dislike_rate'),
        ])
        
        # Качественная метрика
        item_stats = item_stats.with_columns(
            (
                pl.col('like_rate') * 1.0 +
                pl.col('share_rate') * 2.0 +
                pl.col('bookmark_rate') * 1.5 -
                pl.col('dislike_rate') * 0.5
            ).alias('quality_score')
        )
        
        # Completion rate (если avg_watch_time vs duration)
        # Merge с metadata
        features = items_metadata.join(item_stats, on='item_id', how='left')
        
        if 'duration' in features.columns:
            features = features.with_columns(
                (pl.col('avg_watch_time') / pl.col('duration')).alias('completion_rate')
            )
        
        # Popularity tier
        features = features.with_columns(
            pl.when(pl.col('n_views') > pl.col('n_views').quantile(0.95))
            .then(pl.lit('viral'))
            .when(pl.col('n_views') > pl.col('n_views').quantile(0.75))
            .then(pl.lit('popular'))
            .when(pl.col('n_views') > pl.col('n_views').quantile(0.25))
            .then(pl.lit('moderate'))
            .otherwise(pl.lit('niche'))
            .alias('popularity_tier')
        )
        
        # Fill NA
        features = features.fill_null(0)
        
        logger.info(f"Created {len(features.columns)} item features")
        
        return features
    
    def _create_interaction_features(self, interactions: pl.DataFrame) -> pl.DataFrame:
        """Создать interaction statistics"""
        
        logger.info("Creating interaction features...")
        
        # Глобальные статистики
        stats = interactions.select([
            pl.col('timespent').mean().alias('global_avg_timespent'),
            pl.col('timespent').std().alias('global_std_timespent'),
            pl.col('like').mean().alias('global_like_rate'),
            pl.col('share').mean().alias('global_share_rate'),
        ])
        
        return stats
    
    def create_user_item_features(
        self,
        user_ids: List[int],
        item_ids: List[int],
        user_embeddings: np.ndarray = None,
        item_embeddings: np.ndarray = None
    ) -> np.ndarray:
        """
        Создать features для user-item пар
        
        Используется для ranking модели
        """
        
        n_pairs = len(user_ids)
        features = []
        
        for i in range(n_pairs):
            user_id = user_ids[i]
            item_id = item_ids[i]
            
            feat = []
            
            # User features
            if self.user_features is not None:
                user_data = self.user_features.filter(pl.col('user_id') == user_id)
                if len(user_data) > 0:
                    # Numerical features
                    feat.extend([
                        user_data['n_interactions'][0] if 'n_interactions' in user_data.columns else 0,
                        user_data['avg_timespent'][0] if 'avg_timespent' in user_data.columns else 0,
                        user_data['engagement_score'][0] if 'engagement_score' in user_data.columns else 0,
                        user_data['diversity_score'][0] if 'diversity_score' in user_data.columns else 0,
                    ])
            
            # Item features
            if self.item_features is not None:
                item_data = self.item_features.filter(pl.col('item_id') == item_id)
                if len(item_data) > 0:
                    feat.extend([
                        item_data['n_views'][0] if 'n_views' in item_data.columns else 0,
                        item_data['quality_score'][0] if 'quality_score' in item_data.columns else 0,
                        item_data['like_rate'][0] if 'like_rate' in item_data.columns else 0,
                    ])
            
            # Embedding similarity
            if user_embeddings is not None and item_embeddings is not None:
                user_emb = user_embeddings[i]
                item_emb = item_embeddings[i]
                
                # Cosine similarity
                cos_sim = np.dot(user_emb, item_emb) / (
                    np.linalg.norm(user_emb) * np.linalg.norm(item_emb) + 1e-8
                )
                feat.append(cos_sim)
            
            features.append(feat)
        
        return np.array(features)


if __name__ == "__main__":
    logger.info("Feature Engineering module for VK RecSys Challenge")

