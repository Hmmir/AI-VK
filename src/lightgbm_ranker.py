"""
LightGBM Ranking Model для топ-1
"""

import lightgbm as lgb
import numpy as np
import polars as pl
from typing import Dict, List, Tuple
from collections import defaultdict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LightGBMRanker:
    """
    LightGBM-based ranking model для точного ранжирования
    
    Two-stage approach:
    1. Candidate generation (другие модели) → ~1000 candidates
    2. LightGBM ranking → точный топ-100
    """
    
    def __init__(
        self,
        params: Dict = None,
        n_estimators: int = 1000,
        learning_rate: float = 0.05
    ):
        self.params = params or self._get_default_params()
        self.params['n_estimators'] = n_estimators
        self.params['learning_rate'] = learning_rate
        self.model = None
        
    def _get_default_params(self) -> Dict:
        """Default LightGBM params для ranking"""
        return {
            'objective': 'lambdarank',
            'metric': 'ndcg',
            'ndcg_eval_at': [10, 20, 50, 100],
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'max_depth': -1,
            'min_data_in_leaf': 20,
            'feature_fraction': 0.8,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbose': -1,
            'n_jobs': -1
        }
    
    def prepare_training_data(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        groups: List[int]
    ) -> Tuple[lgb.Dataset, lgb.Dataset]:
        """
        Подготовить данные для обучения
        
        Args:
            features: (N, F) features matrix
            labels: (N,) relevance labels (0 or 1)
            groups: List of group sizes (items)
            
        Returns:
            train_data, val_data
        """
        
        # Split на train/val
        n = len(groups)
        train_size = int(n * 0.8)
        
        train_groups = groups[:train_size]
        val_groups = groups[train_size:]
        
        train_size_samples = sum(train_groups)
        
        X_train = features[:train_size_samples]
        y_train = labels[:train_size_samples]
        
        X_val = features[train_size_samples:]
        y_val = labels[train_size_samples:]
        
        train_data = lgb.Dataset(
            X_train,
            label=y_train,
            group=train_groups,
            free_raw_data=False
        )
        
        val_data = lgb.Dataset(
            X_val,
            label=y_val,
            group=val_groups,
            reference=train_data,
            free_raw_data=False
        )
        
        return train_data, val_data
    
    def fit(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        groups: List[int],
        feature_names: List[str] = None
    ):
        """
        Обучить LightGBM ranker
        
        Args:
            features: (N, F) matrix
            labels: (N,) relevance (0/1)
            groups: sizes of each item group
            feature_names: names of features
        """
        
        logger.info("Training LightGBM Ranker...")
        
        # Prepare data
        train_data, val_data = self.prepare_training_data(features, labels, groups)
        
        if feature_names:
            train_data.set_feature_name(feature_names)
        
        # Train
        callbacks = [
            lgb.log_evaluation(period=100),
            lgb.early_stopping(stopping_rounds=50)
        ]
        
        self.model = lgb.train(
            self.params,
            train_data,
            valid_sets=[train_data, val_data],
            valid_names=['train', 'valid'],
            callbacks=callbacks
        )
        
        logger.info("LightGBM training completed!")
        logger.info(f"Best iteration: {self.model.best_iteration}")
        logger.info(f"Best score: {self.model.best_score}")
        
        # Feature importance
        if feature_names:
            importance = self.model.feature_importance(importance_type='gain')
            top_features = sorted(
                zip(feature_names, importance),
                key=lambda x: x[1],
                reverse=True
            )[:10]
            
            logger.info("Top 10 features:")
            for feat, imp in top_features:
                logger.info(f"  {feat}: {imp:.2f}")
    
    def predict(self, features: np.ndarray) -> np.ndarray:
        """
        Predict scores для candidates
        
        Args:
            features: (N, F) features matrix
            
        Returns:
            scores: (N,) ranking scores
        """
        if self.model is None:
            raise ValueError("Model not trained. Call fit() first.")
        
        scores = self.model.predict(features)
        return scores
    
    def rank_candidates(
        self,
        item_id: int,
        candidate_users: List[int],
        features: np.ndarray,
        n_recommendations: int = 100
    ) -> List[int]:
        """
        Rank candidates для одного item
        
        Args:
            item_id: test item ID
            candidate_users: list of candidate user IDs
            features: (len(candidate_users), F) features
            n_recommendations: топ-K
            
        Returns:
            ranked_users: топ-K user IDs
        """
        
        # Predict scores
        scores = self.predict(features)
        
        # Sort by score
        ranked_indices = np.argsort(scores)[::-1][:n_recommendations]
        ranked_users = [candidate_users[i] for i in ranked_indices]
        
        return ranked_users
    
    def save(self, path: str):
        """Save model"""
        if self.model:
            self.model.save_model(path)
            logger.info(f"Model saved to {path}")
    
    def load(self, path: str):
        """Load model"""
        self.model = lgb.Booster(model_file=path)
        logger.info(f"Model loaded from {path}")


class TwoStageRanker:
    """
    Two-stage ranking pipeline
    
    Stage 1: Candidate Generation (fast retrieval)
    Stage 2: LightGBM Ranking (accurate ranking)
    """
    
    def __init__(
        self,
        candidate_generators: List,
        ranker: LightGBMRanker,
        feature_engineer
    ):
        self.candidate_generators = candidate_generators
        self.ranker = ranker
        self.feature_engineer = feature_engineer
        
    def generate_candidates(
        self,
        test_items: pl.DataFrame,
        n_candidates: int = 1000
    ) -> Dict[int, List[int]]:
        """
        Stage 1: Generate candidates
        
        Returns:
            Dict[item_id -> List[candidate_user_ids]]
        """
        
        logger.info(f"Generating {n_candidates} candidates per item...")
        
        all_candidates = defaultdict(set)
        
        # Collect candidates from all generators
        for i, generator in enumerate(self.candidate_generators):
            logger.info(f"Generator {i+1}/{len(self.candidate_generators)}...")
            
            # Each generator returns top-K users
            preds = generator.predict(test_items, n_recommendations=n_candidates)
            
            for row in preds.iter_rows(named=True):
                item_id = row['item_id']
                users = row['user_id']
                all_candidates[item_id].update(users)
        
        # Convert to lists and limit
        candidates = {
            item_id: list(users)[:n_candidates]
            for item_id, users in all_candidates.items()
        }
        
        logger.info(f"Candidates generated: avg {np.mean([len(v) for v in candidates.values()]):.0f} per item")
        
        return candidates
    
    def rank_candidates(
        self,
        candidates: Dict[int, List[int]],
        n_recommendations: int = 100
    ) -> pl.DataFrame:
        """
        Stage 2: Rank candidates with LightGBM
        
        Args:
            candidates: Dict[item_id -> candidate_user_ids]
            n_recommendations: final top-K
            
        Returns:
            DataFrame with ranked recommendations
        """
        
        logger.info("Ranking candidates with LightGBM...")
        
        predictions = []
        
        for item_id, candidate_users in candidates.items():
            # Create features for (item, user) pairs
            features = self.feature_engineer.create_user_item_features(
                [candidate_users] * len(candidate_users),  # Repeat item
                candidate_users
            )
            
            # Rank
            ranked_users = self.ranker.rank_candidates(
                item_id,
                candidate_users,
                features,
                n_recommendations
            )
            
            predictions.append({
                'item_id': item_id,
                'user_id': ranked_users
            })
        
        result = pl.DataFrame(predictions)
        
        logger.info("Ranking completed!")
        
        return result
    
    def predict(
        self,
        test_items: pl.DataFrame,
        n_candidates: int = 1000,
        n_recommendations: int = 100
    ) -> pl.DataFrame:
        """
        Full two-stage prediction
        
        Args:
            test_items: test items DataFrame
            n_candidates: candidates for stage 1
            n_recommendations: final recommendations
            
        Returns:
            Final predictions DataFrame
        """
        
        # Stage 1: Generate candidates
        candidates = self.generate_candidates(test_items, n_candidates)
        
        # Stage 2: Rank with LightGBM
        predictions = self.rank_candidates(candidates, n_recommendations)
        
        return predictions


if __name__ == "__main__":
    logger.info("LightGBM Ranker module for VK RecSys Challenge")
    logger.info("Two-stage approach: Retrieval + Ranking")

