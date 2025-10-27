"""
Collaborative Filtering for VK RecSys Challenge LSVD
Matrix factorization and implicit feedback models
"""

import polars as pl
import numpy as np
from scipy.sparse import csr_matrix
from implicit.als import AlternatingLeastSquares
from implicit.bpr import BayesianPersonalizedRanking
import logging
from typing import Dict, List, Tuple
from collections import defaultdict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CollaborativeFilteringRecommender:
    """
    Collaborative Filtering using matrix factorization
    
    Uses item-user matrix (transposed from typical user-item)
    to predict which users will like each item
    """
    
    def __init__(
        self,
        model_type: str = 'als',
        factors: int = 64,
        regularization: float = 0.01,
        iterations: int = 15
    ):
        self.model_type = model_type
        self.factors = factors
        self.regularization = regularization
        self.iterations = iterations
        self.model = None
        self.item_id_to_idx = None
        self.idx_to_item_id = None
        self.user_id_to_idx = None
        self.idx_to_user_id = None
        self.item_user_matrix = None
        
    def fit(self, train_interactions: pl.DataFrame, users_metadata: pl.DataFrame):
        """
        Fit collaborative filtering model
        
        Args:
            train_interactions: Training interactions DataFrame
            users_metadata: User metadata (for fallback popular users)
        """
        logger.info(f"Fitting {self.model_type.upper()} model...")
        
        # Build item-user matrix
        self.item_user_matrix, item_map, user_map = self._build_item_user_matrix(
            train_interactions
        )
        
        self.item_id_to_idx = item_map
        self.idx_to_item_id = {v: k for k, v in item_map.items()}
        self.user_id_to_idx = user_map
        self.idx_to_user_id = {v: k for k, v in user_map.items()}
        
        logger.info(f"Matrix shape: {self.item_user_matrix.shape} (items x users)")
        logger.info(f"Matrix density: {self.item_user_matrix.nnz / (self.item_user_matrix.shape[0] * self.item_user_matrix.shape[1]) * 100:.4f}%")
        
        # Initialize model
        if self.model_type == 'als':
            self.model = AlternatingLeastSquares(
                factors=self.factors,
                regularization=self.regularization,
                iterations=self.iterations,
                random_state=42
            )
        elif self.model_type == 'bpr':
            self.model = BayesianPersonalizedRanking(
                factors=self.factors,
                regularization=self.regularization,
                iterations=self.iterations,
                random_state=42
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        # Fit model
        logger.info("Training model...")
        self.model.fit(self.item_user_matrix)
        
        logger.info("Model training complete!")
        
        # Store user popularity for fallback
        self.popular_users = (
            users_metadata
            .sort('train_interactions_rank')
            .select('user_id')
            .to_numpy()
            .flatten()
        )
        
    def _build_item_user_matrix(
        self,
        interactions: pl.DataFrame
    ) -> Tuple[csr_matrix, Dict, Dict]:
        """
        Build sparse item-user interaction matrix
        
        Returns:
            (matrix, item_id_to_idx, user_id_to_idx)
        """
        logger.info("Building item-user matrix...")
        
        # Create mappings
        unique_items = interactions['item_id'].unique().to_numpy()
        unique_users = interactions['user_id'].unique().to_numpy()
        
        item_id_to_idx = {item_id: idx for idx, item_id in enumerate(unique_items)}
        user_id_to_idx = {user_id: idx for idx, user_id in enumerate(unique_users)}
        
        # Prepare data for sparse matrix
        rows = []
        cols = []
        data = []
        
        # Define reaction weights
        reaction_weights = {
            'like': 1.0,
            'share': 2.0,
            'bookmark': 1.5,
            'open_comments': 0.5,
            'click_on_author': 0.8,
        }
        
        for row in interactions.iter_rows(named=True):
            item_idx = item_id_to_idx[row['item_id']]
            user_idx = user_id_to_idx[row['user_id']]
            
            # Calculate weight based on reactions
            weight = 0.0
            for reaction, reaction_weight in reaction_weights.items():
                if reaction in row and row[reaction]:
                    weight += reaction_weight
            
            # If no explicit reactions, use time spent
            if weight == 0 and 'timespent' in row:
                weight = min(row['timespent'] / 50.0, 2.0)
            else:
                weight = max(weight, 0.5)  # Minimum weight
            
            rows.append(item_idx)
            cols.append(user_idx)
            data.append(weight)
        
        # Create sparse matrix
        matrix = csr_matrix(
            (data, (rows, cols)),
            shape=(len(item_id_to_idx), len(user_id_to_idx)),
            dtype=np.float32
        )
        
        return matrix, item_id_to_idx, user_id_to_idx
    
    def predict(
        self,
        test_items: pl.DataFrame,
        n_recommendations: int = 100,
        max_user_occurrences: int = 100
    ) -> pl.DataFrame:
        """
        Generate recommendations for test items
        
        Args:
            test_items: DataFrame with item_id column
            n_recommendations: Number of users to recommend per item
            max_user_occurrences: Max times each user can appear
            
        Returns:
            DataFrame with item_id and user_id (array of recommendations)
        """
        logger.info(f"Generating CF predictions for {len(test_items)} items...")
        
        predictions = []
        user_counts = defaultdict(int)
        
        for row in test_items.iter_rows(named=True):
            test_item_id = row['item_id']
            
            # Get recommendations for this item
            recommended_users = self._recommend_for_item(
                test_item_id,
                n_recommendations,
                user_counts,
                max_user_occurrences
            )
            
            predictions.append(recommended_users)
        
        # Create result DataFrame
        result = test_items.select('item_id').with_columns(
            user_id=pl.Series(predictions)
        )
        
        logger.info("CF predictions generated!")
        return result
    
    def _recommend_for_item(
        self,
        item_id: int,
        n_recommendations: int,
        user_counts: Dict[int, int],
        max_user_occurrences: int
    ) -> List[int]:
        """Recommend users for a single item using CF model"""
        
        # Check if item is in training set
        if item_id not in self.item_id_to_idx:
            # Cold start: return popular users
            return self._get_popular_users(n_recommendations, user_counts, max_user_occurrences)
        
        item_idx = self.item_id_to_idx[item_id]
        
        # Get user recommendations from model
        # Note: recommend() expects user_items matrix, but we have item_user matrix
        # So we use the item embedding to find similar users
        
        try:
            # Get all users and their scores for this item
            user_scores = self.model.item_factors.dot(self.model.item_factors[item_idx])
            
            # Sort users by score
            top_user_indices = np.argsort(user_scores)[::-1]
            
            # Select users respecting constraints
            selected_users = []
            for user_idx in top_user_indices:
                user_id = self.idx_to_user_id.get(user_idx)
                if user_id is None:
                    continue
                    
                if user_counts[user_id] < max_user_occurrences:
                    selected_users.append(user_id)
                    user_counts[user_id] += 1
                    
                    if len(selected_users) >= n_recommendations:
                        break
            
            # Fill with popular users if needed
            if len(selected_users) < n_recommendations:
                popular = self._get_popular_users(
                    n_recommendations - len(selected_users),
                    user_counts,
                    max_user_occurrences,
                    exclude=set(selected_users)
                )
                selected_users.extend(popular)
            
            return selected_users[:n_recommendations]
            
        except Exception as e:
            logger.warning(f"Error predicting for item {item_id}: {e}")
            return self._get_popular_users(n_recommendations, user_counts, max_user_occurrences)
    
    def _get_popular_users(
        self,
        n: int,
        user_counts: Dict[int, int],
        max_user_occurrences: int,
        exclude: set = None
    ) -> List[int]:
        """Get n popular users as fallback"""
        
        if exclude is None:
            exclude = set()
        
        users = []
        for user_id in self.popular_users:
            if user_id not in exclude and user_counts[user_id] < max_user_occurrences:
                users.append(int(user_id))
                user_counts[user_id] += 1
                
                if len(users) >= n:
                    break
        
        return users
    
    def save(self, path: str):
        """Save model to disk"""
        import joblib
        
        model_data = {
            'model': self.model,
            'item_id_to_idx': self.item_id_to_idx,
            'idx_to_item_id': self.idx_to_item_id,
            'user_id_to_idx': self.user_id_to_idx,
            'idx_to_user_id': self.idx_to_user_id,
            'popular_users': self.popular_users,
        }
        
        joblib.dump(model_data, path)
        logger.info(f"Model saved to {path}")
        
    def load(self, path: str):
        """Load model from disk"""
        import joblib
        
        model_data = joblib.load(path)
        
        self.model = model_data['model']
        self.item_id_to_idx = model_data['item_id_to_idx']
        self.idx_to_item_id = model_data['idx_to_item_id']
        self.user_id_to_idx = model_data['user_id_to_idx']
        self.idx_to_user_id = model_data['idx_to_user_id']
        self.popular_users = model_data['popular_users']
        
        logger.info(f"Model loaded from {path}")


if __name__ == "__main__":
    logger.info("Collaborative Filtering module")
    logger.info("Supports ALS and BPR algorithms from implicit library")

