"""
Ensemble model combining multiple recommendation approaches
"""

import polars as pl
import numpy as np
from typing import Dict, List, Tuple
from collections import defaultdict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EnsembleRecommender:
    """
    Ensemble recommender combining multiple models
    
    Combines predictions from:
    1. Popularity baseline
    2. Content-based filtering
    3. Collaborative filtering
    
    Using weighted ranking fusion
    """
    
    def __init__(
        self,
        models: Dict[str, any],
        weights: Dict[str, float] = None
    ):
        """
        Initialize ensemble
        
        Args:
            models: Dict of model_name -> model_object
            weights: Dict of model_name -> weight (default: equal weights)
        """
        self.models = models
        
        if weights is None:
            # Equal weights by default
            self.weights = {name: 1.0 / len(models) for name in models}
        else:
            # Normalize weights
            total = sum(weights.values())
            self.weights = {name: w / total for name, w in weights.items()}
        
        logger.info(f"Ensemble initialized with {len(models)} models")
        logger.info(f"Weights: {self.weights}")
        
    def predict(
        self,
        test_items: pl.DataFrame,
        n_recommendations: int = 100,
        max_user_occurrences: int = 100,
        use_rank_fusion: bool = True
    ) -> pl.DataFrame:
        """
        Generate ensemble predictions
        
        Args:
            test_items: DataFrame with item_id column
            n_recommendations: Number of users to recommend per item
            max_user_occurrences: Max times each user can appear
            use_rank_fusion: Use rank-based fusion (vs score-based)
            
        Returns:
            DataFrame with item_id and user_id (array of recommendations)
        """
        logger.info(f"Generating ensemble predictions for {len(test_items)} items...")
        
        # Get predictions from each model
        model_predictions = {}
        
        for name, model in self.models.items():
            logger.info(f"Getting predictions from {name}...")
            try:
                preds = model.predict(
                    test_items,
                    n_recommendations=n_recommendations * 3,  # Get more candidates
                    max_user_occurrences=max_user_occurrences * 3
                )
                model_predictions[name] = preds
            except Exception as e:
                logger.error(f"Error getting predictions from {name}: {e}")
        
        if not model_predictions:
            raise ValueError("No valid predictions from any model")
        
        # Combine predictions
        logger.info("Combining predictions...")
        
        if use_rank_fusion:
            result = self._rank_fusion(
                model_predictions,
                test_items,
                n_recommendations,
                max_user_occurrences
            )
        else:
            result = self._score_fusion(
                model_predictions,
                test_items,
                n_recommendations,
                max_user_occurrences
            )
        
        logger.info("Ensemble predictions generated!")
        return result
    
    def _rank_fusion(
        self,
        model_predictions: Dict[str, pl.DataFrame],
        test_items: pl.DataFrame,
        n_recommendations: int,
        max_user_occurrences: int
    ) -> pl.DataFrame:
        """
        Combine predictions using weighted rank fusion
        
        Each model contributes rankings, final score = weighted sum of 1/rank
        """
        predictions = []
        global_user_counts = defaultdict(int)
        
        for row in test_items.iter_rows(named=True):
            item_id = row['item_id']
            
            # Collect candidate users with their fusion scores
            candidate_scores = defaultdict(float)
            
            for model_name, preds_df in model_predictions.items():
                # Get predictions for this item
                item_preds = preds_df.filter(pl.col('item_id') == item_id)
                
                if len(item_preds) == 0:
                    continue
                
                # Get user list for this item
                user_list = item_preds['user_id'][0]
                
                # Calculate rank-based scores
                for rank, user_id in enumerate(user_list, 1):
                    # Reciprocal rank score (higher rank = lower score)
                    rank_score = 1.0 / rank
                    
                    # Add weighted score
                    weight = self.weights.get(model_name, 0.0)
                    candidate_scores[user_id] += weight * rank_score
            
            # Sort candidates by fusion score
            ranked_candidates = sorted(
                candidate_scores.items(),
                key=lambda x: x[1],
                reverse=True
            )
            
            # Select top users respecting constraints
            selected_users = []
            for user_id, score in ranked_candidates:
                if global_user_counts[user_id] < max_user_occurrences:
                    selected_users.append(int(user_id))
                    global_user_counts[user_id] += 1
                    
                    if len(selected_users) >= n_recommendations:
                        break
            
            # Fill with any remaining candidates if needed
            if len(selected_users) < n_recommendations:
                for user_id, score in ranked_candidates:
                    if user_id not in selected_users:
                        selected_users.append(int(user_id))
                        if len(selected_users) >= n_recommendations:
                            break
            
            predictions.append(selected_users[:n_recommendations])
        
        # Create result DataFrame
        result = test_items.select('item_id').with_columns(
            user_id=pl.Series(predictions)
        )
        
        return result
    
    def _score_fusion(
        self,
        model_predictions: Dict[str, pl.DataFrame],
        test_items: pl.DataFrame,
        n_recommendations: int,
        max_user_occurrences: int
    ) -> pl.DataFrame:
        """
        Combine predictions using weighted score fusion
        
        Similar to rank fusion but uses normalized position scores
        """
        predictions = []
        global_user_counts = defaultdict(int)
        
        for row in test_items.iter_rows(named=True):
            item_id = row['item_id']
            
            # Collect candidate users with their fusion scores
            candidate_scores = defaultdict(float)
            
            for model_name, preds_df in model_predictions.items():
                # Get predictions for this item
                item_preds = preds_df.filter(pl.col('item_id') == item_id)
                
                if len(item_preds) == 0:
                    continue
                
                # Get user list for this item
                user_list = item_preds['user_id'][0]
                n_users = len(user_list)
                
                # Calculate normalized scores
                for position, user_id in enumerate(user_list):
                    # Normalized score: 1.0 for first position, 0.0 for last
                    norm_score = 1.0 - (position / n_users)
                    
                    # Add weighted score
                    weight = self.weights.get(model_name, 0.0)
                    candidate_scores[user_id] += weight * norm_score
            
            # Sort and select users (same as rank fusion)
            ranked_candidates = sorted(
                candidate_scores.items(),
                key=lambda x: x[1],
                reverse=True
            )
            
            selected_users = []
            for user_id, score in ranked_candidates:
                if global_user_counts[user_id] < max_user_occurrences:
                    selected_users.append(int(user_id))
                    global_user_counts[user_id] += 1
                    
                    if len(selected_users) >= n_recommendations:
                        break
            
            if len(selected_users) < n_recommendations:
                for user_id, score in ranked_candidates:
                    if user_id not in selected_users:
                        selected_users.append(int(user_id))
                        if len(selected_users) >= n_recommendations:
                            break
            
            predictions.append(selected_users[:n_recommendations])
        
        result = test_items.select('item_id').with_columns(
            user_id=pl.Series(predictions)
        )
        
        return result
    
    def optimize_weights(
        self,
        validation_items: pl.DataFrame,
        ground_truth: Dict[int, set],
        n_trials: int = 50
    ) -> Dict[str, float]:
        """
        Optimize ensemble weights using validation data
        
        Args:
            validation_items: Validation item DataFrame
            ground_truth: Ground truth interactions {item_id: set(user_ids)}
            n_trials: Number of optimization trials
            
        Returns:
            Optimized weights dict
        """
        from src.metrics import ItemNDCGCalculator
        
        logger.info("Optimizing ensemble weights...")
        
        calculator = ItemNDCGCalculator(k=100)
        best_ndcg = 0.0
        best_weights = self.weights.copy()
        
        # Simple grid search over weight combinations
        # For 3 models, try different weight combinations
        model_names = list(self.models.keys())
        n_models = len(model_names)
        
        for trial in range(n_trials):
            # Generate random weights
            random_weights = np.random.dirichlet(np.ones(n_models))
            weights = {name: w for name, w in zip(model_names, random_weights)}
            
            # Set weights
            self.weights = weights
            
            # Generate predictions
            try:
                preds = self.predict(validation_items, n_recommendations=100)
                
                # Convert to predictions dict
                predictions_dict = {}
                for row in preds.iter_rows(named=True):
                    predictions_dict[row['item_id']] = row['user_id']
                
                # Calculate NDCG
                ndcg = calculator.calculate_item_ndcg(predictions_dict, ground_truth)
                
                logger.info(f"Trial {trial+1}/{n_trials}: NDCG={ndcg:.4f}, Weights={weights}")
                
                if ndcg > best_ndcg:
                    best_ndcg = ndcg
                    best_weights = weights.copy()
                    
            except Exception as e:
                logger.warning(f"Trial {trial+1} failed: {e}")
        
        self.weights = best_weights
        logger.info(f"Best NDCG: {best_ndcg:.4f}")
        logger.info(f"Best weights: {best_weights}")
        
        return best_weights


if __name__ == "__main__":
    logger.info("Ensemble recommender module")
    logger.info("Combines multiple models using weighted rank/score fusion")

