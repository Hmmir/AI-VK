"""
Metrics calculation for VK RecSys Challenge LSVD
Implementation of item-based NDCG@100
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Set
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ItemNDCGCalculator:
    """
    Calculator for item-based NDCG@100 metric
    
    Key differences from user-based NDCG:
    1. Metric is calculated per clip (item), not per user
    2. We predict ranked list of 100 users for each clip
    3. Each user can appear max 100 times in entire submission
    """
    
    def __init__(self, k: int = 100):
        self.k = k
        
    def dcg_at_k(self, relevances: np.ndarray, k: int = None) -> float:
        """
        Calculate DCG@k for a single item
        
        Args:
            relevances: Binary relevance array (1 if positive reaction, 0 otherwise)
            k: Number of positions to consider
            
        Returns:
            DCG score
        """
        if k is None:
            k = self.k
            
        relevances = np.asarray(relevances)[:k]
        if relevances.size == 0:
            return 0.0
            
        # DCG = sum(rel_i / log2(i+1)) for i in [1, k]
        discounts = np.log2(np.arange(2, len(relevances) + 2))
        return np.sum(relevances / discounts)
    
    def ndcg_at_k(self, relevances: np.ndarray, k: int = None) -> float:
        """
        Calculate NDCG@k for a single item
        
        Args:
            relevances: Binary relevance array in predicted order
            k: Number of positions to consider
            
        Returns:
            NDCG score between 0 and 1
        """
        if k is None:
            k = self.k
            
        dcg = self.dcg_at_k(relevances, k)
        
        # IDCG = DCG for perfect ranking (all relevant items first)
        ideal_relevances = np.sort(relevances)[::-1]
        idcg = self.dcg_at_k(ideal_relevances, k)
        
        if idcg == 0:
            return 0.0
            
        return dcg / idcg
    
    def calculate_item_ndcg(
        self,
        predictions: Dict[int, List[int]],
        ground_truth: Dict[int, Set[int]],
        k: int = None
    ) -> float:
        """
        Calculate average NDCG@k across all items (clips)
        
        Args:
            predictions: Dict mapping clip_id to ranked list of user_ids
            ground_truth: Dict mapping clip_id to set of user_ids with positive reactions
            k: Number of top positions to consider
            
        Returns:
            Average NDCG@k score
        """
        if k is None:
            k = self.k
            
        ndcg_scores = []
        
        for clip_id in predictions:
            predicted_users = predictions[clip_id][:k]
            relevant_users = ground_truth.get(clip_id, set())
            
            # Create binary relevance array
            relevances = np.array([
                1 if user_id in relevant_users else 0
                for user_id in predicted_users
            ])
            
            # Calculate NDCG for this clip
            ndcg = self.ndcg_at_k(relevances, k)
            ndcg_scores.append(ndcg)
        
        # Average NDCG across all clips
        return np.mean(ndcg_scores) if ndcg_scores else 0.0
    
    def validate_submission(
        self,
        submission: pd.DataFrame,
        max_user_occurrences: int = 100,
        n_recommendations: int = 100
    ) -> Dict[str, any]:
        """
        Validate submission format and constraints
        
        Args:
            submission: DataFrame with columns ['clip_id', 'user_id_1', ..., 'user_id_100']
            max_user_occurrences: Maximum times each user can appear
            n_recommendations: Expected number of user columns
            
        Returns:
            Dict with validation results
        """
        validation = {
            'valid': True,
            'errors': [],
            'warnings': []
        }
        
        # Check required columns
        if 'clip_id' not in submission.columns:
            validation['valid'] = False
            validation['errors'].append("Missing 'clip_id' column")
            return validation
        
        user_columns = [f'user_id_{i}' for i in range(1, n_recommendations + 1)]
        missing_cols = [col for col in user_columns if col not in submission.columns]
        
        if missing_cols:
            validation['valid'] = False
            validation['errors'].append(f"Missing columns: {missing_cols[:5]}...")
            return validation
        
        # Check user occurrence constraint
        user_counts = {}
        for col in user_columns:
            for user_id in submission[col]:
                if pd.notna(user_id):
                    user_counts[user_id] = user_counts.get(user_id, 0) + 1
        
        violating_users = {
            user: count for user, count in user_counts.items()
            if count > max_user_occurrences
        }
        
        if violating_users:
            validation['valid'] = False
            validation['errors'].append(
                f"Users appearing more than {max_user_occurrences} times: "
                f"{len(violating_users)} users"
            )
            # Show top violators
            top_violators = sorted(violating_users.items(), key=lambda x: x[1], reverse=True)[:5]
            validation['errors'].append(f"Top violators: {top_violators}")
        
        # Check for duplicates in same row
        for idx, row in submission.iterrows():
            users_in_row = [row[col] for col in user_columns if pd.notna(row[col])]
            if len(users_in_row) != len(set(users_in_row)):
                validation['warnings'].append(
                    f"Duplicate users in row {idx} (clip_id={row['clip_id']})"
                )
                break  # Just report first occurrence
        
        return validation


def load_ground_truth(interactions_df: pd.DataFrame) -> Dict[int, Set[int]]:
    """
    Load ground truth from interactions dataframe
    
    Args:
        interactions_df: DataFrame with columns ['clip_id', 'user_id', 'reaction']
        
    Returns:
        Dict mapping clip_id to set of users with positive reactions
    """
    positive_reactions = {'like', 'share', 'bookmark', 'open_comments', 'click_on_author'}
    
    ground_truth = {}
    
    for clip_id, group in interactions_df.groupby('clip_id'):
        # Filter positive reactions if reaction column exists
        if 'reaction' in group.columns:
            relevant_users = set(
                group[group['reaction'].isin(positive_reactions)]['user_id'].values
            )
        else:
            # If no reaction column, consider all interactions as positive
            relevant_users = set(group['user_id'].values)
            
        ground_truth[clip_id] = relevant_users
    
    return ground_truth


def evaluate_submission(
    submission_path: str,
    ground_truth: Dict[int, Set[int]],
    k: int = 100
) -> Dict[str, float]:
    """
    Evaluate submission file
    
    Args:
        submission_path: Path to submission CSV file
        ground_truth: Ground truth interactions
        k: Number of positions for NDCG calculation
        
    Returns:
        Dict with evaluation metrics
    """
    # Load submission
    submission = pd.read_csv(submission_path)
    
    # Validate format
    calculator = ItemNDCGCalculator(k=k)
    validation = calculator.validate_submission(submission)
    
    if not validation['valid']:
        logger.error("Submission validation failed!")
        for error in validation['errors']:
            logger.error(f"  - {error}")
        return {'valid': False, 'ndcg': 0.0}
    
    # Convert to predictions dict
    predictions = {}
    user_columns = [f'user_id_{i}' for i in range(1, k + 1)]
    
    for _, row in submission.iterrows():
        clip_id = row['clip_id']
        predicted_users = [
            int(row[col]) for col in user_columns
            if pd.notna(row[col])
        ]
        predictions[clip_id] = predicted_users
    
    # Calculate NDCG
    ndcg_score = calculator.calculate_item_ndcg(predictions, ground_truth, k)
    
    return {
        'valid': True,
        'ndcg@100': ndcg_score,
        'warnings': validation['warnings']
    }


if __name__ == "__main__":
    # Example usage
    print("Item-based NDCG@100 Calculator for VK RecSys Challenge LSVD")
    print("=" * 60)
    
    # Example: Calculate NDCG for single item
    calculator = ItemNDCGCalculator(k=100)
    
    # Example: 5 relevant users at positions 1, 3, 5, 10, 50
    relevances = np.zeros(100)
    relevances[[0, 2, 4, 9, 49]] = 1
    
    ndcg = calculator.ndcg_at_k(relevances)
    print(f"\nExample NDCG@100: {ndcg:.4f}")
    print(f"(with 5 relevant items at positions: 1, 3, 5, 10, 50)")

