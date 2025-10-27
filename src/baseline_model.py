"""
Baseline model for VK RecSys Challenge LSVD
Simple popularity-based recommendation
"""

import polars as pl
import numpy as np
from pathlib import Path
import logging
from typing import Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PopularityBaseline:
    """
    Baseline model: recommend most popular users to all clips
    
    This is the simplest approach - just take the top 100 most active users
    and recommend them to every clip.
    """
    
    def __init__(self):
        self.popular_users = None
        
    def fit(self, users_metadata: pl.DataFrame, n_users: int = 10000):
        """
        Fit the model by identifying popular users
        
        Args:
            users_metadata: DataFrame with user_id and train_interactions_rank columns
            n_users: Number of top users to keep in memory
        """
        logger.info("Fitting popularity baseline...")
        
        # Sort users by popularity (lower rank = more popular)
        self.popular_users = (
            users_metadata
            .sort('train_interactions_rank')
            .select('user_id')
            .to_numpy()
            .flatten()[:n_users]
        )
        
        logger.info(f"Stored top {len(self.popular_users)} popular users")
        
    def predict(self, submission_df: pl.DataFrame, n_recommendations: int = 100) -> pl.DataFrame:
        """
        Generate predictions for submission
        
        Args:
            submission_df: DataFrame with item_id column
            n_recommendations: Number of users to recommend per item
            
        Returns:
            DataFrame with item_id and user_id (array of recommendations)
        """
        if self.popular_users is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        n_items = len(submission_df)
        total_needed = n_items * n_recommendations
        
        logger.info(f"Generating predictions for {n_items} items...")
        
        # Create predictions by repeating popular users
        # Each item gets the same top 100 users
        predictions = np.tile(
            self.popular_users[:n_recommendations],
            (n_items, 1)
        )
        
        # Create submission DataFrame
        result = submission_df.select('item_id').with_columns(
            user_id=pl.Series(predictions.tolist())
        )
        
        logger.info(f"Generated {len(result)} predictions")
        
        return result
    
    def save(self, path: str):
        """Save model to disk"""
        import joblib
        joblib.dump(self.popular_users, path)
        logger.info(f"Model saved to {path}")
        
    def load(self, path: str):
        """Load model from disk"""
        import joblib
        self.popular_users = joblib.load(path)
        logger.info(f"Model loaded from {path}")


class ImprovedPopularityBaseline:
    """
    Improved baseline: consider user constraints
    
    Each user can appear max 100 times in submission.
    This version distributes popular users more evenly.
    """
    
    def __init__(self, max_user_occurrences: int = 100):
        self.popular_users = None
        self.max_user_occurrences = max_user_occurrences
        
    def fit(self, users_metadata: pl.DataFrame):
        """
        Fit the model by identifying popular users
        
        Args:
            users_metadata: DataFrame with user_id and train_interactions_rank columns
        """
        logger.info("Fitting improved popularity baseline...")
        
        # Get all users sorted by popularity
        self.popular_users = (
            users_metadata
            .sort('train_interactions_rank')
            .select('user_id')
            .to_numpy()
            .flatten()
        )
        
        logger.info(f"Stored {len(self.popular_users)} users")
        
    def predict(self, submission_df: pl.DataFrame, n_recommendations: int = 100) -> pl.DataFrame:
        """
        Generate predictions respecting user occurrence constraints
        
        Args:
            submission_df: DataFrame with item_id column
            n_recommendations: Number of users to recommend per item
            
        Returns:
            DataFrame with item_id and user_id (array of recommendations)
        """
        if self.popular_users is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        n_items = len(submission_df)
        logger.info(f"Generating constrained predictions for {n_items} items...")
        
        # Track user usage
        user_counts = {}
        predictions = []
        
        # For each item, select users that haven't been used too much
        for i in range(n_items):
            item_users = []
            
            for user_id in self.popular_users:
                if user_counts.get(user_id, 0) < self.max_user_occurrences:
                    item_users.append(int(user_id))
                    user_counts[user_id] = user_counts.get(user_id, 0) + 1
                    
                    if len(item_users) >= n_recommendations:
                        break
            
            # If we didn't get enough users, fill with remaining users
            if len(item_users) < n_recommendations:
                logger.warning(f"Item {i}: only found {len(item_users)} users")
                # Pad with first available users
                for user_id in self.popular_users:
                    if user_id not in item_users:
                        item_users.append(int(user_id))
                        if len(item_users) >= n_recommendations:
                            break
            
            predictions.append(item_users)
        
        # Create submission DataFrame
        result = submission_df.select('item_id').with_columns(
            user_id=pl.Series(predictions)
        )
        
        logger.info(f"Generated {len(result)} predictions")
        logger.info(f"Max user occurrences: {max(user_counts.values())}")
        logger.info(f"Avg user occurrences: {sum(user_counts.values())/len(user_counts):.2f}")
        
        return result


def create_baseline_submission(
    submission_template_path: str,
    users_metadata_path: str,
    output_path: str,
    improved: bool = False
):
    """
    Create baseline submission file
    
    Args:
        submission_template_path: Path to submission.parquet template
        users_metadata_path: Path to users_metadata.parquet
        output_path: Path to save submission
        improved: Use improved baseline with constraints
    """
    logger.info("Creating baseline submission...")
    
    # Load data
    submission = pl.read_parquet(submission_template_path)
    users_metadata = pl.read_parquet(users_metadata_path)
    
    # Create and fit model
    if improved:
        model = ImprovedPopularityBaseline()
    else:
        model = PopularityBaseline()
    
    model.fit(users_metadata)
    
    # Generate predictions
    result = model.predict(submission)
    
    # Save submission
    result.write_parquet(output_path)
    logger.info(f"Submission saved to {output_path}")
    
    return result


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Create baseline submission')
    parser.add_argument(
        '--submission-template',
        type=str,
        default='data/raw/VK-LSVD/submission.parquet',
        help='Path to submission template'
    )
    parser.add_argument(
        '--users-metadata',
        type=str,
        default='data/raw/VK-LSVD/metadata/users_metadata.parquet',
        help='Path to users metadata'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='submissions/baseline_submission.parquet',
        help='Output path for submission'
    )
    parser.add_argument(
        '--improved',
        action='store_true',
        help='Use improved baseline with constraints'
    )
    
    args = parser.parse_args()
    
    create_baseline_submission(
        args.submission_template,
        args.users_metadata,
        args.output,
        args.improved
    )

