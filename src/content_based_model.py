"""
Content-based recommendation using item embeddings
"""

import polars as pl
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
import logging
from typing import Dict, List, Tuple
from collections import defaultdict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ContentBasedRecommender:
    """
    Content-based recommender using item embeddings
    
    Strategy:
    1. For each test item, find similar items based on content embeddings
    2. Recommend users who liked similar items
    3. Rank users by their affinity to similar content
    """
    
    def __init__(self, embedding_dim: int = 32, n_similar: int = 100):
        self.embedding_dim = embedding_dim
        self.n_similar = n_similar
        self.item_embeddings = None
        self.item_id_to_idx = None
        self.idx_to_item_id = None
        self.user_item_interactions = None
        self.user_statistics = None
        
    def fit(
        self,
        train_interactions: pl.DataFrame,
        item_embeddings: np.ndarray,
        item_ids: np.ndarray,
        users_metadata: pl.DataFrame
    ):
        """
        Fit the content-based model
        
        Args:
            train_interactions: Training interactions (user_id, item_id, reactions)
            item_embeddings: Item content embeddings (N x embedding_dim)
            item_ids: Item IDs corresponding to embeddings
            users_metadata: User metadata with popularity scores
        """
        logger.info("Fitting content-based recommender...")
        
        # Store embeddings
        self.item_embeddings = item_embeddings[:, :self.embedding_dim].astype(np.float32)
        
        # Create item ID mappings
        self.item_id_to_idx = {int(item_id): idx for idx, item_id in enumerate(item_ids)}
        self.idx_to_item_id = {idx: int(item_id) for idx, item_id in enumerate(item_ids)}
        
        logger.info(f"Loaded {len(self.item_embeddings)} item embeddings (dim={self.embedding_dim})")
        
        # Build user-item interaction matrix
        logger.info("Building user-item interactions...")
        self.user_item_interactions = self._build_user_item_map(train_interactions)
        
        # Calculate user statistics
        logger.info("Calculating user statistics...")
        self.user_statistics = self._calculate_user_stats(train_interactions, users_metadata)
        
        logger.info("Content-based model fitted!")
        
    def _build_user_item_map(self, interactions: pl.DataFrame) -> Dict[int, List[Tuple[int, float]]]:
        """
        Build mapping from user_id to list of (item_id, weight)
        Weight based on reaction type
        """
        user_items = defaultdict(list)
        
        # Define reaction weights
        reaction_weights = {
            'like': 1.0,
            'share': 2.0,
            'bookmark': 1.5,
            'open_comments': 0.5,
            'click_on_author': 0.8,
        }
        
        # Process interactions
        for row in interactions.iter_rows(named=True):
            user_id = row['user_id']
            item_id = row['item_id']
            
            # Calculate weight based on reactions
            weight = 0.0
            for reaction, reaction_weight in reaction_weights.items():
                if reaction in row and row[reaction]:
                    weight += reaction_weight
            
            # If no explicit reactions, use time spent as signal
            if weight == 0 and 'timespent' in row:
                weight = min(row['timespent'] / 100.0, 1.0)  # Normalize
            else:
                weight = max(weight, 0.1)  # Minimum weight
            
            user_items[user_id].append((item_id, weight))
        
        return dict(user_items)
    
    def _calculate_user_stats(
        self,
        interactions: pl.DataFrame,
        users_metadata: pl.DataFrame
    ) -> Dict[int, Dict]:
        """Calculate statistics for each user"""
        
        # Count positive interactions per user
        user_stats = {}
        
        # Get user activity counts
        activity = (
            interactions
            .groupby('user_id')
            .agg(pl.count('item_id').alias('n_interactions'))
        )
        
        # Merge with metadata
        stats_df = users_metadata.join(activity, on='user_id', how='left')
        
        for row in stats_df.iter_rows(named=True):
            user_stats[row['user_id']] = {
                'n_interactions': row.get('n_interactions', 0) or 0,
                'popularity_rank': row.get('train_interactions_rank', 999999),
            }
        
        return user_stats
    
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
        logger.info(f"Generating content-based predictions for {len(test_items)} items...")
        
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
        
        logger.info("Predictions generated!")
        return result
    
    def _recommend_for_item(
        self,
        item_id: int,
        n_recommendations: int,
        user_counts: Dict[int, int],
        max_user_occurrences: int
    ) -> List[int]:
        """
        Recommend users for a single item
        
        Strategy:
        1. Find similar items based on content embeddings
        2. Get users who interacted with similar items
        3. Rank users by their affinity score
        """
        
        # Get item embedding
        if item_id not in self.item_id_to_idx:
            # Item not in training set, return popular users
            return self._get_popular_users(n_recommendations, user_counts, max_user_occurrences)
        
        item_idx = self.item_id_to_idx[item_id]
        item_embedding = self.item_embeddings[item_idx:item_idx+1]
        
        # Find similar items
        similarities = cosine_similarity(item_embedding, self.item_embeddings)[0]
        similar_indices = np.argsort(similarities)[::-1][1:self.n_similar+1]  # Exclude self
        similar_item_ids = [self.idx_to_item_id[idx] for idx in similar_indices]
        similar_scores = similarities[similar_indices]
        
        # Collect candidate users from similar items
        candidate_scores = defaultdict(float)
        
        for similar_item_id, similarity in zip(similar_item_ids, similar_scores):
            if similar_item_id in self.user_item_interactions:
                for user_id, weight in self.user_item_interactions[similar_item_id]:
                    # Score = similarity to item * user's interaction weight
                    candidate_scores[user_id] += similarity * weight
        
        # Rank users by score, considering constraints
        ranked_users = sorted(
            candidate_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # Select users respecting max occurrence constraint
        selected_users = []
        for user_id, score in ranked_users:
            if user_counts[user_id] < max_user_occurrences:
                selected_users.append(user_id)
                user_counts[user_id] += 1
                
                if len(selected_users) >= n_recommendations:
                    break
        
        # Fill remaining slots with popular users
        if len(selected_users) < n_recommendations:
            popular_users = self._get_popular_users(
                n_recommendations - len(selected_users),
                user_counts,
                max_user_occurrences,
                exclude=set(selected_users)
            )
            selected_users.extend(popular_users)
        
        return selected_users[:n_recommendations]
    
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
        
        # Sort users by popularity
        sorted_users = sorted(
            self.user_statistics.items(),
            key=lambda x: x[1]['popularity_rank']
        )
        
        users = []
        for user_id, stats in sorted_users:
            if user_id not in exclude and user_counts[user_id] < max_user_occurrences:
                users.append(user_id)
                user_counts[user_id] += 1
                
                if len(users) >= n:
                    break
        
        return users


def load_embeddings(embeddings_path: str, embedding_dim: int = 32) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load item embeddings from .npz file
    
    Returns:
        (item_ids, embeddings)
    """
    logger.info(f"Loading embeddings from {embeddings_path}...")
    
    data = np.load(embeddings_path)
    item_ids = data['item_id']
    embeddings = data['embedding'][:, :embedding_dim]
    
    logger.info(f"Loaded embeddings for {len(item_ids)} items (dim={embedding_dim})")
    
    return item_ids, embeddings


if __name__ == "__main__":
    logger.info("Content-based recommender module")
    logger.info("This module provides content-based recommendations using item embeddings")

