"""
Data loading and preprocessing module for VK RecSys Challenge LSVD
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VKLSVDDataLoader:
    """
    Data loader for VK-LSVD dataset
    Handles loading, preprocessing, and feature extraction
    """
    
    def __init__(self, data_dir: str = "data/raw"):
        self.data_dir = Path(data_dir)
        self.interactions = None
        self.clips = None
        self.users = None
        self.test_clips = None
        
    def load_data(self) -> Dict[str, pd.DataFrame]:
        """
        Load all dataset files
        
        Expected files:
        - train_interactions.csv: user-clip interactions with reactions
        - test_clips.csv: clips for which we need to predict users
        - clips_info.csv (optional): metadata about clips
        - users_info.csv (optional): metadata about users
        """
        logger.info("Loading dataset...")
        
        data = {}
        
        # Load training interactions
        train_path = self.data_dir / "train_interactions.csv"
        if train_path.exists():
            logger.info(f"Loading training interactions from {train_path}")
            self.interactions = pd.read_csv(train_path)
            data['interactions'] = self.interactions
            logger.info(f"Loaded {len(self.interactions)} interactions")
        else:
            logger.warning(f"Training file not found: {train_path}")
            logger.info("Please download the dataset from ODS.AI competition page")
            logger.info("Dataset section: https://ods.ai/competitions/vkrecsyschallengelsvd")
            
        # Load test clips
        test_path = self.data_dir / "test_clips.csv"
        if test_path.exists():
            logger.info(f"Loading test clips from {test_path}")
            self.test_clips = pd.read_csv(test_path)
            data['test_clips'] = self.test_clips
            logger.info(f"Loaded {len(self.test_clips)} test clips")
        else:
            logger.warning(f"Test file not found: {test_path}")
            
        # Load optional metadata
        clips_info_path = self.data_dir / "clips_info.csv"
        if clips_info_path.exists():
            logger.info(f"Loading clips metadata from {clips_info_path}")
            self.clips = pd.read_csv(clips_info_path)
            data['clips'] = self.clips
            
        users_info_path = self.data_dir / "users_info.csv"
        if users_info_path.exists():
            logger.info(f"Loading users metadata from {users_info_path}")
            self.users = pd.read_csv(users_info_path)
            data['users'] = self.users
            
        return data
    
    def get_interactions_matrix(self) -> Tuple[np.ndarray, Dict, Dict]:
        """
        Create user-clip interaction matrix
        Returns: (matrix, user_to_idx, clip_to_idx)
        """
        if self.interactions is None:
            raise ValueError("Interactions not loaded. Call load_data() first")
            
        # Create mappings
        unique_users = self.interactions['user_id'].unique()
        unique_clips = self.interactions['clip_id'].unique()
        
        user_to_idx = {user: idx for idx, user in enumerate(unique_users)}
        clip_to_idx = {clip: idx for idx, clip in enumerate(unique_clips)}
        
        # Create matrix
        n_users = len(unique_users)
        n_clips = len(unique_clips)
        matrix = np.zeros((n_users, n_clips))
        
        for _, row in self.interactions.iterrows():
            user_idx = user_to_idx[row['user_id']]
            clip_idx = clip_to_idx[row['clip_id']]
            # Weight positive reactions
            if 'reaction' in row:
                matrix[user_idx, clip_idx] = self._get_reaction_weight(row['reaction'])
            else:
                matrix[user_idx, clip_idx] = 1.0
                
        return matrix, user_to_idx, clip_to_idx
    
    def _get_reaction_weight(self, reaction: str) -> float:
        """
        Convert reaction type to weight
        Positive reactions: like, share, bookmark, open_comments, click_on_author
        """
        positive_reactions = {
            'like': 1.0,
            'share': 1.5,
            'bookmark': 1.3,
            'open_comments': 0.8,
            'click_on_author': 0.9
        }
        return positive_reactions.get(reaction, 0.5)
    
    def get_user_statistics(self) -> pd.DataFrame:
        """Calculate statistics for each user"""
        if self.interactions is None:
            raise ValueError("Interactions not loaded")
            
        user_stats = self.interactions.groupby('user_id').agg({
            'clip_id': 'count',
            'user_id': 'first'
        }).rename(columns={'clip_id': 'n_interactions'})
        
        return user_stats
    
    def get_clip_statistics(self) -> pd.DataFrame:
        """Calculate statistics for each clip"""
        if self.interactions is None:
            raise ValueError("Interactions not loaded")
            
        clip_stats = self.interactions.groupby('clip_id').agg({
            'user_id': 'count',
            'clip_id': 'first'
        }).rename(columns={'user_id': 'n_interactions'})
        
        return clip_stats


def download_instructions():
    """Print instructions for downloading the dataset"""
    print("=" * 80)
    print("VK RecSys Challenge LSVD - Dataset Download Instructions")
    print("=" * 80)
    print()
    print("To participate in the competition, you need to:")
    print()
    print("1. Visit the competition page:")
    print("   https://ods.ai/competitions/vkrecsyschallengelsvd")
    print()
    print("2. Register for the competition by clicking 'Участвовать' (Join)")
    print()
    print("3. Go to the 'DataSet' tab to download the data files")
    print()
    print("4. Download all files and place them in: data/raw/")
    print()
    print("Expected files:")
    print("   - train_interactions.csv (or .parquet)")
    print("   - test_clips.csv")
    print("   - clips_info.csv (if available)")
    print("   - users_info.csv (if available)")
    print("   - sample_submission.csv (submission format example)")
    print()
    print("=" * 80)


if __name__ == "__main__":
    # Show download instructions
    download_instructions()
    
    # Try to load data
    loader = VKLSVDDataLoader()
    data = loader.load_data()
    
    if data:
        print("\nDataset loaded successfully!")
        print(f"Available data: {list(data.keys())}")
    else:
        print("\nNo data files found. Please follow the instructions above.")

