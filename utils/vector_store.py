import os
import pandas as pd
import numpy as np
import faiss
import joblib
from sentence_transformers import SentenceTransformer
from pathlib import Path
from typing import List, Tuple, Dict, Any

class VectorStore:
    def __init__(
        self, 
        model_name: str = 'all-MiniLM-L6-v2',
        index_path: str = 'data/processed/vector_index.faiss',
        mapping_path: str = 'data/processed/course_mapping.joblib'
    ):
        self.model_name = model_name
        self.index_path = index_path
        self.mapping_path = mapping_path
        self.model = None
        self.index = None
        self.course_id_to_idx = {}
        self.idx_to_course_id = {}
        
    def _load_model(self):
        if self.model is None:
            self.model = SentenceTransformer(self.model_name)
            
    def build_index(self, courses_df: pd.DataFrame):
        """Build FAISS index from courses dataframe."""
        self._load_model()
        
        # Create text for embedding: Title + Subject + Level
        # This gives the recommender semantic understanding of the course content
        courses_df['combined_text'] = (
            courses_df['title'] + " " + 
            courses_df['subject'] + " " + 
            courses_df['level']
        )
        
        texts = courses_df['combined_text'].tolist()
        course_ids = courses_df['course_id'].astype(str).tolist()
        
        print(f"Generating embeddings for {len(texts)} courses...")
        embeddings = self.model.encode(texts, show_progress_bar=True)
        
        # Normalize for cosine similarity
        faiss.normalize_L2(embeddings)
        
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)  # Inner Product on normalized vectors = Cosine Similarity
        self.index.add(embeddings.astype('float32'))
        
        # Store mappings
        self.course_id_to_idx = {cid: i for i, cid in enumerate(course_ids)}
        self.idx_to_course_id = {i: cid for i, cid in enumerate(course_ids)}
        
        self.save()
        print("Vector index built and saved successfully.")

    def save(self):
        """Save index and mappings to disk."""
        Path(self.index_path).parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, self.index_path)
        joblib.dump({
            'course_id_to_idx': self.course_id_to_idx,
            'idx_to_course_id': self.idx_to_course_id
        }, self.mapping_path)

    def load(self) -> bool:
        """Load index and mappings if they exist."""
        if os.path.exists(self.index_path) and os.path.exists(self.mapping_path):
            self.index = faiss.read_index(self.index_path)
            mapping = joblib.load(self.mapping_path)
            self.course_id_to_idx = mapping['course_id_to_idx']
            self.idx_to_course_id = mapping['idx_to_course_id']
            return True
        return False

    def search_by_id(self, course_id: str, top_n: int = 10) -> List[Tuple[str, float]]:
        """Search for courses similar to a given course ID."""
        if self.index is None and not self.load():
            return []
            
        course_id = str(course_id)
        if course_id not in self.course_id_to_idx:
            return []
            
        idx = self.course_id_to_idx[course_id]
        
        # Get the vector from the index (reconstruct is possible for IndexFlat)
        # However, for normalized CosineSimilarity, we usually search with the vector itself
        query_vector = np.zeros((1, self.index.d), dtype='float32')
        self.index.reconstruct(idx, query_vector[0])
        
        distances, indices = self.index.search(query_vector, top_n + 1)
        
        results = []
        for d, i in zip(distances[0], indices[0]):
            cid = self.idx_to_course_id.get(i)
            if cid and cid != course_id:
                results.append((cid, float(d)))
                
        return results[:top_n]

    def search_by_text(self, text: str, top_n: int = 10) -> List[Tuple[str, float]]:
        """Search for courses similar to a text query."""
        self._load_model()
        if self.index is None and not self.load():
            return []
            
        query_vector = self.model.encode([text])
        faiss.normalize_L2(query_vector)
        
        distances, indices = self.index.search(query_vector.astype('float32'), top_n)
        
        results = []
        for d, i in zip(distances[0], indices[0]):
            cid = self.idx_to_course_id.get(i)
            if cid:
                results.append((cid, float(d)))
                
        return results
