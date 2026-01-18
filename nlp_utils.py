import pickle
import numpy as np
from pathlib import Path

class NLPSearchEngine:
    """
    NLP Search Engine using word embeddings (Skip-gram, GloVe, Gensim).
    Computes dot product similarity between query and corpus.
    """
    
    def __init__(self, pkl_dir='model'):
        """Initialize the search engine by loading pkl files."""
        self.pkl_dir = Path(pkl_dir)
        self.models = {}
        self.current_model = None
        self._load_models()
    
    def _load_models(self):
        """Load all embedding models from pkl files."""
        model_files = {
            'skipgram_positive': 'embed_skipgram_positive.pkl',
            'skipgram_negative': 'embed_skipgram_negative.pkl',
            'glove': 'embed_glove.pkl',
            'gensim': 'model_gensim.pkl'
        }
        
        for model_name, filename in model_files.items():
            filepath = self.pkl_dir / filename
            try:
                with open(filepath, 'rb') as f:
                    self.models[model_name] = pickle.load(f)
                print(f"Loaded {model_name} model from {filename}")
            except FileNotFoundError:
                print(f"Warning: {filename} not found in {self.pkl_dir}")
            except Exception as e:
                print(f"Error loading {filename}: {e}")
        
        if self.models:
            self.current_model = list(self.models.keys())[0]
            print(f"Default model set to: {self.current_model}")
    
    def get_available_models(self):
        """Return list of available model names."""
        return list(self.models.keys())
    
    def set_model(self, model_name):
        """Set the current model to use for similarity search."""
        if model_name in self.models:
            self.current_model = model_name
            return True
        return False
    
    def get_word_embedding(self, word, model_data):
        """
        Get embedding for a single word.
        
        Args:
            word: Input word string
            model_data: The embedding model (dict or gensim model)
        
        Returns:
            Numpy array representing the word embedding, or None if not found
        """
        word = word.lower().strip()
        
        # Handle different model types
        if hasattr(model_data, 'wv'):
            # Gensim Word2Vec model
            if word in model_data.wv:
                return model_data.wv[word]
        elif hasattr(model_data, 'key_to_index'):
            # Gensim KeyedVectors
            if word in model_data.key_to_index:
                return model_data[word]
        elif isinstance(model_data, dict):
            # Dictionary-based embeddings (Skip-gram, GloVe)
            if word in model_data:
                return np.array(model_data[word])
        
        return None
    
    def get_embedding_dimension(self, model_data):
        """Get the embedding dimension from a model."""
        if hasattr(model_data, 'wv'):
            return model_data.wv.vector_size
        elif hasattr(model_data, 'vector_size'):
            return model_data.vector_size
        elif isinstance(model_data, dict) and len(model_data) > 0:
            first_val = next(iter(model_data.values()))
            return len(first_val) if hasattr(first_val, '__len__') else 100
        return 100
    
    def compute_dot_product_similarity(self, vec1, vec2):
        """
        Compute normalized dot product (cosine) similarity between two vectors.
        
        Args:
            vec1: First embedding vector
            vec2: Second embedding vector
        
        Returns:
            Similarity score between -1 and 1
        """
        if vec1 is None or vec2 is None:
            return 0.0
        
        # Normalize vectors
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        vec1_normalized = vec1 / norm1
        vec2_normalized = vec2 / norm2
        
        # Dot product of normalized vectors = cosine similarity
        return float(np.dot(vec1_normalized, vec2_normalized))
    
    def search_wordsim(self, query, word_pairs, top_n=10, model_name=None):
        """
        Search for the top N most similar word pairs to the query.
        Uses dot product similarity with the embedding models.
        
        Args:
            query: Search query (word or phrase)
            word_pairs: List of dicts with 'word1', 'word2', 'human_score'
            top_n: Number of top results to return (default: 10)
            model_name: Which model to use (optional)
        
        Returns:
            List of dictionaries containing word pair info and similarity scores
        """
        # Select model
        if model_name and model_name in self.models:
            model = self.models[model_name]
        elif self.current_model:
            model = self.models[self.current_model]
            model_name = self.current_model
        else:
            raise ValueError("No models loaded. Please ensure pkl files exist in model/")
        
        # Get query word embedding (use first word if multiple)
        query_words = query.lower().split()
        query_embedding = None
        
        for word in query_words:
            embedding = self.get_word_embedding(word, model)
            if embedding is not None:
                if query_embedding is None:
                    query_embedding = embedding
                else:
                    query_embedding = (query_embedding + embedding) / 2
                break
        
        if query_embedding is None:
            # Try to find partial matches in the word pairs
            results = []
            for pair in word_pairs:
                if any(q in pair['word1'].lower() or q in pair['word2'].lower() for q in query_words):
                    results.append({
                        'rank': len(results) + 1,
                        'word1': pair['word1'],
                        'word2': pair['word2'],
                        'human_score': pair['human_score'],
                        'similarity_score': 0.0,
                        'model': model_name,
                        'note': 'Query word not in vocabulary - showing text matches'
                    })
            return results[:top_n] if results else []
        
        # Compute similarity for each word pair
        pair_scores = []
        
        for pair in word_pairs:
            word1_emb = self.get_word_embedding(pair['word1'], model)
            word2_emb = self.get_word_embedding(pair['word2'], model)
            
            # Compute similarity between query and each word in the pair
            sim1 = self.compute_dot_product_similarity(query_embedding, word1_emb)
            sim2 = self.compute_dot_product_similarity(query_embedding, word2_emb)
            
            # Use the max similarity as the pair's relevance score
            pair_similarity = max(sim1, sim2)
            
            # Also compute similarity between the two words in the pair
            word_pair_similarity = self.compute_dot_product_similarity(word1_emb, word2_emb)
            
            pair_scores.append({
                'word1': pair['word1'],
                'word2': pair['word2'],
                'human_score': pair['human_score'],
                'similarity_score': round(pair_similarity, 4),
                'word_pair_similarity': round(word_pair_similarity, 4),
                'model': model_name
            })
        
        # Sort by similarity score (descending)
        pair_scores.sort(key=lambda x: x['similarity_score'], reverse=True)
        
        # Add rank and return top N
        results = []
        for i, item in enumerate(pair_scores[:top_n]):
            item['rank'] = i + 1
            results.append(item)
        
        return results
