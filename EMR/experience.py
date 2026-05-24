from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import json
import pickle
import os
from EMR.api_backend import APIBackend
import logging
import numpy as np

# Lazy import of FlagModel (to avoid errors when FlagEmbedding is not installed)
try:
    from FlagEmbedding import FlagModel
    FLAGEMBEDDING_AVAILABLE = True
except ImportError:
    FLAGEMBEDDING_AVAILABLE = False
    FlagModel = None


class ExperienceLibrary:
    """
    Experience library supports hierarchical storage and golden/warning dual zones
    
    Hierarchical structure:
    - principle: high-level strategic principles (stable, abstract)
    - pattern: mid-level reasoning patterns (reusable)
    - case: low-level factual instances (concrete, contextualized)
    
    Zone structure:
    - golden: successful experiences (correct reasoning paths)
    - warning: failure lessons (incorrect reasoning paths)
    """

    def __init__(self, flag_model: Optional[FlagModel] = None):
        self.flag_model = flag_model
        
        # ==================== Golden Zone (Successful Experience) ====================
        # High-level: Principles / Strategies
        self.golden_principle: List[str] = []
        self.golden_principle_embeddings: List[np.ndarray] = []
        
        # Mid-level: Reasoning / Decision Patterns
        self.golden_pattern: List[str] = []
        self.golden_pattern_embeddings: List[np.ndarray] = []
        
        # Low-level: Specific Cases / Facts
        self.golden_case: List[str] = []
        self.golden_case_embeddings: List[np.ndarray] = []

        # ==================== Warning Zone (Failure Lessons) ====================
        # High-level: Principles / Strategies
        self.warning_principle: List[str] = []
        self.warning_principle_embeddings: List[np.ndarray] = []
        
        # Mid-level: Reasoning / Decision Patterns
        self.warning_pattern: List[str] = []
        self.warning_pattern_embeddings: List[np.ndarray] = []
        
        # Low-level: Specific Cases / Facts
        self.warning_case: List[str] = []
        self.warning_case_embeddings: List[np.ndarray] = []

    def _encode(self, text: str) -> Optional[np.ndarray]:
        """Encode text into vector"""
        if self.flag_model is None or not FLAGEMBEDDING_AVAILABLE:
            return None
        try:
            embedding = self.flag_model.encode([text])
            return embedding[0]  # Return the first (and only) vector
        except Exception as e:
            logging.warning(f"Failed to encode text: {e}")
            return None

    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Compute cosine similarity between two vectors"""
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return float(np.dot(vec1, vec2) / (norm1 * norm2))

    def _is_duplicate(self, new_embedding: Optional[np.ndarray], 
                      existing_embeddings: List[np.ndarray], 
                      threshold: float = 0.98) -> bool:
        """Check if new embedding duplicates existing ones (similarity > threshold)"""
        if new_embedding is None:
            return False  # Default to not duplicate when encoding fails
        for emb in existing_embeddings:
            if emb is not None:
                sim = self._cosine_similarity(new_embedding, emb)
                if sim > threshold:
                    return True
        return False

    def _add_item(self, text: str, text_list: List[str], 
                  embedding_list: List[np.ndarray], item_type: str) -> bool:
        """
        Generic method: add experience item (after duplicate check)
        
        Args:
            text: experience text
            text_list: corresponding experience text list
            embedding_list: corresponding embedding list
            item_type: experience type name (for logging)
        
        Returns:
            bool: whether successfully added
        """
        embedding = self._encode(text)
        if self._is_duplicate(embedding, embedding_list):
            logging.info(f"{item_type} skipped (similarity > 0.98): {text[:50]}...")
            return False
        text_list.append(text)
        embedding_list.append(embedding)
        return True

    # ==================== Golden Zone Add Methods ====================
    def add_golden_principle(self, p: str) -> bool:
        """Add successful experience - principle, skip if semantic similarity > 0.98"""
        return self._add_item(p, self.golden_principle, self.golden_principle_embeddings, "Golden Principle")

    def add_golden_pattern(self, p: str) -> bool:
        """Add successful experience - pattern, skip if semantic similarity > 0.98"""
        return self._add_item(p, self.golden_pattern, self.golden_pattern_embeddings, "Golden Pattern")

    def add_golden_case(self, c: str) -> bool:
        """Add successful case, skip if semantic similarity > 0.98"""
        return self._add_item(c, self.golden_case, self.golden_case_embeddings, "Golden Case")

    # ==================== Warning Zone Add Methods ====================
    def add_warning_principle(self, p: str) -> bool:
        """Add failure lesson - principle, skip if semantic similarity > 0.98"""
        return self._add_item(p, self.warning_principle, self.warning_principle_embeddings, "Warning Principle")

    def add_warning_pattern(self, p: str) -> bool:
        """Add failure lesson - pattern, skip if semantic similarity > 0.98"""
        return self._add_item(p, self.warning_pattern, self.warning_pattern_embeddings, "Warning Pattern")

    def add_warning_case(self, c: str) -> bool:
        """Add failure case, skip if semantic similarity > 0.98"""
        return self._add_item(c, self.warning_case, self.warning_case_embeddings, "Warning Case")

    # ==================== Generic Add Methods (Auto-select Zone) ====================
    def add_principle(self, p: str, exp_type: str = "golden") -> bool:
        """Add principle experience, auto-select zone by type"""
        if exp_type == "golden":
            return self.add_golden_principle(p)
        elif exp_type == "warning":
            return self.add_warning_principle(p)
        else:
            logging.warning(f"Unknown experience type: {exp_type}, defaulting to golden")
            return self.add_golden_principle(p)

    def add_pattern(self, p: str, exp_type: str = "golden") -> bool:
        """Add pattern experience, auto-select zone by type"""
        if exp_type == "golden":
            return self.add_golden_pattern(p)
        elif exp_type == "warning":
            return self.add_warning_pattern(p)
        else:
            logging.warning(f"Unknown experience type: {exp_type}, defaulting to golden")
            return self.add_golden_pattern(p)

    def add_case(self, c: str, exp_type: str = "golden") -> bool:
        """Add case experience, auto-select zone by type"""
        if exp_type == "golden":
            return self.add_golden_case(c)
        elif exp_type == "warning":
            return self.add_warning_case(c)
        else:
            logging.warning(f"Unknown experience type: {exp_type}, defaulting to golden")
            return self.add_golden_case(c)

    def to_dict(self) -> Dict[str, Any]:
        """Export as dictionary format"""
        return {
            "golden": {
                "principle": self.golden_principle,
                "pattern": self.golden_pattern,
                "case": self.golden_case,
            },
            "warning": {
                "principle": self.warning_principle,
                "pattern": self.warning_pattern,
                "case": self.warning_case,
            }
        }

    def _retrieve_top_k(self, query: str, text_list: List[str],
                        embedding_list: List[np.ndarray], k: int = 3,
                        threshold: float = 0.0) -> List[Dict[str, Any]]:
        """
        Generic retrieval method: retrieve top-k most similar experiences to query
        
        Args:
            query: query text
            text_list: experience text list
            embedding_list: experience embedding list
            k: number of most similar experiences to return
            threshold: similarity threshold, results below this value are filtered
        
        Returns:
            retrieval result list, each entry contains text and score
        """
        if len(text_list) == 0 or len(embedding_list) == 0:
            return []
        
        # Encode query
        query_embedding = self._encode(query)
        if query_embedding is None:
            return []
        
        # Compute similarity with all experiences
        similarities = []
        for emb in embedding_list:
            if emb is not None:
                sim = self._cosine_similarity(query_embedding, emb)
                similarities.append(sim)
            else:
                similarities.append(0.0)
        
        # Sort by similarity in descending order
        indexed_sims = list(enumerate(similarities))
        indexed_sims.sort(key=lambda x: x[1], reverse=True)
        
        # Collect results
        results = []
        for idx, score in indexed_sims[:k]:
            if score >= threshold:
                results.append({
                    "text": text_list[idx],
                    "score": float(score)
                })
        
        return results

    # ==================== Golden Zone Retrieval Methods ====================
    def retrieve_golden_principles(self, query: str, k: int = 3, threshold: float = 0.0) -> List[Dict[str, Any]]:
        """Retrieve principles from Golden zone"""
        return self._retrieve_top_k(query, self.golden_principle, self.golden_principle_embeddings, k, threshold)

    def retrieve_golden_patterns(self, query: str, k: int = 3, threshold: float = 0.0) -> List[Dict[str, Any]]:
        """Retrieve patterns from Golden zone"""
        return self._retrieve_top_k(query, self.golden_pattern, self.golden_pattern_embeddings, k, threshold)

    def retrieve_golden_cases(self, query: str, k: int = 3, threshold: float = 0.0) -> List[Dict[str, Any]]:
        """Retrieve cases from Golden zone"""
        return self._retrieve_top_k(query, self.golden_case, self.golden_case_embeddings, k, threshold)

    # ==================== Warning Zone Retrieval Methods ====================
    def retrieve_warning_principles(self, query: str, k: int = 3, threshold: float = 0.0) -> List[Dict[str, Any]]:
        """Retrieve principles from Warning zone"""
        return self._retrieve_top_k(query, self.warning_principle, self.warning_principle_embeddings, k, threshold)

    def retrieve_warning_patterns(self, query: str, k: int = 3, threshold: float = 0.0) -> List[Dict[str, Any]]:
        """Retrieve patterns from Warning zone"""
        return self._retrieve_top_k(query, self.warning_pattern, self.warning_pattern_embeddings, k, threshold)

    def retrieve_warning_cases(self, query: str, k: int = 3, threshold: float = 0.0) -> List[Dict[str, Any]]:
        """Retrieve cases from Warning zone"""
        return self._retrieve_top_k(query, self.warning_case, self.warning_case_embeddings, k, threshold)

    # ==================== Unified Retrieval Methods (Retrieve both zones) ====================
    def retrieve_principles(self, query: str, k: int = 3, threshold: float = 0.0) -> Dict[str, List[Dict[str, Any]]]:
        """
        Retrieve principles from all zones
        
        Returns:
            Dict with 'golden' and 'warning' keys
        """
        return {
            "golden": self.retrieve_golden_principles(query, k, threshold),
            "warning": self.retrieve_warning_principles(query, k, threshold)
        }

    def retrieve_patterns(self, query: str, k: int = 3, threshold: float = 0.0) -> Dict[str, List[Dict[str, Any]]]:
        """
        Retrieve patterns from all zones
        
        Returns:
            Dict with 'golden' and 'warning' keys
        """
        return {
            "golden": self.retrieve_golden_patterns(query, k, threshold),
            "warning": self.retrieve_warning_patterns(query, k, threshold)
        }

    def retrieve_cases(self, query: str, k: int = 3, threshold: float = 0.0) -> Dict[str, List[Dict[str, Any]]]:
        """
        Retrieve cases from all zones
        
        Returns:
            Dict with 'golden' and 'warning' keys
        """
        return {
            "golden": self.retrieve_golden_cases(query, k, threshold),
            "warning": self.retrieve_warning_cases(query, k, threshold)
        }

    # ==================== Hierarchical Retrieval Methods (Retrieve all levels) ====================
    def retrieve_all_levels(self, query: str, k: int = 3, threshold: float = 0.0) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
        """
        Retrieve experiences from all zones and levels
        
        Returns:
            Dict structure: {exp_type: {level: [experiences]}}
        """
        return {
            "golden": {
                "principle": self.retrieve_golden_principles(query, k, threshold),
                "pattern": self.retrieve_golden_patterns(query, k, threshold),
                "case": self.retrieve_golden_cases(query, k, threshold),
            },
            "warning": {
                "principle": self.retrieve_warning_principles(query, k, threshold),
                "pattern": self.retrieve_warning_patterns(query, k, threshold),
                "case": self.retrieve_warning_cases(query, k, threshold),
            }
        }

    def save(self, save_path: str) -> bool:
        """
        Save experience library to file
        
        Args:
            save_path: save path
        
        Returns:
            bool: whether successfully saved
        """
        try:
            data = {
                # Golden zone
                'golden_principle': self.golden_principle,
                'golden_pattern': self.golden_pattern,
                'golden_case': self.golden_case,
                'golden_principle_embeddings': self.golden_principle_embeddings,
                'golden_pattern_embeddings': self.golden_pattern_embeddings,
                'golden_case_embeddings': self.golden_case_embeddings,
                # Warning zone
                'warning_principle': self.warning_principle,
                'warning_pattern': self.warning_pattern,
                'warning_case': self.warning_case,
                'warning_principle_embeddings': self.warning_principle_embeddings,
                'warning_pattern_embeddings': self.warning_pattern_embeddings,
                'warning_case_embeddings': self.warning_case_embeddings,
            }
            
            # Ensure directory exists
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
            
            with open(save_path, 'wb') as f:
                pickle.dump(data, f)
            
            logging.info(f"💾 Experience library saved to {save_path}")
            logging.info(f"   • Golden Principles: {len(self.golden_principle)}")
            logging.info(f"   • Golden Patterns: {len(self.golden_pattern)}")
            logging.info(f"   • Golden Cases: {len(self.golden_case)}")
            logging.info(f"   • Warning Principles: {len(self.warning_principle)}")
            logging.info(f"   • Warning Patterns: {len(self.warning_pattern)}")
            logging.info(f"   • Warning Cases: {len(self.warning_case)}")
            return True
        except Exception as e:
            logging.error(f"❌ Failed to save experience library: {e}")
            return False

    def load(self, load_path: str) -> bool:
        """
        Load experience library from file
        
        Args:
            load_path: load path
        
        Returns:
            bool: whether successfully loaded
        """
        try:
            if not os.path.exists(load_path):
                logging.info(f"⚠️ Experience file not found: {load_path}, will create new")
                return False
            
            with open(load_path, 'rb') as f:
                data = pickle.load(f)
            
            # Golden zone
            self.golden_principle = data.get('golden_principle', [])
            self.golden_pattern = data.get('golden_pattern', [])
            self.golden_case = data.get('golden_case', [])
            self.golden_principle_embeddings = data.get('golden_principle_embeddings', [])
            self.golden_pattern_embeddings = data.get('golden_pattern_embeddings', [])
            self.golden_case_embeddings = data.get('golden_case_embeddings', [])
            
            # Warning zone
            self.warning_principle = data.get('warning_principle', [])
            self.warning_pattern = data.get('warning_pattern', [])
            self.warning_case = data.get('warning_case', [])
            self.warning_principle_embeddings = data.get('warning_principle_embeddings', [])
            self.warning_pattern_embeddings = data.get('warning_pattern_embeddings', [])
            self.warning_case_embeddings = data.get('warning_case_embeddings', [])
            
            logging.info(f"📂 Experience library loaded from {load_path}")
            logging.info(f"   • Golden Principles: {len(self.golden_principle)}")
            logging.info(f"   • Golden Patterns: {len(self.golden_pattern)}")
            logging.info(f"   • Golden Cases: {len(self.golden_case)}")
            logging.info(f"   • Warning Principles: {len(self.warning_principle)}")
            logging.info(f"   • Warning Patterns: {len(self.warning_pattern)}")
            logging.info(f"   • Warning Cases: {len(self.warning_case)}")
            return True
        except Exception as e:
            logging.error(f"❌ Failed to load experience library: {e}")
            return False

    @classmethod
    def from_file(cls, load_path: str, flag_model: Optional[FlagModel] = None):
        """
        Create ExperienceLibrary instance from file
        
        Args:
            load_path: experience file path
            flag_model: FlagModel instance (for encoding new experiences)
        
        Returns:
            ExperienceLibrary: loaded experience library instance (returns empty instance if file does not exist)
        """
        instance = cls(flag_model)
        
        if os.path.exists(load_path) and os.path.getsize(load_path) > 0:
            instance.load(load_path)
        else:
            logging.info(f"🆕 Creating new experience library (file not found or empty: {load_path})")
        
        return instance

    def export_json(self, json_path: str) -> bool:
        """
        Export experience library as JSON format (plain text, easy to view)
        Note: JSON file does not contain embeddings, only text content
        
        Args:
            json_path: JSON file save path
        
        Returns:
            bool: whether successfully exported
        """
        try:
            data = {
                "metadata": {
                    "golden_principles": len(self.golden_principle),
                    "golden_patterns": len(self.golden_pattern),
                    "golden_cases": len(self.golden_case),
                    "warning_principles": len(self.warning_principle),
                    "warning_patterns": len(self.warning_pattern),
                    "warning_cases": len(self.warning_case),
                    "description": "Experience Library - Medical Experience Library (Golden/Warning Dual Zone)"
                },
                "golden": {
                    "principles": [
                        {"id": i + 1, "text": text, "level": "high"}
                        for i, text in enumerate(self.golden_principle)
                    ],
                    "patterns": [
                        {"id": i + 1, "text": text, "level": "mid"}
                        for i, text in enumerate(self.golden_pattern)
                    ],
                    "cases": [
                        {"id": i + 1, "text": text, "level": "low"}
                        for i, text in enumerate(self.golden_case)
                    ]
                },
                "warning": {
                    "principles": [
                        {"id": i + 1, "text": text, "level": "high"}
                        for i, text in enumerate(self.warning_principle)
                    ],
                    "patterns": [
                        {"id": i + 1, "text": text, "level": "mid"}
                        for i, text in enumerate(self.warning_pattern)
                    ],
                    "cases": [
                        {"id": i + 1, "text": text, "level": "low"}
                        for i, text in enumerate(self.warning_case)
                    ]
                }
            }
            
            # Ensure directory exists
            os.makedirs(os.path.dirname(json_path) if os.path.dirname(json_path) else '.', exist_ok=True)
            
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            
            logging.info(f"📄 Experience library exported to JSON: {json_path}")
            return True
        except Exception as e:
            logging.error(f"❌ Failed to export JSON: {e}")
            return False


@dataclass
class Experience:
    """
    Experiences collected during a single reasoning process
    Contains two categories: golden (successful experience) and warning (failure lessons)
    """
    golden: List[str] = field(default_factory=list)
    warning: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "golden": self.golden,
            "warning": self.warning
        }
