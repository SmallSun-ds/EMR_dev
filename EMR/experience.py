from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import json
import pickle
import os
import logging
import numpy as np
from EMR.api_backend import APIBackend

# 配置日志格式
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %((levelname)s)s - %(message)s')

# Lazy import of FlagModel (to avoid errors when FlagEmbedding is not installed)
try:
    from FlagEmbedding import FlagModel
    FLAGEMBEDDING_AVAILABLE = True
except ImportError:
    FLAGEMBEDDING_AVAILABLE = False
    FlagModel = None


@dataclass
class Experience:
    """
    Experiences collected during a single reasoning process.
    Contains two categories: golden (successful experience) and warning (failure lessons).
    """
    golden: List[str] = field(default_factory=list)
    warning: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert experience lists to a standard dictionary format."""
        return {
            "golden": self.golden,
            "warning": self.warning
        }


class ExperienceLibrary:
    """
    Experience library supports hierarchical storage and golden/warning dual zones.
    
    Hierarchical structure:
    - principle: high-level strategic principles (stable, abstract)
    - pattern: mid-level reasoning patterns (reusable)
    - case: low-level factual instances (concrete, contextualized)
    
    Zone structure:
    - golden: successful experiences (correct reasoning paths)
    - warning: failure lessons (incorrect reasoning paths)
    
    Update Mechanism:
    - Supports two dynamic modes toggled via `update_mode`:
      1. "llm": Explores semantic overlap and uses an LLM-based agent to execute 
               iterative consolidation (MERGE / DISCARD / OVERRIDE).
      2. "semantic": Budget-friendly mode executing pure embedding distance deduplication.
    """

    def __init__(self, flag_model: Optional[FlagModel] = None, api_backend: Optional[APIBackend] = None, update_mode: str = "llm"):
        """
        Initialize the experience library with necessary models, API backends and modes.
        """
        self.flag_model = flag_model
        # 如果未传入 backend，自动实例化默认的 APIBackend
        self.api_backend = api_backend if api_backend else APIBackend()
        self.update_mode = update_mode  # "llm" 或 "semantic"
        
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
        """Encode clinical text into a dense vector embedding."""
        if self.flag_model is None or not FLAGEMBEDDING_AVAILABLE:
            return None
        try:
            embedding = self.flag_model.encode([text])
            return embedding[0]  # Return the first (and only) vector
        except Exception as e:
            logging.warning(f"Failed to encode text: {e}")
            return None

    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Compute the cosine similarity between two dense embedding vectors."""
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return float(np.dot(vec1, vec2) / (norm1 * norm2))

    def _find_similar_indices(self, new_embedding: Optional[np.ndarray], 
                               existing_embeddings: List[np.ndarray], 
                               threshold: float = 0.82) -> List[int]:
        """Find indices of existing memories that exhibit semantic similarity above threshold."""
        if new_embedding is None:
            return []
        similar_indices = []
        for idx, emb in enumerate(existing_embeddings):
            if emb is not None:
                sim = self._cosine_similarity(new_embedding, emb)
                if sim >= threshold:
                    similar_indices.append(idx)
        return similar_indices

    def _llm_consolidate(self, new_text: str, candidate_text: str, item_type: str) -> Dict[str, Any]:
        """
        Invoke the LLM critique agent to determine whether to Merge, Discard, or Override 
        the incoming clinical experience item against an existing library record.
        """
        prompt = f"""You are an expert medical knowledge engineer reviewing a dynamic memory library for a clinical multi-agent system.
Your task is to consolidate an incoming experience item with an existing entry in the library to prevent data redundancy and maintain high clinical insights.

[Memory Category] {item_type}

[Existing Knowledge Entry]
"{candidate_text}"

[Incoming Experience Item]
"{new_text}"

Analyze their relationship carefully and select exactly ONE action from the following three choices:
1. "DISCARD": The incoming item is completely redundant or yields no supplementary medical insights over the existing entry.
2. "OVERRIDE": The incoming item is a significantly better, more accurate, or corrected formulation of the clinical reasoning logic.
3. "MERGE": Both contain distinct complementary insights. Synthesize them into a single, unified, concise medical guideline.

You must respond in strict JSON format with no markdown wrappers outside the object block:
{{
    "action": "DISCARD" | "OVERRIDE" | "MERGE",
    "merged_text": "Synthesized guideline text goes here, leave blank if DISCARD or OVERRIDE",
    "rationale": "Brief scientific justification for this choice"
}}
"""
        try:
            # 调用 API 接口
            response_text = self.api_backend.send_request(prompt)
            
            # 清理潜在的 markdown json 代码块标记
            if "```json" in response_text:
                response_text = response_text.split("```json")[1].split("```")[0].strip()
            elif "```" in response_text:
                response_text = response_text.split("```")[1].split("```")[0].strip()
                
            return json.loads(response_text.strip())
        except Exception as e:
            logging.error(f"LLM Consolidation failed due to parsing or API error: {e}. Defaulting to Fallback MERGE.")
            return {
                "action": "MERGE",
                "merged_text": f"{candidate_text}\n{new_text}",
                "rationale": "Fallback executed due to framework API timeout or parsing error."
            }

    def _add_item(self, text: str, text_list: List[str], 
                  embedding_list: List[np.ndarray], item_type: str) -> bool:
        """
        Core implementation of experience insertion. Handles dual update strategies:
        - Mode 1: Embedding-based deduplication (threshold = 0.95).
        - Mode 2: LLM-based iterative consolidation (Merge/Discard/Override).
        """
        embedding = self._encode(text)

        # -------------------- Mode 1: Pure Semantic Deduplication --------------------
        if self.update_mode == "semantic":
            for emb in embedding_list:
                if emb is not None and self._cosine_similarity(embedding, emb) > 0.95:
                    logging.info(f"[Semantic Mode] {item_type} skipped (Similarity > 0.95): {text[:40]}...")
                    return False
            text_list.append(text)
            embedding_list.append(embedding)
            logging.info(f"[Semantic Mode] Successfully added new {item_type}.")
            return True

        # -------------------- Mode 2: LLM-Based Consolidation --------------------
        else:
            # 1. 向量粗筛：拉出语义空间有潜在交集或冲突的项 (使用宽松阈值 0.82)
            similar_indices = self._find_similar_indices(embedding, embedding_list, threshold=0.82)
            
            if not similar_indices:
                # 语义完全不冲突，作为全新的孤立知识直接入库
                text_list.append(text)
                embedding_list.append(embedding)
                logging.info(f"[LLM Mode] Added unique {item_type} directly into pool.")
                return True
            
            # 2. 如果存在交集，抽取相似度最高的一项进入 LLM 决策沙盒进行动态博弈
            best_match_idx = similar_indices[0]
            existing_text = text_list[best_match_idx]
            
            decision = self._llm_consolidate(text, existing_text, item_type)
            action = decision.get("action", "MERGE").upper()
            rationale = decision.get("rationale", "No reason provided.")
            
            if action == "DISCARD":
                logging.info(f"[LLM Update] Action: DISCARD {item_type}. Rationale: {rationale}")
                return False
                
            elif action == "OVERRIDE":
                logging.info(f"[LLM Update] Action: OVERRIDE {item_type} at index {best_match_idx}. Rationale: {rationale}")
                text_list[best_match_idx] = text
                embedding_list[best_match_idx] = embedding
                return True
                
            elif action == "MERGE":
                merged_text = decision.get("merged_text", f"{existing_text}\n{text}")
                logging.info(f"[LLM Update] Action: MERGE {item_type} at index {best_match_idx}. Rationale: {rationale}")
                text_list[best_match_idx] = merged_text
                embedding_list[best_match_idx] = self._encode(merged_text)
                return True
                
            return False

    # ==================== Golden Zone Add Methods ====================
    def add_golden_principle(self, p: str) -> bool:
        """Add successful experience - principle level."""
        return self._add_item(p, self.golden_principle, self.golden_principle_embeddings, "Golden Principle")

    def add_golden_pattern(self, p: str) -> bool:
        """Add successful experience - pattern level."""
        return self._add_item(p, self.golden_pattern, self.golden_pattern_embeddings, "Golden Pattern")

    def add_golden_case(self, c: str) -> bool:
        """Add successful experience - case level."""
        return self._add_item(c, self.golden_case, self.golden_case_embeddings, "Golden Case")

    # ==================== Warning Zone Add Methods ====================
    def add_warning_principle(self, p: str) -> bool:
        """Add failure lesson - principle level."""
        return self._add_item(p, self.warning_principle, self.warning_principle_embeddings, "Warning Principle")

    def add_warning_pattern(self, p: str) -> bool:
        """Add failure lesson - pattern level."""
        return self._add_item(p, self.warning_pattern, self.warning_pattern_embeddings, "Warning Pattern")

    def add_warning_case(self, c: str) -> bool:
        """Add failure lesson - case level."""
        return self._add_item(c, self.warning_case, self.warning_case_embeddings, "Warning Case")

    # ==================== Unified Interface for Adding ====================
    def add_principle(self, p: str, exp_type: str = "golden") -> bool:
        """Route to add a strategic principle based on experience zone."""
        if exp_type == "golden":
            return self.add_golden_principle(p)
        elif exp_type == "warning":
            return self.add_warning_principle(p)
        else:
            logging.warning(f"Unknown type: {exp_type}, routing to golden zone.")
            return self.add_golden_principle(p)

    def add_pattern(self, p: str, exp_type: str = "golden") -> bool:
        """Route to add a reasoning pattern based on experience zone."""
        if exp_type == "golden":
            return self.add_golden_pattern(p)
        elif exp_type == "warning":
            return self.add_warning_pattern(p)
        else:
            logging.warning(f"Unknown type: {exp_type}, routing to golden zone.")
            return self.add_golden_pattern(p)

    def add_case(self, c: str, exp_type: str = "golden") -> bool:
        """Route to add a factual case based on experience zone."""
        if exp_type == "golden":
            return self.add_golden_case(c)
        elif exp_type == "warning":
            return self.add_warning_case(c)
        else:
            logging.warning(f"Unknown type: {exp_type}, routing to golden zone.")
            return self.add_golden_case(c)

    # ==================== Core Retrieval Framework (RAG) ====================
    def _retrieve_top_k(self, query: str, text_list: List[str],
                        embedding_list: List[np.ndarray], k: int = 3,
                        threshold: float = 0.0) -> List[Dict[str, Any]]:
        """
        Generic top-k search handler based on vector cosine similarity.
        """
        if len(text_list) == 0 or len(embedding_list) == 0:
            return []
        
        query_embedding = self._encode(query)
        if query_embedding is None:
            return []
        
        similarities = []
        for emb in embedding_list:
            if emb is not None:
                sim = self._cosine_similarity(query_embedding, emb)
                similarities.append(sim)
            else:
                similarities.append(0.0)
        
        indexed_sims = list(enumerate(similarities))
        indexed_sims.sort(key=lambda x: x[1], reverse=True)
        
        results = []
        for idx, score in indexed_sims[:k]:
            if score >= threshold:
                results.append({
                    "text": text_list[idx],
                    "score": float(score)
                })
        return results

    # --- Golden Zone Individual Retrievers ---
    def retrieve_golden_principles(self, query: str, k: int = 3, threshold: float = 0.0) -> List[Dict[str, Any]]:
        """Retrieve top-k successful medical principles."""
        return self._retrieve_top_k(query, self.golden_principle, self.golden_principle_embeddings, k, threshold)

    def retrieve_golden_patterns(self, query: str, k: int = 3, threshold: float = 0.0) -> List[Dict[str, Any]]:
        """Retrieve top-k successful diagnostic logic patterns."""
        return self._retrieve_top_k(query, self.golden_pattern, self.golden_pattern_embeddings, k, threshold)

    def retrieve_golden_cases(self, query: str, k: int = 3, threshold: float = 0.0) -> List[Dict[str, Any]]:
        """Retrieve top-k historical successful clinical instances."""
        return self._retrieve_top_k(query, self.golden_case, self.golden_case_embeddings, k, threshold)

    # --- Warning Zone Individual Retrievers ---
    def retrieve_warning_principles(self, query: str, k: int = 3, threshold: float = 0.0) -> List[Dict[str, Any]]:
        """Retrieve top-k failure guardrails / critical rules."""
        return self._retrieve_top_k(query, self.warning_principle, self.warning_principle_embeddings, k, threshold)

    def retrieve_warning_patterns(self, query: str, k: int = 3, threshold: float = 0.0) -> List[Dict[str, Any]]:
        """Retrieve top-k incorrect clinical reasoning pipeline patterns."""
        return self._retrieve_top_k(query, self.warning_pattern, self.warning_pattern_embeddings, k, threshold)

    def retrieve_warning_cases(self, query: str, k: int = 3, threshold: float = 0.0) -> List[Dict[str, Any]]:
        """Retrieve top-k historical failed clinical instances (traps)."""
        return self._retrieve_top_k(query, self.warning_case, self.warning_case_embeddings, k, threshold)

    # --- Cross-Zone Level-Specific Unified Retrievers ---
    def retrieve_principles(self, query: str, k: int = 3, threshold: float = 0.0) -> Dict[str, List[Dict[str, Any]]]:
        """Simultaneously fetch relevant principles from both zones."""
        return {
            "golden": self.retrieve_golden_principles(query, k, threshold),
            "warning": self.retrieve_warning_principles(query, k, threshold)
        }

    def retrieve_patterns(self, query: str, k: int = 3, threshold: float = 0.0) -> Dict[str, List[Dict[str, Any]]]:
        """Simultaneously fetch relevant patterns from both zones."""
        return {
            "golden": self.retrieve_golden_patterns(query, k, threshold),
            "warning": self.retrieve_warning_patterns(query, k, threshold)
        }

    def retrieve_cases(self, query: str, k: int = 3, threshold: float = 0.0) -> Dict[str, List[Dict[str, Any]]]:
        """Simultaneously fetch relevant cases from both zones."""
        return {
            "golden": self.retrieve_golden_cases(query, k, threshold),
            "warning": self.retrieve_warning_cases(query, k, threshold)
        }

    # --- Full-Hierarchy Global Retriever ---
    def retrieve_all_levels(self, query: str, k: int = 3, threshold: float = 0.0) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
        """
        Execute unified global RAG across all abstraction tiers and clinical zones.
        This provides multi-granularity clinical contexts concurrently to prevent error cascade.
        """
        return {
            "golden": {
                "principle": self.retrieve_golden_principles(query, k, threshold),
                "pattern": self.retrieve_golden_patterns(query, k, threshold),
                "case": self.retrieve_golden_cases(query, k, threshold),
            },
            "warning": {
                "principle": self.warning_principle,  # Fallback to direct slice if needed
                "pattern": self.retrieve_warning_patterns(query, k, threshold),
                "case": self.retrieve_warning_cases(query, k, threshold),
            }
        }

    # ==================== High-Fidelity Data Serialization ====================
    def to_dict(self) -> Dict[str, Any]:
        """Export textual memories as a plain dictionary format (excluding embeddings)."""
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

    def save(self, save_path: str) -> bool:
        """
        Serialize the complete library state, including text pools and dense vector matrices,
        using an explicit multi-key pipeline mapping to preserve variable boundaries.
        """
        try:
            data = {
                # Golden Zone Storage
                'golden_principle': self.golden_principle,
                'golden_pattern': self.golden_pattern,
                'golden_case': self.golden_case,
                'golden_principle_embeddings': self.golden_principle_embeddings,
                'golden_pattern_embeddings': self.golden_pattern_embeddings,
                'golden_case_embeddings': self.golden_case_embeddings,
                # Warning Zone Storage
                'warning_principle': self.warning_principle,
                'warning_pattern': self.warning_pattern,
                'warning_case': self.warning_case,
                'warning_principle_embeddings': self.warning_principle_embeddings,
                'warning_pattern_embeddings': self.warning_pattern_embeddings,
                'warning_case_embeddings': self.warning_case_embeddings,
                # Configuration state Metadata
                'update_mode': self.update_mode
            }
            
            # Ensure the enclosing storage directory path exists
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
            
            with open(save_path, 'wb') as f:
                pickle.dump(data, f)
            
            logging.info(f"💾 Full state serialized securely to: {save_path}")
            return True
        except Exception as e:
            logging.error(f"❌ State serialization failed: {e}")
            return False

    def load(self, load_path: str) -> bool:
        """
        Deserialize and recover complete multi-level memory matrices from a persistent file state.
        """
        try:
            if not os.path.exists(load_path):
                logging.info(f"⚠️ Target checkpoint path missing: {load_path}, skipping load pipeline.")
                return False
            
            with open(load_path, 'rb') as f:
                data = pickle.load(f)
            
            # Reconstruct Golden Matrix
            self.golden_principle = data.get('golden_principle', [])
            self.golden_pattern = data.get('golden_pattern', [])
            self.golden_case = data.get('golden_case', [])
            self.golden_principle_embeddings = data.get('golden_principle_embeddings', [])
            self.golden_pattern_embeddings = data.get('golden_pattern_embeddings', [])
            self.golden_case_embeddings = data.get('golden_case_embeddings', [])
            
            # Reconstruct Warning Matrix
            self.warning_principle = data.get('warning_principle', [])
            self.warning_pattern = data.get('warning_pattern', [])
            self.warning_case = data.get('warning_case', [])
            self.warning_principle_embeddings = data.get('warning_principle_embeddings', [])
            self.warning_pattern_embeddings = data.get('warning_pattern_embeddings', [])
            self.warning_case_embeddings = data.get('warning_case_embeddings', [])
            
            # Reconstruct Configuration Mode
            self.update_mode = data.get('update_mode', 'llm')
            
            logging.info(f"📂 State reconstructed fully from checkpoint: {load_path}")
            return True
        except Exception as e:
            logging.error(f"❌ Failure triggered during checkpoint deserialization: {e}")
            return False

    @classmethod
    def from_file(cls, load_path: str, flag_model: Optional[FlagModel] = None, api_backend: Optional[APIBackend] = None):
        """
        Initialize a live instance directly loaded from a persistent state snapshot file.
        """
        instance = cls(flag_model=flag_model, api_backend=api_backend)
        if os.path.exists(load_path) and os.path.getsize(load_path) > 0:
            instance.load(load_path)
        else:
            logging.info(f"🆕 Target file empty or missing, returning initialized empty matrix.")
        return instance

    def export_json(self, json_path: str) -> bool:
        """
        Export textual memory paths into a plain-text human-readable JSON artifact.
        Embeddings are dropped to optimize visualization clarity.
        """
        try:
            data = {
                "metadata": {
                    "count_golden_principles": len(self.golden_principle),
                    "count_golden_patterns": len(self.golden_pattern),
                    "count_golden_cases": len(self.golden_case),
                    "count_warning_principles": len(self.warning_principle),
                    "count_warning_patterns": len(self.warning_pattern),
                    "count_warning_cases": len(self.warning_case),
                    "system_update_mode": self.update_mode
                },
                "golden": {
                    "principles": [{"id": i, "text": t} for i, t in enumerate(self.golden_principle)],
                    "patterns": [{"id": i, "text": t} for i, t in enumerate(self.golden_pattern)],
                    "cases": [{"id": i, "text": t} for i, t in enumerate(self.golden_case)]
                },
                "warning": {
                    "principles": [{"id": i, "text": t} for i, t in enumerate(self.warning_principle)],
                    "patterns": [{"id": i, "text": t} for i, t in enumerate(self.warning_pattern)],
                    "cases": [{"id": i, "text": t} for i, t in enumerate(self.warning_case)]
                }
            }
            os.makedirs(os.path.dirname(json_path) if os.path.dirname(json_path) else '.', exist_ok=True)
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            logging.info(f"📄 Textual summary report exported to JSON: {json_path}")
            return True
        except Exception as e:
            logging.error(f"❌ Failed to export text elements into JSON: {e}")
            return False