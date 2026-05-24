from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import json
import pickle
import os
from MAE.api_backend import APIBackend
import logging
import numpy as np

# FlagModel 延迟导入（避免在没有安装 FlagEmbedding 时出错）
try:
    from FlagEmbedding import FlagModel
    FLAGEMBEDDING_AVAILABLE = True
except ImportError:
    FLAGEMBEDDING_AVAILABLE = False
    FlagModel = None


class ExperienceLibrary:
    """
    经验库支持分层存储和 golden/warning 双分区
    
    分层结构：
    - principle：高层策略原则（稳定、抽象）
    - pattern：中层推理模式（可复用）
    - case：底层事实实例（具体、情境化）
    
    分区结构：
    - golden：成功经验（正确推理路径）
    - warning：失败教训（错误推理路径）
    """

    def __init__(self, flag_model: Optional[FlagModel] = None):
        self.flag_model = flag_model
        
        # ==================== Golden 分区（成功经验）====================
        # 高层：原则 / 策略
        self.golden_principle: List[str] = []
        self.golden_principle_embeddings: List[np.ndarray] = []
        
        # 中层：推理 / 决策模式
        self.golden_pattern: List[str] = []
        self.golden_pattern_embeddings: List[np.ndarray] = []
        
        # 底层：具体案例 / 事实
        self.golden_case: List[str] = []
        self.golden_case_embeddings: List[np.ndarray] = []

        # ==================== Warning 分区（失败教训）====================
        # 高层：原则 / 策略
        self.warning_principle: List[str] = []
        self.warning_principle_embeddings: List[np.ndarray] = []
        
        # 中层：推理 / 决策模式
        self.warning_pattern: List[str] = []
        self.warning_pattern_embeddings: List[np.ndarray] = []
        
        # 底层：具体案例 / 事实
        self.warning_case: List[str] = []
        self.warning_case_embeddings: List[np.ndarray] = []

    def _encode(self, text: str) -> Optional[np.ndarray]:
        """编码文本为向量"""
        if self.flag_model is None or not FLAGEMBEDDING_AVAILABLE:
            return None
        try:
            embedding = self.flag_model.encode([text])
            return embedding[0]  # 返回第一个（也是唯一一个）向量
        except Exception as e:
            logging.warning(f"Failed to encode text: {e}")
            return None

    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """计算两个向量的余弦相似度"""
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return float(np.dot(vec1, vec2) / (norm1 * norm2))

    def _is_duplicate(self, new_embedding: Optional[np.ndarray], 
                      existing_embeddings: List[np.ndarray], 
                      threshold: float = 0.98) -> bool:
        """检查新向量是否与已有向量重复（相似度 > threshold）"""
        if new_embedding is None:
            return False  # 无法编码时，默认不认为是重复
        for emb in existing_embeddings:
            if emb is not None:
                sim = self._cosine_similarity(new_embedding, emb)
                if sim > threshold:
                    return True
        return False

    def _add_item(self, text: str, text_list: List[str], 
                  embedding_list: List[np.ndarray], item_type: str) -> bool:
        """
        通用方法：添加经验项（检查重复性后添加）
        
        Args:
            text: 经验文本
            text_list: 对应的经验文本列表
            embedding_list: 对应的 embedding 列表
            item_type: 经验类型名称（用于日志）
        
        Returns:
            bool: 是否成功添加
        """
        embedding = self._encode(text)
        if self._is_duplicate(embedding, embedding_list):
            logging.info(f"{item_type} skipped (similarity > 0.98): {text[:50]}...")
            return False
        text_list.append(text)
        embedding_list.append(embedding)
        return True

    # ==================== Golden 分区添加方法 ====================
    def add_golden_principle(self, p: str) -> bool:
        """添加成功经验-原则，若语义相似度 > 0.98 则不添加"""
        return self._add_item(p, self.golden_principle, self.golden_principle_embeddings, "Golden Principle")

    def add_golden_pattern(self, p: str) -> bool:
        """添加成功经验-模式，若语义相似度 > 0.98 则不添加"""
        return self._add_item(p, self.golden_pattern, self.golden_pattern_embeddings, "Golden Pattern")

    def add_golden_case(self, c: str) -> bool:
        """添加成功案例，若语义相似度 > 0.98 则不添加"""
        return self._add_item(c, self.golden_case, self.golden_case_embeddings, "Golden Case")

    # ==================== Warning 分区添加方法 ====================
    def add_warning_principle(self, p: str) -> bool:
        """添加失败教训-原则，若语义相似度 > 0.98 则不添加"""
        return self._add_item(p, self.warning_principle, self.warning_principle_embeddings, "Warning Principle")

    def add_warning_pattern(self, p: str) -> bool:
        """添加失败教训-模式，若语义相似度 > 0.98 则不添加"""
        return self._add_item(p, self.warning_pattern, self.warning_pattern_embeddings, "Warning Pattern")

    def add_warning_case(self, c: str) -> bool:
        """添加失败案例，若语义相似度 > 0.98 则不添加"""
        return self._add_item(c, self.warning_case, self.warning_case_embeddings, "Warning Case")

    # ==================== 通用添加方法（自动选择分区）====================
    def add_principle(self, p: str, exp_type: str = "golden") -> bool:
        """添加原则经验，根据类型自动选择分区"""
        if exp_type == "golden":
            return self.add_golden_principle(p)
        elif exp_type == "warning":
            return self.add_warning_principle(p)
        else:
            logging.warning(f"Unknown experience type: {exp_type}, defaulting to golden")
            return self.add_golden_principle(p)

    def add_pattern(self, p: str, exp_type: str = "golden") -> bool:
        """添加模式经验，根据类型自动选择分区"""
        if exp_type == "golden":
            return self.add_golden_pattern(p)
        elif exp_type == "warning":
            return self.add_warning_pattern(p)
        else:
            logging.warning(f"Unknown experience type: {exp_type}, defaulting to golden")
            return self.add_golden_pattern(p)

    def add_case(self, c: str, exp_type: str = "golden") -> bool:
        """添加案例经验，根据类型自动选择分区"""
        if exp_type == "golden":
            return self.add_golden_case(c)
        elif exp_type == "warning":
            return self.add_warning_case(c)
        else:
            logging.warning(f"Unknown experience type: {exp_type}, defaulting to golden")
            return self.add_golden_case(c)

    def to_dict(self) -> Dict[str, Any]:
        """导出为字典格式"""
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
        通用检索方法：检索与查询最相似的 k 条经验
        
        Args:
            query: 查询文本
            text_list: 经验文本列表
            embedding_list: 经验向量列表
            k: 返回的最相似经验数量
            threshold: 相似度阈值，低于此值的结果会被过滤
        
        Returns:
            检索结果列表，每条包含 text 和 score
        """
        if len(text_list) == 0 or len(embedding_list) == 0:
            return []
        
        # 编码查询
        query_embedding = self._encode(query)
        if query_embedding is None:
            return []
        
        # 计算与所有经验的相似度
        similarities = []
        for emb in embedding_list:
            if emb is not None:
                sim = self._cosine_similarity(query_embedding, emb)
                similarities.append(sim)
            else:
                similarities.append(0.0)
        
        # 按相似度降序排序
        indexed_sims = list(enumerate(similarities))
        indexed_sims.sort(key=lambda x: x[1], reverse=True)
        
        # 收集结果
        results = []
        for idx, score in indexed_sims[:k]:
            if score >= threshold:
                results.append({
                    "text": text_list[idx],
                    "score": float(score)
                })
        
        return results

    # ==================== Golden 分区检索方法 ====================
    def retrieve_golden_principles(self, query: str, k: int = 3, threshold: float = 0.0) -> List[Dict[str, Any]]:
        """检索 Golden 分区的原则"""
        return self._retrieve_top_k(query, self.golden_principle, self.golden_principle_embeddings, k, threshold)

    def retrieve_golden_patterns(self, query: str, k: int = 3, threshold: float = 0.0) -> List[Dict[str, Any]]:
        """检索 Golden 分区的模式"""
        return self._retrieve_top_k(query, self.golden_pattern, self.golden_pattern_embeddings, k, threshold)

    def retrieve_golden_cases(self, query: str, k: int = 3, threshold: float = 0.0) -> List[Dict[str, Any]]:
        """检索 Golden 分区的案例"""
        return self._retrieve_top_k(query, self.golden_case, self.golden_case_embeddings, k, threshold)

    # ==================== Warning 分区检索方法 ====================
    def retrieve_warning_principles(self, query: str, k: int = 3, threshold: float = 0.0) -> List[Dict[str, Any]]:
        """检索 Warning 分区的原则"""
        return self._retrieve_top_k(query, self.warning_principle, self.warning_principle_embeddings, k, threshold)

    def retrieve_warning_patterns(self, query: str, k: int = 3, threshold: float = 0.0) -> List[Dict[str, Any]]:
        """检索 Warning 分区的模式"""
        return self._retrieve_top_k(query, self.warning_pattern, self.warning_pattern_embeddings, k, threshold)

    def retrieve_warning_cases(self, query: str, k: int = 3, threshold: float = 0.0) -> List[Dict[str, Any]]:
        """检索 Warning 分区的案例"""
        return self._retrieve_top_k(query, self.warning_case, self.warning_case_embeddings, k, threshold)

    # ==================== 统一检索方法（检索两个分区）====================
    def retrieve_principles(self, query: str, k: int = 3, threshold: float = 0.0) -> Dict[str, List[Dict[str, Any]]]:
        """
        检索所有分区的原则
        
        Returns:
            Dict with 'golden' and 'warning' keys
        """
        return {
            "golden": self.retrieve_golden_principles(query, k, threshold),
            "warning": self.retrieve_warning_principles(query, k, threshold)
        }

    def retrieve_patterns(self, query: str, k: int = 3, threshold: float = 0.0) -> Dict[str, List[Dict[str, Any]]]:
        """
        检索所有分区的模式
        
        Returns:
            Dict with 'golden' and 'warning' keys
        """
        return {
            "golden": self.retrieve_golden_patterns(query, k, threshold),
            "warning": self.retrieve_warning_patterns(query, k, threshold)
        }

    def retrieve_cases(self, query: str, k: int = 3, threshold: float = 0.0) -> Dict[str, List[Dict[str, Any]]]:
        """
        检索所有分区的案例
        
        Returns:
            Dict with 'golden' and 'warning' keys
        """
        return {
            "golden": self.retrieve_golden_cases(query, k, threshold),
            "warning": self.retrieve_warning_cases(query, k, threshold)
        }

    # ==================== 分层检索方法（检索所有层次）====================
    def retrieve_all_levels(self, query: str, k: int = 3, threshold: float = 0.0) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
        """
        检索所有分区和层次的经验
        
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
        保存经验库到文件
        
        Args:
            save_path: 保存路径
        
        Returns:
            bool: 是否成功保存
        """
        try:
            data = {
                # Golden 分区
                'golden_principle': self.golden_principle,
                'golden_pattern': self.golden_pattern,
                'golden_case': self.golden_case,
                'golden_principle_embeddings': self.golden_principle_embeddings,
                'golden_pattern_embeddings': self.golden_pattern_embeddings,
                'golden_case_embeddings': self.golden_case_embeddings,
                # Warning 分区
                'warning_principle': self.warning_principle,
                'warning_pattern': self.warning_pattern,
                'warning_case': self.warning_case,
                'warning_principle_embeddings': self.warning_principle_embeddings,
                'warning_pattern_embeddings': self.warning_pattern_embeddings,
                'warning_case_embeddings': self.warning_case_embeddings,
            }
            
            # 确保目录存在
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
        从文件加载经验库
        
        Args:
            load_path: 加载路径
        
        Returns:
            bool: 是否成功加载
        """
        try:
            if not os.path.exists(load_path):
                logging.info(f"⚠️ Experience file not found: {load_path}, will create new")
                return False
            
            with open(load_path, 'rb') as f:
                data = pickle.load(f)
            
            # Golden 分区
            self.golden_principle = data.get('golden_principle', [])
            self.golden_pattern = data.get('golden_pattern', [])
            self.golden_case = data.get('golden_case', [])
            self.golden_principle_embeddings = data.get('golden_principle_embeddings', [])
            self.golden_pattern_embeddings = data.get('golden_pattern_embeddings', [])
            self.golden_case_embeddings = data.get('golden_case_embeddings', [])
            
            # Warning 分区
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
        从文件创建 ExperienceLibrary 实例
        
        Args:
            load_path: 经验文件路径
            flag_model: FlagModel 实例（用于编码新经验）
        
        Returns:
            ExperienceLibrary: 加载后的经验库实例（如果文件不存在则返回空实例）
        """
        instance = cls(flag_model)
        
        if os.path.exists(load_path) and os.path.getsize(load_path) > 0:
            instance.load(load_path)
        else:
            logging.info(f"🆕 Creating new experience library (file not found or empty: {load_path})")
        
        return instance

    def export_json(self, json_path: str) -> bool:
        """
        导出经验库为 JSON 格式（纯文本，便于查看）
        注意：JSON 文件不包含向量，只包含文本内容
        
        Args:
            json_path: JSON 文件保存路径
        
        Returns:
            bool: 是否成功导出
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
                    "description": "Experience Library - 医学经验库（Golden/Warning 双分区）"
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
            
            # 确保目录存在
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
    单次推理过程中收集的经验
    包含 golden（成功经验）和 warning（失败教训）两类
    """
    golden: List[str] = field(default_factory=list)
    warning: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "golden": self.golden,
            "warning": self.warning
        }
