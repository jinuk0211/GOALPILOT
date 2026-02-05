"""
Temporal Graph Motif Analysis (T-GMA) Framework
Feature Extraction

Implements edge feature extraction Φ(m_t) ∈ ℝ^d capturing:
- Logical consistency
- Scaffolding intensity
- Curriculum alignment
- Reasoning depth
- Feedback quality
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any
import numpy as np

from .graph import Message, PedagogicalFeatures, AgentRole


class FeatureExtractor(ABC):
    """Abstract base class for feature extractors."""
    
    @abstractmethod
    def extract(self, message: Message) -> PedagogicalFeatures:
        """Extract pedagogical features from a message."""
        pass
    
    @abstractmethod
    def extract_batch(self, messages: List[Message]) -> List[PedagogicalFeatures]:
        """Extract features from multiple messages."""
        pass


class RuleBasedFeatureExtractor(FeatureExtractor):
    """
    Rule-based feature extractor using heuristics.
    Useful as a baseline or when ML models are unavailable.
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        
        # Keywords for different features
        self.logical_keywords = [
            "therefore", "because", "thus", "hence", "so",
            "if", "then", "implies", "follows", "conclude"
        ]
        self.scaffolding_keywords = [
            "hint", "consider", "think about", "try", "what if",
            "remember", "recall", "step", "first", "next"
        ]
        self.feedback_keywords = [
            "correct", "incorrect", "good", "improve", "mistake",
            "error", "right", "wrong", "well done", "needs work"
        ]
    
    def extract(self, message: Message) -> PedagogicalFeatures:
        """Extract features using rule-based heuristics."""
        content = message.content.lower()
        
        return PedagogicalFeatures(
            logical_consistency=self._compute_logical_consistency(content),
            scaffolding_intensity=self._compute_scaffolding_intensity(content, message.sender),
            curriculum_alignment=self._compute_curriculum_alignment(message),
            reasoning_depth=self._compute_reasoning_depth(content),
            feedback_quality=self._compute_feedback_quality(content, message.sender)
        )
    
    def extract_batch(self, messages: List[Message]) -> List[PedagogicalFeatures]:
        """Extract features from multiple messages."""
        return [self.extract(msg) for msg in messages]
    
    def _compute_logical_consistency(self, content: str) -> float:
        """Measure presence of logical connectors."""
        count = sum(1 for kw in self.logical_keywords if kw in content)
        return min(count / 5.0, 1.0)  # Normalize to [0, 1]
    
    def _compute_scaffolding_intensity(self, content: str, sender: AgentRole) -> float:
        """Measure scaffolding in tutor messages."""
        if sender != AgentRole.TUTOR:
            return 0.0
        
        count = sum(1 for kw in self.scaffolding_keywords if kw in content)
        return min(count / 3.0, 1.0)
    
    def _compute_curriculum_alignment(self, message: Message) -> float:
        """
        Measure alignment with curriculum.
        Placeholder - should be computed against actual curriculum data.
        """
        # TODO: Implement actual curriculum alignment
        return 0.5  # Default neutral value
    
    def _compute_reasoning_depth(self, content: str) -> float:
        """Estimate reasoning depth based on content structure."""
        # Count sentences as proxy for explanation depth
        sentences = content.count('.') + content.count('?') + content.count('!')
        words = len(content.split())
        
        # Longer, multi-sentence explanations indicate deeper reasoning
        depth = min(sentences / 5.0, 1.0) * 0.5 + min(words / 100.0, 1.0) * 0.5
        return depth
    
    def _compute_feedback_quality(self, content: str, sender: AgentRole) -> float:
        """Measure feedback quality for reviewer messages."""
        if sender != AgentRole.REVIEWER:
            return 0.0
        
        count = sum(1 for kw in self.feedback_keywords if kw in content)
        specificity = self._compute_reasoning_depth(content)
        
        return (min(count / 3.0, 1.0) + specificity) / 2.0


class EmbeddingBasedFeatureExtractor(FeatureExtractor):
    """
    Feature extractor using embeddings and learned classifiers.
    Provides more accurate feature extraction using ML models.
    """
    
    def __init__(
        self,
        embedding_model: Any = None,  # e.g., SentenceTransformer
        classifiers: Dict[str, Any] = None,  # Feature classifiers
        config: Dict[str, Any] = None
    ):
        self.embedding_model = embedding_model
        self.classifiers = classifiers or {}
        self.config = config or {}
    
    def extract(self, message: Message) -> PedagogicalFeatures:
        """Extract features using embeddings and classifiers."""
        if self.embedding_model is None:
            raise ValueError("Embedding model not initialized")
        
        # Get embedding
        embedding = self._get_embedding(message.content)
        
        # Use classifiers for each feature
        features = {}
        for feature_name in ['logical_consistency', 'scaffolding_intensity',
                            'curriculum_alignment', 'reasoning_depth', 'feedback_quality']:
            if feature_name in self.classifiers:
                features[feature_name] = float(
                    self.classifiers[feature_name].predict_proba([embedding])[0, 1]
                )
            else:
                features[feature_name] = 0.5  # Default
        
        return PedagogicalFeatures(**features)
    
    def extract_batch(self, messages: List[Message]) -> List[PedagogicalFeatures]:
        """Extract features from multiple messages efficiently."""
        if self.embedding_model is None:
            raise ValueError("Embedding model not initialized")
        
        # Batch embed
        contents = [msg.content for msg in messages]
        embeddings = self._get_embeddings_batch(contents)
        
        # Batch classify
        features_list = []
        for embedding in embeddings:
            features = {}
            for feature_name in ['logical_consistency', 'scaffolding_intensity',
                                'curriculum_alignment', 'reasoning_depth', 'feedback_quality']:
                if feature_name in self.classifiers:
                    features[feature_name] = float(
                        self.classifiers[feature_name].predict_proba([embedding])[0, 1]
                    )
                else:
                    features[feature_name] = 0.5
            features_list.append(PedagogicalFeatures(**features))
        
        return features_list
    
    def _get_embedding(self, text: str) -> np.ndarray:
        """Get embedding for a single text."""
        # TODO: Implement using actual embedding model
        raise NotImplementedError("Implement embedding extraction")
    
    def _get_embeddings_batch(self, texts: List[str]) -> List[np.ndarray]:
        """Get embeddings for multiple texts."""
        # TODO: Implement batch embedding
        raise NotImplementedError("Implement batch embedding")
    
    def train_classifiers(
        self,
        training_data: List[Dict[str, Any]],
        labels: Dict[str, List[float]]
    ) -> None:
        """
        Train feature classifiers on labeled data.
        
        Args:
            training_data: List of messages with content
            labels: Dict mapping feature name to labels for each message
        """
        # TODO: Implement classifier training
        raise NotImplementedError("Implement classifier training")


class LLMFeatureExtractor(FeatureExtractor):
    """
    Feature extractor using Large Language Models.
    Uses prompting to extract pedagogical features.
    """
    
    def __init__(
        self,
        llm_client: Any = None,  # LLM API client
        model_name: str = "gpt-4",
        config: Dict[str, Any] = None
    ):
        self.llm_client = llm_client
        self.model_name = model_name
        self.config = config or {}
    
    def extract(self, message: Message) -> PedagogicalFeatures:
        """Extract features using LLM prompting."""
        if self.llm_client is None:
            raise ValueError("LLM client not initialized")
        
        prompt = self._build_prompt(message)
        response = self._query_llm(prompt)
        features = self._parse_response(response)
        
        return features
    
    def extract_batch(self, messages: List[Message]) -> List[PedagogicalFeatures]:
        """Extract features from multiple messages."""
        return [self.extract(msg) for msg in messages]
    
    def _build_prompt(self, message: Message) -> str:
        """Build prompt for feature extraction."""
        return f"""Analyze the following message in an educational multi-agent conversation.

Message from {message.sender.value} to {message.receiver.value}:
"{message.content}"

Rate the following pedagogical features on a scale of 0.0 to 1.0:

1. Logical Consistency: How well does the message follow logical reasoning?
2. Scaffolding Intensity: How much does the message guide/scaffold learning?
3. Curriculum Alignment: How well does it align with educational objectives?
4. Reasoning Depth: How deep is the reasoning/explanation?
5. Feedback Quality: How constructive and specific is the feedback?

Respond in JSON format:
{{
    "logical_consistency": <float>,
    "scaffolding_intensity": <float>,
    "curriculum_alignment": <float>,
    "reasoning_depth": <float>,
    "feedback_quality": <float>
}}
"""
    
    def _query_llm(self, prompt: str) -> str:
        """Query the LLM."""
        # TODO: Implement actual LLM querying
        raise NotImplementedError("Implement LLM querying")
    
    def _parse_response(self, response: str) -> PedagogicalFeatures:
        """Parse LLM response into features."""
        import json
        try:
            data = json.loads(response)
            return PedagogicalFeatures(
                logical_consistency=float(data.get('logical_consistency', 0.5)),
                scaffolding_intensity=float(data.get('scaffolding_intensity', 0.5)),
                curriculum_alignment=float(data.get('curriculum_alignment', 0.5)),
                reasoning_depth=float(data.get('reasoning_depth', 0.5)),
                feedback_quality=float(data.get('feedback_quality', 0.5))
            )
        except (json.JSONDecodeError, KeyError, TypeError):
            # Return default features on parsing failure
            return PedagogicalFeatures()


class CompositeFeatureExtractor(FeatureExtractor):
    """
    Combines multiple feature extractors.
    Useful for ensemble approaches or fallback mechanisms.
    """
    
    def __init__(
        self,
        extractors: List[FeatureExtractor],
        weights: Optional[List[float]] = None
    ):
        self.extractors = extractors
        self.weights = weights or [1.0 / len(extractors)] * len(extractors)
        
        if len(self.weights) != len(self.extractors):
            raise ValueError("Number of weights must match number of extractors")
    
    def extract(self, message: Message) -> PedagogicalFeatures:
        """Extract features by combining multiple extractors."""
        all_features = []
        
        for extractor in self.extractors:
            try:
                features = extractor.extract(message)
                all_features.append(features.to_vector())
            except Exception:
                # Skip failed extractors
                continue
        
        if not all_features:
            return PedagogicalFeatures()
        
        # Weighted average
        weighted_sum = np.zeros(5)
        total_weight = 0.0
        
        for i, feat_vec in enumerate(all_features):
            if i < len(self.weights):
                weighted_sum += self.weights[i] * feat_vec
                total_weight += self.weights[i]
        
        if total_weight > 0:
            combined = weighted_sum / total_weight
        else:
            combined = np.mean(all_features, axis=0)
        
        return PedagogicalFeatures.from_vector(combined)
    
    def extract_batch(self, messages: List[Message]) -> List[PedagogicalFeatures]:
        """Extract features from multiple messages."""
        return [self.extract(msg) for msg in messages]
