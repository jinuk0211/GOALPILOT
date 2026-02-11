"""
Temporal Graph Motif Analysis (T-GMA) Framework
Multi-Agent Roles and Responsibilities

Defines four specialized agent roles:
- Tutor Agent (T): Domain expert
- Student Agent (S): Primary reasoning entity
- Reviewer Agent (R): Quality-control entity
- Coordinator Agent (C): Meta-controller
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any, TYPE_CHECKING
from dataclasses import dataclass, field
import numpy as np
import re

from graph import AgentRole, Message, TemporalEdge, PedagogicalFeatures, TemporalNode

if TYPE_CHECKING:
    from graph import MultiAgentInteractionGraph
    from motifs import MotifLibrary


@dataclass
class AgentState:
    """Internal state of an agent."""
    knowledge: Dict[str, Any] = field(default_factory=dict)
    history: List[Message] = field(default_factory=list)
    current_task: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseAgent(ABC):
    """Abstract base class for all agents in the T-GMA framework."""
    
    def __init__(self, role: AgentRole, config: Dict[str, Any] = None):
        self.role = role
        self.config = config or {}
        self.state = AgentState()
    
    @abstractmethod
    def process_message(self, message: Message) -> Optional[Message]:
        """Process an incoming message and optionally generate a response."""
        pass
    
    @abstractmethod
    def generate_response(self, context: Dict[str, Any]) -> str:
        """Generate a response given the current context."""
        pass
    
    def update_state(self, message: Message) -> None:
        """Update internal state after receiving a message."""
        self.state.history.append(message)
    
    def reset(self) -> None:
        """Reset agent state."""
        self.state = AgentState()


class TutorAgent(BaseAgent):
    """
    Tutor Agent (T): Domain Expert
    
    Responsibilities:
    - Knowledge injection
    - Setting pedagogical boundaries
    - Providing hints and guidance
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        super().__init__(AgentRole.TUTOR, config)
        self.domain_knowledge: Dict[str, Any] = {}
        self.pedagogical_strategies: List[str] = []
    
    def load_domain_knowledge(self, knowledge: Dict[str, Any]) -> None:
        """Load domain-specific knowledge."""
        self.domain_knowledge = knowledge
    
    def set_pedagogical_strategies(self, strategies: List[str]) -> None:
        """Set available pedagogical strategies."""
        self.pedagogical_strategies = strategies
    
    def process_message(self, message: Message) -> Optional[Message]:
        """Process message and provide pedagogical guidance."""
        self.update_state(message)
        
        # Analyze student state from message
        student_state = self._infer_student_state(message)
        
        # Determine if intervention is needed
        needs_guidance = student_state.get("needs_help", False) or \
                        student_state.get("stuck", False) or \
                        len(message.content) < 20  # Very short response
        
        if needs_guidance:
            response_content = self.generate_response({
                "incoming_message": message,
                "student_state": student_state
            })
            
            if response_content:
                return Message(
                    sender=self.role,
                    receiver=message.sender,
                    content=response_content,
                    timestep=message.timestep + 1,
                    metadata={"guidance_type": "scaffolding"}
                )
        
        return None
    
    def generate_response(self, context: Dict[str, Any]) -> str:
        """Generate pedagogical response based on context."""
        incoming_msg = context.get("incoming_message")
        student_state = context.get("student_state", {})
        
        if not incoming_msg:
            return ""
        
        # Determine scaffolding level based on student state
        confusion_level = student_state.get("confusion_level", 0.5)
        
        if confusion_level > 0.7:
            # High confusion - provide direct hint
            return self._provide_direct_hint(incoming_msg.content)
        elif confusion_level > 0.4:
            # Medium confusion - ask guiding question
            return self._provide_guiding_question(incoming_msg.content)
        else:
            # Low confusion - encourage elaboration
            return self._encourage_elaboration(incoming_msg.content)
    
    def inject_knowledge(self, topic: str) -> str:
        """Inject knowledge about a specific topic."""
        if topic in self.domain_knowledge:
            knowledge = self.domain_knowledge[topic]
            if isinstance(knowledge, dict):
                return knowledge.get("explanation", str(knowledge))
            return str(knowledge)
        
        # Generic knowledge injection
        return f"Let me help you with {topic}. Consider the fundamental principles involved."
    
    def _infer_student_state(self, message: Message) -> Dict[str, Any]:
        """Infer student's current understanding from message."""
        content = message.content.lower()
        
        # Detect uncertainty markers
        uncertainty_markers = ["not sure", "maybe", "i think", "guess", "confused", "don't understand"]
        has_uncertainty = any(marker in content for marker in uncertainty_markers)
        
        # Detect question marks
        has_questions = "?" in content
        
        # Check content length (short responses may indicate confusion)
        is_short = len(content.split()) < 15
        
        # Assess confusion level
        confusion_level = 0.3  # Baseline
        if has_uncertainty:
            confusion_level += 0.3
        if has_questions:
            confusion_level += 0.2
        if is_short:
            confusion_level += 0.2
        
        return {
            "needs_help": has_uncertainty or has_questions,
            "stuck": is_short and has_uncertainty,
            "confusion_level": min(confusion_level, 1.0),
            "asking_questions": has_questions
        }
    
    def _provide_direct_hint(self, content: str) -> str:
        """Provide a direct hint."""
        hints = [
            "Let me give you a hint: Think about breaking this into smaller steps.",
            "Consider starting with the basics. What do you know about this already?",
            "Try approaching this from first principles. What's the fundamental concept here?",
            "Remember to consider the given information carefully. What does it tell you?"
        ]
        return np.random.choice(hints)
    
    def _provide_guiding_question(self, content: str) -> str:
        """Provide a guiding question."""
        questions = [
            "What approach do you think would work best here?",
            "Can you identify the key components of this problem?",
            "What similar problems have you solved before?",
            "What's the first step you would take?"
        ]
        return np.random.choice(questions)
    
    def _encourage_elaboration(self, content: str) -> str:
        """Encourage student to elaborate."""
        prompts = [
            "Good start! Can you explain your reasoning in more detail?",
            "Interesting approach. Why did you choose this method?",
            "Can you walk me through your thought process?",
            "What led you to this conclusion?"
        ]
        return np.random.choice(prompts)


class StudentAgent(BaseAgent):
    """
    Student Agent (S): Primary Reasoning Entity
    
    Responsibilities:
    - Generate solution candidates for tasks in B (EduBench/OpenLearnLM)
    - Process feedback and refine solutions
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        super().__init__(AgentRole.STUDENT, config)
        self.solution_candidates: List[str] = []
        self.refinement_count: int = 0
    
    def process_message(self, message: Message) -> Optional[Message]:
        """Process feedback/guidance and generate solution attempt."""
        self.update_state(message)
        
        if message.sender == AgentRole.REVIEWER:
            # Critique received - trigger refinement
            return self._handle_critique(message)
        elif message.sender == AgentRole.TUTOR:
            # Guidance received - incorporate hints
            return self._handle_guidance(message)
        
        return None
    
    def generate_response(self, context: Dict[str, Any]) -> str:
        """Generate a solution candidate."""
        task = context.get("task", "")
        previous_solution = context.get("previous_solution", "")
        critique = context.get("critique", "")
        guidance = context.get("guidance", "")
        
        if critique:
            # Refining based on critique
            return self._refine_with_critique(previous_solution, critique)
        elif guidance:
            # Incorporating tutor guidance
            return self._incorporate_guidance(task, guidance)
        else:
            # Initial solution generation
            return self._generate_initial_solution(task)
    
    def generate_solution(self, task: str) -> Message:
        """Generate initial solution for a task."""
        self.state.current_task = task
        
        solution = self.generate_response({"task": task})
        self.solution_candidates.append(solution)
        
        return Message(
            sender=self.role,
            receiver=AgentRole.REVIEWER,  # Submit to reviewer
            content=solution,
            timestep=len(self.state.history) + 1
        )
    
    def _handle_critique(self, critique: Message) -> Message:
        """Handle critique from Reviewer and refine solution."""
        self.refinement_count += 1
        
        refined_solution = self.generate_response({
            "task": self.state.current_task,
            "previous_solution": self.solution_candidates[-1] if self.solution_candidates else "",
            "critique": critique.content
        })
        
        self.solution_candidates.append(refined_solution)
        
        return Message(
            sender=self.role,
            receiver=AgentRole.REVIEWER,
            content=refined_solution,
            timestep=critique.timestep + 1,
            metadata={"refinement_round": self.refinement_count}
        )
    
    def _handle_guidance(self, guidance: Message) -> Optional[Message]:
        """Incorporate tutor guidance into reasoning."""
        if not self.state.current_task:
            return None
        
        # Generate new solution incorporating guidance
        improved_solution = self.generate_response({
            "task": self.state.current_task,
            "guidance": guidance.content,
            "previous_solution": self.solution_candidates[-1] if self.solution_candidates else ""
        })
        
        self.solution_candidates.append(improved_solution)
        
        return Message(
            sender=self.role,
            receiver=AgentRole.REVIEWER,
            content=improved_solution,
            timestep=guidance.timestep + 1,
            metadata={"incorporated_guidance": True}
        )
    
    def _generate_initial_solution(self, task: str) -> str:
        """Generate initial solution attempt."""
        # This would typically involve LLM or reasoning system
        # For now, return a template response
        return f"Here is my solution to: {task}\n\n[Solution approach and reasoning]"
    
    def _refine_with_critique(self, previous: str, critique: str) -> str:
        """Refine solution based on critique."""
        return f"Based on the feedback: '{critique}', I've revised my solution:\n\n" \
               f"Previous approach: {previous[:100]}...\n\n" \
               f"Revised solution: [Improved approach addressing the critique]"
    
    def _incorporate_guidance(self, task: str, guidance: str) -> str:
        """Incorporate tutor guidance into solution."""
        return f"Following the guidance: '{guidance}', here's my approach to {task}:\n\n" \
               f"[Solution incorporating the hint]"


class ReviewerAgent(BaseAgent):
    """
    Reviewer Agent (R): Quality-Control Entity
    
    Responsibilities:
    - Scrutinize Student's solutions
    - Generate critique edges (v_{R,t}, v_{S,t+1}) to trigger refinement loops
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        super().__init__(AgentRole.REVIEWER, config)
        self.quality_threshold: float = config.get("quality_threshold", 0.8) if config else 0.8
        self.max_refinement_rounds: int = config.get("max_rounds", 5) if config else 5
    
    def process_message(self, message: Message) -> Optional[Message]:
        """Review solution and generate critique if needed."""
        self.update_state(message)
        
        if message.sender == AgentRole.STUDENT:
            return self._review_solution(message)
        
        return None
    
    def generate_response(self, context: Dict[str, Any]) -> str:
        """Generate critique or approval."""
        solution = context.get("solution", "")
        quality_score = context.get("quality_score", 0.5)
        
        if quality_score >= self.quality_threshold:
            return f"APPROVED: Solution is correct and well-reasoned."
        
        # Generate constructive critique
        issues = self._identify_issues(solution, quality_score)
        critique_parts = []
        
        if issues["completeness"] < 0.7:
            critique_parts.append("Your solution is incomplete. Consider addressing all aspects of the problem.")
        
        if issues["correctness"] < 0.7:
            critique_parts.append("There are errors in your reasoning. Please review your approach.")
        
        if issues["clarity"] < 0.7:
            critique_parts.append("Your explanation could be clearer. Try to structure your thoughts better.")
        
        if not critique_parts:
            critique_parts.append("Good effort, but there's room for improvement. Review and refine your solution.")
        
        return " ".join(critique_parts)
    
    def _review_solution(self, solution_msg: Message) -> Optional[Message]:
        """
        Review student solution and decide:
        - Approve: Send to Coordinator
        - Reject: Send critique to Student
        """
        quality_score = self._assess_quality(solution_msg.content)
        
        # Check refinement limit
        refinement_round = solution_msg.metadata.get("refinement_round", 0)
        force_approve = refinement_round >= self.max_refinement_rounds
        
        if quality_score >= self.quality_threshold or force_approve:
            # Solution meets quality - approve
            return Message(
                sender=self.role,
                receiver=AgentRole.COORDINATOR,
                content=f"APPROVED: {solution_msg.content}",
                timestep=solution_msg.timestep + 1,
                metadata={"quality_score": quality_score, "approved": True}
            )
        else:
            # Generate critique to trigger refinement
            critique = self.generate_response({
                "solution": solution_msg.content,
                "quality_score": quality_score
            })
            
            return Message(
                sender=self.role,
                receiver=AgentRole.STUDENT,
                content=critique,
                timestep=solution_msg.timestep + 1,
                metadata={"quality_score": quality_score, "approved": False}
            )
    
    def _assess_quality(self, solution: str) -> float:
        """
        Assess solution quality.
        Returns score in [0, 1].
        """
        # Multi-dimensional quality assessment
        completeness = self._check_completeness(solution)
        correctness = self._check_correctness(solution)
        clarity = self._check_clarity(solution)
        reasoning = self._check_reasoning(solution)
        
        # Weighted average
        weights = [0.3, 0.4, 0.15, 0.15]
        quality_score = np.average(
            [completeness, correctness, clarity, reasoning],
            weights=weights
        )
        
        return quality_score
    
    def _identify_issues(self, solution: str, quality_score: float) -> Dict[str, float]:
        """Identify specific issues in the solution."""
        return {
            "completeness": self._check_completeness(solution),
            "correctness": self._check_correctness(solution),
            "clarity": self._check_clarity(solution),
            "reasoning": self._check_reasoning(solution)
        }
    
    def _check_completeness(self, solution: str) -> float:
        """Check if solution is complete."""
        # Basic heuristic: longer solutions tend to be more complete
        word_count = len(solution.split())
        return min(word_count / 50.0, 1.0)  # Expect ~50 words for completeness
    
    def _check_correctness(self, solution: str) -> float:
        """Check solution correctness."""
        # Look for indicators of correct reasoning
        positive_indicators = ["therefore", "thus", "because", "proven", "correct"]
        negative_indicators = ["error", "wrong", "mistake", "incorrect", "not sure"]
        
        positive_count = sum(1 for ind in positive_indicators if ind in solution.lower())
        negative_count = sum(1 for ind in negative_indicators if ind in solution.lower())
        
        score = 0.5 + (positive_count * 0.1) - (negative_count * 0.15)
        return max(0.0, min(score, 1.0))
    
    def _check_clarity(self, solution: str) -> float:
        """Check solution clarity."""
        # Check for structured presentation
        has_structure = any(marker in solution for marker in ["1.", "2.", "Step", "First", "Finally"])
        sentence_count = solution.count('.') + solution.count('?') + solution.count('!')
        
        clarity = 0.4
        if has_structure:
            clarity += 0.3
        if 3 <= sentence_count <= 10:
            clarity += 0.3
        
        return min(clarity, 1.0)
    
    def _check_reasoning(self, solution: str) -> float:
        """Check depth of reasoning."""
        reasoning_indicators = ["because", "therefore", "thus", "since", "given", "implies"]
        count = sum(1 for ind in reasoning_indicators if ind in solution.lower())
        return min(count / 3.0, 1.0)


class CoordinatorAgent(BaseAgent):
    """
    Coordinator Agent (C): Meta-Controller
    
    Responsibilities:
    - Monitor the graph topology G_t
    - Select the next active edge based on discovered motif library
    - Implement Graph-Informed Adaptive Routing
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        super().__init__(AgentRole.COORDINATOR, config)
        self.motif_library: Optional['MotifLibrary'] = None
        self.gamma: float = config.get("gamma", 1.0) if config else 1.0  # Scaling factor
        self.current_graph: Optional['MultiAgentInteractionGraph'] = None
    
    def set_motif_library(self, library: 'MotifLibrary') -> None:
        """Set the motif library K for adaptive routing."""
        self.motif_library = library
    
    def update_graph(self, graph: 'MultiAgentInteractionGraph') -> None:
        """Update current graph state G_t."""
        self.current_graph = graph
    
    def process_message(self, message: Message) -> Optional[Message]:
        """Process incoming message and coordinate next action."""
        self.update_state(message)
        
        # If approved, task is complete
        if message.metadata.get("approved", False):
            return None
        
        # Select next edge based on motif-informed routing
        next_edge = self.select_next_edge()
        
        if next_edge:
            # Direct the appropriate agent to take action
            return self._coordinate_action(next_edge)
        
        return None
    
    def generate_response(self, context: Dict[str, Any]) -> str:
        """Generate coordination directive."""
        target_agent = context.get("target_agent")
        action_type = context.get("action_type", "proceed")
        
        directives = {
            AgentRole.TUTOR: "Provide guidance to the student.",
            AgentRole.STUDENT: "Continue working on the solution.",
            AgentRole.REVIEWER: "Review the student's work.",
        }
        
        return directives.get(target_agent, "Proceed with next step.")
    
    def select_next_edge(self) -> Optional[TemporalEdge]:
        """
        Graph-Informed Adaptive Routing.
        
        Compute transition probability for next edge e_{t+1}:
        P(e_{t+1} = (u,v) | G_t) ∝ exp(γ · Sim(G_t ∪ {(u,v)}, K))
        
        where Sim(·) is subgraph isomorphism similarity score
        """
        if self.current_graph is None:
            return None
        
        # Get candidate edges
        candidates = self._generate_candidate_edges()
        
        if not candidates:
            return None
        
        # Compute transition probabilities
        probabilities = self._compute_transition_probabilities(candidates)
        
        # Sample next edge
        selected_idx = np.random.choice(len(candidates), p=probabilities)
        return candidates[selected_idx]
    
    def _generate_candidate_edges(self) -> List[TemporalEdge]:
        """Generate candidate edges for the next timestep."""
        if self.current_graph is None:
            return []
        
        candidates = []
        next_timestep = self.current_graph.max_timestep + 1
        
        # Get the most recent active agents
        recent_nodes = [n for n in self.current_graph.nodes.values() 
                       if n.timestep == self.current_graph.max_timestep]
        
        if not recent_nodes:
            return []
        
        # Generate transitions from recent agents to all possible targets
        for source_node in recent_nodes:
            for target_role in AgentRole:
                # Skip invalid transitions
                if not self._is_valid_transition(source_node.agent, target_role):
                    continue
                
                target_node = TemporalNode(target_role, next_timestep)
                edge = TemporalEdge(
                    source=source_node,
                    target=target_node,
                    features=PedagogicalFeatures()
                )
                candidates.append(edge)
        
        return candidates
    
    def _is_valid_transition(self, source: AgentRole, target: AgentRole) -> bool:
        """Check if transition is valid."""
        valid_transitions = {
            AgentRole.STUDENT: {AgentRole.REVIEWER, AgentRole.TUTOR},
            AgentRole.TUTOR: {AgentRole.STUDENT},
            AgentRole.REVIEWER: {AgentRole.STUDENT, AgentRole.COORDINATOR},
            AgentRole.COORDINATOR: {AgentRole.TUTOR, AgentRole.STUDENT}
        }
        return target in valid_transitions.get(source, set())
    
    def _compute_transition_probabilities(
        self,
        candidates: List[TemporalEdge]
    ) -> np.ndarray:
        """
        Compute P(e_{t+1} = (u,v) | G_t) for all candidates.
        """
        scores = []
        
        for edge in candidates:
            # Compute similarity with motif library
            sim_score = self._compute_similarity(edge)
            scores.append(self.gamma * sim_score)
        
        # Softmax to get probabilities
        scores = np.array(scores)
        if len(scores) == 0:
            return np.array([])
        
        exp_scores = np.exp(scores - np.max(scores))  # Numerical stability
        probabilities = exp_scores / exp_scores.sum()
        
        return probabilities
    
    def _compute_similarity(self, candidate_edge: TemporalEdge) -> float:
        """
        Compute Sim(G_t ∪ {(u,v)}, K) - subgraph isomorphism similarity.
        """
        if self.motif_library is None or self.current_graph is None:
            return 0.5  # Neutral score
        
        # Simple pattern matching based on agent roles
        # Check if adding this edge completes or progresses toward known motifs
        
        # Get current pattern
        current_pattern = self._extract_pattern(self.current_graph)
        
        # Simulate adding the edge
        extended_pattern = current_pattern + [candidate_edge.target.agent]
        
        # Check similarity with motif patterns
        max_similarity = 0.0
        for motif in self.motif_library.motifs.values():
            motif_pattern = self._extract_motif_pattern(motif)
            similarity = self._pattern_similarity(extended_pattern, motif_pattern)
            
            # Weight by motif quality
            weighted_sim = similarity * (motif.z_score + motif.mutual_information) / 2.0
            max_similarity = max(max_similarity, weighted_sim)
        
        return max_similarity
    
    def _extract_pattern(self, graph) -> List[AgentRole]:
        """Extract agent sequence from graph."""
        sorted_nodes = sorted(graph.nodes.values(), key=lambda n: n.timestep)
        return [n.agent for n in sorted_nodes]
    
    def _extract_motif_pattern(self, motif) -> List[AgentRole]:
        """Extract agent sequence from motif."""
        sorted_nodes = sorted(motif.nodes, key=lambda n: n.timestep)
        return [n.agent for n in sorted_nodes]
    
    def _pattern_similarity(self, pattern1: List[AgentRole], pattern2: List[AgentRole]) -> float:
        """Compute similarity between two patterns."""
        if not pattern1 or not pattern2:
            return 0.0
        
        # Check for suffix match (recent pattern continuation)
        max_match_len = 0
        for i in range(1, min(len(pattern1), len(pattern2)) + 1):
            if pattern1[-i:] == pattern2[:i]:
                max_match_len = i
        
        return max_match_len / len(pattern2)
    
    def _coordinate_action(self, edge: TemporalEdge) -> Message:
        """Create coordination message to trigger the selected edge."""
        return Message(
            sender=self.role,
            receiver=edge.target.agent,
            content=f"COORDINATE: Action directed to {edge.target.agent.value}",
            timestep=self.current_graph.max_timestep + 1 if self.current_graph else 0,
            metadata={"directed_edge": edge.id}
        )


class MultiAgentSystem:
    """
    Multi-Agent System (MAS) that orchestrates all agents.
    
    The MAS actively self-organizes into topological structures
    known to yield high-quality educational outcomes.
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        
        # Initialize agents
        self.tutor = TutorAgent(config.get("tutor", {}))
        self.student = StudentAgent(config.get("student", {}))
        self.reviewer = ReviewerAgent(config.get("reviewer", {}))
        self.coordinator = CoordinatorAgent(config.get("coordinator", {}))
        
        self.agents = {
            AgentRole.TUTOR: self.tutor,
            AgentRole.STUDENT: self.student,
            AgentRole.REVIEWER: self.reviewer,
            AgentRole.COORDINATOR: self.coordinator
        }
        
        self.message_log: List[Message] = []
    
    def set_motif_library(self, library: 'MotifLibrary') -> None:
        """Set motif library for coordinator."""
        self.coordinator.set_motif_library(library)
    
    def run_task(self, task: str, max_iterations: int = 20) -> List[Message]:
        """
        Run the MAS on a given task.
        
        Returns the complete message log.
        """
        self.message_log = []
        
        # Initialize: Student generates first solution
        initial_msg = self.student.generate_solution(task)
        self.message_log.append(initial_msg)
        
        current_msg = initial_msg
        iteration = 0
        
        while iteration < max_iterations:
            # Route message to appropriate agent
            target_agent = self.agents[current_msg.receiver]
            response = target_agent.process_message(current_msg)
            
            if response is None:
                break
            
            self.message_log.append(response)
            
            # Check for task completion
            if response.metadata.get("approved", False):
                break
            
            current_msg = response
            iteration += 1
        
        return self.message_log
    
    def reset(self) -> None:
        """Reset all agents."""
        for agent in self.agents.values():
            agent.reset()
        self.message_log = []
