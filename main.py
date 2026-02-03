import logging
from typing import Optional
from main import planner, verifier, critic, constraint, reflector
logger = logging.getLogger(__name__)


class Agent:
    """
    Self-Regulated Learning (SRL) Agent
    Forethought → Performance → Self-Reflection
    """

    def __init__(
        self,
        trajectory,
        analyzer=None,
    ):
        self.planner = planner
        self.constraint = constraint
        self.verifier = verifier
        self.traj = trajectory
        self.critic = critic
        self.reflector = reflector

        self._data_analysis = analyzer
        self.current_step = 0

    # =========================
    # Forethought Phase
    # =========================
    def _forethought(self):
        """
        Generate a single plan 
        No drafting, no search, no optimization.
        """

        local_memory = self.traj.generate_summary()

        constraint_result = self.constraint.step(
            memory=local_memory,
        )
        
        plan = self.planner.step(
            memory=local_memory,
            constraint=constraint_result
        )

        result = self.verifier.step(
            plan=plan,
            constraint=constraint_result
        )

        node = Node(plan=plan, code=result.get("code", ""))
        node.absorb_result(result)

        return node

    # =========================
    # Performance Phase : we get the critic from ai or human
    # =========================
    # AI version
    def _critic(self, node):
        """
        Execute verification as diagnostic feedback only.
        No learning, no policy update, no control flow changes.
        """

        response = self.critic.step(
            node.plan,
            node.result
        )

        node.critic = response.get("critic", "")

        return node

    # =========================
    # Self-Reflection Phase
    # =========================
    def _reflect(self, node, critic=''):
        """
        Post-hoc reflection over execution trajectory.
        Used only for transparency and learner awareness.
        """
        if node.critic:
            self.reflector.step(node, node.critic)
        else:
            self.reflector.step(node, critic)
        
        summary = self.traj.generate_summary()

        return summary

    # =========================
    # Single SRL Cycle
    # =========================
    def step(self):
        """
        One complete SRL cycle:
        Forethought → Performance → Self-Reflection
        """

        logger.info("===== Forethought Phase =====")
        node = self._forethought()

        logger.info("===== Performance Phase =====")
        node = self._critic(node)

        # Store execution trace (no tree, no search)
        self.traj.append(node)

        logger.info("===== Self-Reflection Phase =====")
        summary = self._reflect(node)

        self.current_step += 1
        return node


# =========================
# Supporting Data Structures
# =========================

class Node:
    def __init__(self, plan, code):
        self.plan = plan
        self.code = code
        self.result = None
        self.critic = None

    def absorb_result(self, result):
        """
        Absorb execution result into the node
        """
        self.result = result
        


# =========================
# Utility
# =========================

class Trajectory:
    """
    Maintains the history of execution nodes
    """
    def __init__(self):
        self.nodes = []
    
    def append(self, node):
        """Add a node to the trajectory"""
        self.nodes.append(node)
    
    def generate_summary(self):
        """
        Generate a summary of the trajectory for context
        """
        if not self.nodes:
            return "No previous execution history."
        
        summary = f"Execution history ({len(self.nodes)} steps):\n"
        for i, node in enumerate(self.nodes):
            summary += f"\nStep {i+1}:\n"
            summary += f"  Plan: {node.plan[:100]}...\n" if len(node.plan) > 100 else f"  Plan: {node.plan}\n"
            if node.critic:
                summary += f"  Critic: {node.critic[:100]}...\n" if len(node.critic) > 100 else f"  Critic: {node.critic}\n"
        
        return summary