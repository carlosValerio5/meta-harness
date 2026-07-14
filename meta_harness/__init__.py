"""meta-harness: a self-improving agent that iterates on its own scaffolding.

Core concepts
-------------
- Harness: a versioned description of the agent's scaffolding (system prompt,
  tool configuration, loop parameters, arbitrary spec).
- Objective: evaluates a harness and returns named metrics; the loop seeks the
  argmax of the scalar objective over all (harness, trace) pairs.
- HarnessArchive: file-system store of every harness + its evaluation, exposing
  the Pareto front over the objective's metric vector.
- TraceMemory: append-only record of the proposer's rationale for each
  iteration, fed back to the proposer on later iterations.
- ContextStore: file-system backed context larger than the model's context
  window; the proposer queries it selectively through tools.
- ProposerAgent: LLM-backed agent that reads the archive, memory, and context
  store, then proposes the next harness together with its rationale.
- MetaHarnessLoop: the iteration loop tying everything together.
"""

from meta_harness.harness import Harness
from meta_harness.objective import Evaluation, Objective, FunctionObjective
from meta_harness.archive import ArchiveEntry, HarnessArchive
from meta_harness.memory import TraceMemory, TraceRecord
from meta_harness.context_store import ContextStore
from meta_harness.proposer import ProposerAgent, Proposal
from meta_harness.loop import MetaHarnessLoop, LoopResult
from meta_harness.codebase import GitRepo, GitError
from meta_harness.code_objective import CommandObjective, WorkspaceObjective
from meta_harness.code_proposer import CodeProposerAgent, CodeProposal
from meta_harness.code_loop import CodebaseLoop
from meta_harness.orchestrator import (
    OrchestratorAgent,
    InferredObjective,
    ObjectiveValidationError,
)

__all__ = [
    "Harness",
    "Evaluation",
    "Objective",
    "FunctionObjective",
    "ArchiveEntry",
    "HarnessArchive",
    "TraceMemory",
    "TraceRecord",
    "ContextStore",
    "ProposerAgent",
    "Proposal",
    "MetaHarnessLoop",
    "LoopResult",
    "GitRepo",
    "GitError",
    "CommandObjective",
    "WorkspaceObjective",
    "CodeProposerAgent",
    "CodeProposal",
    "CodebaseLoop",
    "OrchestratorAgent",
    "InferredObjective",
    "ObjectiveValidationError",
]
