"""src.research_candidate — Research Candidate Model and lifecycle types.

v1 exports:
    ResearchHypothesis                      Structured research hypothesis.
    CandidateStatus                         Lifecycle status enum.
    ResearchCandidate                       Central composed research object.
    ResearchCandidateValidationResult       Outcome of a validation run.
    ResearchCandidateValidator              End-to-end validator.
    research_candidate_to_json              Deterministic JSON serialization helper.
    ResearchCandidateToQuantDSLAdapter      Bridge to QuantStrategyDSL (Phase 13B).
    ResearchCandidateToStrategySpecAdapter  Full pipeline bridge to StrategySpec (Phase 13C).
    ResearchCandidateRepairResult           Outcome of a repair pass (Phase 20D).
    ResearchCandidateRepairService          Deterministic constraint repair (Phase 20D).
"""

from src.research_candidate.adapter import (
    ResearchCandidateToQuantDSLAdapter,
    ResearchCandidateToStrategySpecAdapter,
)
from src.research_candidate.model import (
    CandidateStatus,
    ResearchCandidate,
    ResearchCandidateValidationResult,
    ResearchCandidateValidator,
    ResearchHypothesis,
    research_candidate_to_json,
)
from src.research_candidate.repair import (
    ResearchCandidateRepairResult,
    ResearchCandidateRepairService,
)

__all__ = [
    "CandidateStatus",
    "ResearchCandidate",
    "ResearchCandidateRepairResult",
    "ResearchCandidateRepairService",
    "ResearchCandidateToQuantDSLAdapter",
    "ResearchCandidateToStrategySpecAdapter",
    "ResearchCandidateValidationResult",
    "ResearchCandidateValidator",
    "ResearchHypothesis",
    "research_candidate_to_json",
]
