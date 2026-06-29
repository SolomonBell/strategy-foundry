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

__all__ = [
    "CandidateStatus",
    "ResearchCandidate",
    "ResearchCandidateToQuantDSLAdapter",
    "ResearchCandidateToStrategySpecAdapter",
    "ResearchCandidateValidationResult",
    "ResearchCandidateValidator",
    "ResearchHypothesis",
    "research_candidate_to_json",
]
