"""
Data models for the API documentation generator.
Defines the structure for symbols, documentation sections, and metadata.
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any, Literal
from enum import Enum


class SymbolKind(str, Enum):
    """Type of code symbol being documented."""
    FUNCTION = "function"
    CLASS = "class"
    METHOD = "method"
    MODULE = "module"


class Parameter(BaseModel):
    """Represents a function parameter."""
    name: str
    type_hint: Optional[str] = None
    type_guess: Optional[str] = None
    default: Optional[str] = None
    description: Optional[str] = None


class Symbol(BaseModel):
    """Represents a code symbol to be documented."""
    id: str = Field(..., description="Unique identifier for the symbol")
    path: str = Field(..., description="File path relative to repo root")
    kind: SymbolKind
    language: str = "python"
    name: str
    signature: str
    parameters: List[Parameter] = []
    return_hint: Optional[str] = None
    return_guess: Optional[str] = None
    raises: List[str] = []
    body_tokens: List[str] = []
    calls: List[str] = []
    doc_existing: Optional[str] = None
    line_start: int
    line_end: int


class DocSection(BaseModel):
    """Represents a section of generated documentation."""
    name: str
    content: str
    confidence: float = 0.0


class GeneratedDoc(BaseModel):
    """Complete generated documentation for a symbol."""
    symbol_id: str
    symbol: Symbol
    sections: List[DocSection]
    overall_confidence: float
    model_used: str
    generated_at: str
    validation_results: Dict[str, Any] = {}


class ValidationResult(BaseModel):
    """Results from validating generated documentation."""
    validator_name: str
    passed: bool
    issues: List[str] = []
    confidence_penalty: float = 0.0


class ManifestEntry(BaseModel):
    """Entry in the documentation manifest."""
    symbol_id: str
    path: str
    status: Literal["new", "updated", "unchanged", "stale"]
    confidence: float
    last_updated: str
    hash: str


class Metrics(BaseModel):
    """Overall generation metrics."""
    timestamp: str
    symbols_processed: int
    param_coverage: float
    return_fidelity: float
    exception_precision: float
    exception_recall: float
    example_pass_rate: float
    hallucination_rate: float
    avg_latency_sec: float
