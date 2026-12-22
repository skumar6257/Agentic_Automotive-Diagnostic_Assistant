"""
Phase 8.1: Pydantic Structured Output Schemas & Safe Invocation Helper
Replaces brittle regex/string parsing with schema-enforced LLM responses,
while preserving token telemetry (include_raw=True) and local text fallback.
"""

from typing import Any, Dict, Literal, Optional, Tuple, Type
from pydantic import BaseModel, Field

class RouterClassification(BaseModel):
    reasoning: str = Field(..., description="Brief explanation for routing complexity choice.")
    complexity: Literal["SIMPLE", "COMPLEX"] = Field(
        ...,
        description="SIMPLE for definitions/conceptual Q&A; COMPLEX for active vehicle faults or repairs.",
    )

class SupervisorTriage(BaseModel):
    reasoning: str = Field(..., description="Step-by-step triage rationale before dispatching specialists.")
    decision: Literal["ELECTRICAL", "MECHANICAL", "BOTH"] = Field(
        ...,
        description="Which specialist domain(s) must investigate this diagnostic fault.",
    )

class CritiqueVerdict(BaseModel):
    reasoning: str = Field(..., description="Audit of each diagnostic step against manuals, web results, and MCP inventory.")
    score: int = Field(..., ge=1, le=10, description="Strict quality & safety score from 1 to 10.")
    status: Literal["APPROVED", "REJECTED"] = Field(
        ...,
        description="APPROVED only if score >= 8, otherwise REJECTED.",
    )
    feedback: str = Field(..., description="Actionable technical feedback explaining approval or required fixes.")

def invoke_structured(
    llm: Any,
    schema: Type[BaseModel],
    prompt: Any,
    variables: Dict[str, Any],
) -> Tuple[Optional[BaseModel], Any]:
    """
    Invokes `prompt | llm.with_structured_output(schema, include_raw=True)`.
    Returns (parsed_pydantic_obj_or_None, raw_ai_message).
    Falls back cleanly to standard chain invocation if a local model lacks JSON schema support.
    """    
    try:
        structured_llm = llm.with_structured_output(schema, include_raw=True)
        chain = prompt | structured_llm
        result = chain.invoke(variables)

        if isinstance(result, dict):
            parsed = result.get("parsed")
            raw = result.get("raw")
            if isinstance(parsed, schema):
                return parsed, raw
            return None, raw

        if isinstance(result, schema):
            return result, result

         # e.g. mocked chain returning an AIMessage directly
        return None, result
    except Exception as e:
        print(f"-> [Structured Output] Falling back to text mode ({type(e).__name__}: {e})")
        raw_msg = (prompt | llm).invoke(variables)
        return None, raw_msg