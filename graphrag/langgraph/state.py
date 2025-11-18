from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ContextChunk(BaseModel):
    """统一的上下文片段结构，兼容图谱与向量检索结果。"""

    source: str  # "graph" 或 "vector"
    content: str
    score: Optional[float] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class Reference(BaseModel):
    """答案引用信息，用于前端或日志展示。"""

    doc_id: Optional[str] = None
    chunk_id: Optional[str] = None
    page: Optional[str] = None
    source: Optional[str] = None


class GraphState(BaseModel):
    """LangGraph 的全局状态。"""

    query: str
    context_graph: List[ContextChunk] = Field(default_factory=list)
    context_vector: List[ContextChunk] = Field(default_factory=list)
    fused_context: List[ContextChunk] = Field(default_factory=list)
    answer: Optional[str] = None
    references: List[Reference] = Field(default_factory=list)
    need_more_context: bool = False
    logs: List[str] = Field(default_factory=list)
    routing_decision: Optional[str] = None

    class Config:
        arbitrary_types_allowed = True
