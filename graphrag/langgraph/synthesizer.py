"""答案生成与审阅节点。"""
from typing import List
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

from .state import GraphState, ContextChunk, Reference


ANSWER_TEMPLATE = """你是专家，请用中文回答用户问题。使用提供的上下文，不要编造。

用户问题：{query}

上下文：
{context}

要求：
- 给出简洁答案
- 用 [refX] 标注引用，按出现顺序编号
- 若信息不足，明确说明需要更多资料
"""

CRITIC_TEMPLATE = """请审阅下面的答案是否充分覆盖上下文中的关键事实，引用是否齐全。
若不充分，输出 NEED_MORE；否则输出 OK。

答案：{answer}
上下文：
{context}
"""


def _format_context(chunks: List[ContextChunk]) -> str:
    lines = []
    for idx, c in enumerate(chunks, start=1):
        lines.append(f"[ref{idx}] {c.content}")
    return "\n".join(lines)


def synthesize(state: GraphState, llm) -> GraphState:
    ctx_text = _format_context(state.fused_context)
    prompt = PromptTemplate.from_template(ANSWER_TEMPLATE)
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"query": state.query, "context": ctx_text})
    state.answer = answer
    # 简单生成引用列表，与 fused_context 顺序对齐
    state.references = [Reference(doc_id=chunk.metadata.get("doc_id")) for chunk in state.fused_context]
    state.logs.append("Synthesizer 生成答案")
    return state


def critique(state: GraphState, llm) -> GraphState:
    ctx_text = _format_context(state.fused_context)
    prompt = PromptTemplate.from_template(CRITIC_TEMPLATE)
    chain = prompt | llm | StrOutputParser()
    verdict = chain.invoke({"answer": state.answer, "context": ctx_text}).strip().lower()
    state.need_more_context = "need_more" in verdict
    state.logs.append(f"Critic 结果: {verdict}")
    return state
