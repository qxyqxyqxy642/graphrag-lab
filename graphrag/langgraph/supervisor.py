"""使用 GPT API 作为 LangGraph 的外部监督节点"""
from typing import Dict, Any
from langchain_openai import ChatOpenAI

from .state import GraphState


SUPERVISOR_TEMPLATE = """你是一名审稿人，评估下述回答是否逻辑自洽、是否引用充分。
若通过，请输出 OK，并保留一句简短评语；若不通过，输出 REVISE 并说明缺陷。

问题：{query}
答案：{answer}
日志：{logs}
"""


class SupervisorLLM:
    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.0, **kwargs):
        self.llm = ChatOpenAI(model=model, temperature=temperature, **kwargs)

    def supervise(self, state: GraphState) -> GraphState:
        prompt = SUPERVISOR_TEMPLATE.format(
            query=state.query,
            answer=state.answer or "",
            logs="\n".join(state.logs),
        )
        result = self.llm.invoke(prompt).content.strip()
        state.logs.append(f"Supervisor: {result}")
        return state


def create_gpt_supervisor(cfg: Dict[str, Any]) -> SupervisorLLM:
    return SupervisorLLM(**cfg)
