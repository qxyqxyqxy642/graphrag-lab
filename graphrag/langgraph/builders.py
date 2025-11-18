"""LangGraph workflow 构建工具"""
from typing import Dict, Any
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from .state import GraphState
from .router import route
from .fusion import fuse_context
from .retrievers import GraphRetriever, VectorRetriever
from .synthesizer import synthesize, critique
from .llm import create_qwen_llm
from .supervisor import create_gpt_supervisor


NODE_ROUTE = "router"
NODE_GRAPH = "graph_retriever"
NODE_VECTOR = "vector_retriever"
NODE_FUSION = "fusion"
NODE_SYNTH = "synthesizer"
NODE_CRITIC = "critic"
NODE_SUPERVISOR = "supervisor"
NODE_DONE = "recorder"


def build_graph_workflow(config: Dict[str, Any]):
    """生成 LangGraph workflow。

    config 字段示例：
    {
        "neo4j": {"uri": "bolt://localhost:7687", "user": "neo4j", "password": "***", "vector_index": "paper_vectors"},
        "llm": {"model": "qwen-7b", "base_url": "http://localhost:11434"},
        "supervisor": {"model": "gpt-4o-mini"},
    }
    """

    graph = StateGraph(GraphState, checkpointer=MemorySaver())

    neo4j_conf = config.get("neo4j", {})
    graph_retriever = GraphRetriever(
        uri=neo4j_conf.get("uri"),
        user=neo4j_conf.get("user"),
        password=neo4j_conf.get("password"),
        top_k=neo4j_conf.get("graph_top_k", 5),
    )
    vector_retriever = VectorRetriever(
        uri=neo4j_conf.get("uri"),
        user=neo4j_conf.get("user"),
        password=neo4j_conf.get("password"),
        index_name=neo4j_conf.get("vector_index"),
        top_k=neo4j_conf.get("vector_top_k", 5),
    )

    qwen_llm = create_qwen_llm(**config.get("llm", {}))
    supervisor_conf = config.get("supervisor")
    has_supervisor = bool(supervisor_conf and supervisor_conf.get("model"))
    supervisor_llm = create_gpt_supervisor(supervisor_conf) if has_supervisor else None

    graph.add_node(NODE_ROUTE, lambda s: _route_node(s))
    graph.add_node(NODE_GRAPH, graph_retriever)
    graph.add_node(NODE_VECTOR, vector_retriever)
    graph.add_node(NODE_FUSION, lambda s: fuse_context(s))
    graph.add_node(NODE_SYNTH, lambda s: synthesize(s, qwen_llm))
    graph.add_node(NODE_CRITIC, lambda s: critique(s, qwen_llm))
    if has_supervisor:
        graph.add_node(NODE_SUPERVISOR, lambda s: supervisor_llm.supervise(s))
    graph.add_node(NODE_DONE, lambda s: s)

    graph.add_edge(START, NODE_ROUTE)
    graph.add_conditional_edges(NODE_ROUTE, _routing_edges)

    def after_retrieval(state: GraphState) -> str:
        return NODE_FUSION

    graph.add_edge(NODE_GRAPH, NODE_VECTOR)
    graph.add_edge(NODE_VECTOR, NODE_FUSION)

    graph.add_edge(NODE_FUSION, NODE_SYNTH)
    graph.add_edge(NODE_SYNTH, NODE_CRITIC)

    def critic_next(state: GraphState) -> str:
        if state.need_more_context:
            return NODE_ROUTE
        return NODE_SUPERVISOR if has_supervisor else NODE_DONE

    graph.add_conditional_edges(NODE_CRITIC, critic_next)
    if has_supervisor:
        graph.add_edge(NODE_SUPERVISOR, NODE_DONE)
    graph.add_edge(NODE_DONE, END)

    return graph.compile()


def _route_node(state: GraphState) -> GraphState:
    decision = route(state)
    state.routing_decision = decision
    return state


def _routing_edges(state: GraphState):
    decision = state.routing_decision or "both"
    if decision == "graph":
        return NODE_GRAPH
    if decision == "vector":
        return NODE_VECTOR
    return NODE_GRAPH
