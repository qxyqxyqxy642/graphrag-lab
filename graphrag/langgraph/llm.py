"""封装 Ollama Qwen 推理接口，方便在 LangGraph 节点中复用。"""
from typing import Optional, Dict, Any
from langchain_community.llms import Ollama


def create_qwen_llm(
    model: str = "qwen-7b",
    base_url: str = "http://localhost:11434",
    temperature: float = 0.1,
    lora_adapter: Optional[str] = None,
    extra_options: Optional[Dict[str, Any]] = None,
) -> Ollama:
    """创建 Ollama LLM 客户端。

    参数
    ----
    model: Ollama 已拉取的模型名，例如 "qwen-7b" 或带标签的 "qwen-7b:latest"。
    base_url: Ollama 服务地址。
    temperature: 生成温度。
    lora_adapter: 可选的 LoRA 适配器名，若已在 Ollama 侧注册。
    extra_options: 额外透传给 Ollama 的参数，如 num_ctx、top_p。
    """

    # 最新版 Pydantic 校验更严格，Ollama 不再接受 options 中多余键
    options: Dict[str, Any] = {}
    if lora_adapter:
        options["lora"] = lora_adapter
    if extra_options:
        options.update(extra_options)

    kwargs = dict(model=model, base_url=base_url, temperature=temperature)
    if options:
        kwargs["options"] = options

    return Ollama(**kwargs)
