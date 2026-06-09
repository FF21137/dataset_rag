
from app.query_process.agent.state import QueryGraphState
import sys

def node_search_embedding(state: QueryGraphState) -> QueryGraphState:
    """
    节点: PDF转Markdown (node_pdf_to_md)
    为什么叫这个名字: 核心任务是将 PDF 非结构化数据转换为 Markdown 结构化数据。
    未来要实现:
    1. 调用 MinerU (magic-pdf) 工具。
    2. 将 PDF 转换成 Markdown 格式。
    3. 将结果保存到 state["md_content"]。
    """
    print(f">>> [Stub] 执行节点: {sys._getframe().f_code.co_name}")
    return { "embedding_chunks": []}