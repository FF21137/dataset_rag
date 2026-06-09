
from app.core.logger import logger
from app.import_process.agent.state import ImportGraphState
import sys
import os
from typing import Any, List, Dict

from app.import_process.agent.state import ImportGraphState
from app.lm.embedding_utils import get_bge_m3_ef, generate_embeddings
from app.utils.task_utils import add_running_task,add_done_task
from app.core.logger import logger
def node_bge_embedding(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 向量化 (node_bge_embedding)
    为什么叫这个名字: 使用 BGE-M3 模型将文本转换为向量 (Embedding)。
    未来要实现:
    1. 加载 BGE-M3 模型。
    2. 对每个 Chunk 的文本进行 Dense (稠密) 和 Sparse (稀疏) 向量化。
    3. 准备好写入 Milvus 的数据格式。
    """
    function_name = sys._getframe().f_code.co_name
    logger.info(f">>> [{function_name}]开始执行了！现在的状态为：{state}")
    add_running_task(state['task_id'], function_name)
    logger.info("---- BGE-M3文本向量化启动 ----")

    try:
        # 获取要生成的向量的chunks
        chunks = state.get("chunks")
        if not chunks or not isinstance(chunks, list):
            logger.error(">>> chunks参数错误！请检查！")
            raise ValueError(">>> chunks参数错误！请检查！")
        # 给每个chunks生成向量
        # 2.1 获取BGE-M3模型客户端
        # 2.2 批量生成向量

        # 存储处理完的chunks
        final_chunks = []
        # 批次
        batch_size = 5
        # 批次处理
        current_batch_texts = []
        for i in range(0, len(chunks), batch_size):
            # 本批次处理的chunks
            batch_items = chunks[i:i+batch_size]
            for batch_item in batch_items:
                item_name = batch_item.get("name")
                item_content = batch_item.get("content")
                # 将item_name 拼接到item_content的前面
                item_text = f'商品: {item_name}, 内容介绍: {item_content}'
                current_batch_texts.append(item_text)
            # 当前批次生成的向量
            result = generate_embeddings(current_batch_texts)
            # 添加向量到chunks
            for i, chunk in enumerate(batch_items):
                chunk_item = chunk.copy()
                chunk_item['dense_vector'] = result['dense'][i]
                chunk_item['sparse_vector'] = result['sparse'][i]
                final_chunks.append(chunk_item)
        # 批次处理完成, 更新全局状态的 chunks
        state['chunks'] = final_chunks
        logger.info("---- BGE-M3文本向量化完成 ----")



    except Exception as e:
        # 错误处理
        logger.error(f">>> [{function_name}]执行失败！错误信息为：{e}")
        raise  # 终止

    finally:
        logger.info(f">>> [{function_name}]开始结束了！现在的状态为：{state}")
        add_done_task(state['task_id'], function_name)

    return state