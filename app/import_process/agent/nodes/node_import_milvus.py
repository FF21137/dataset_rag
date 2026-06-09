
import os
import sys
from enum import auto
from typing import List, Dict, Any
# 导入Milvus相关依赖
from pymilvus import DataType
# 导入自定义模块
from app.import_process.agent.state import ImportGraphState
from app.clients.milvus_utils import get_milvus_client
from app.utils.task_utils import add_running_task, add_done_task
from app.core.logger import logger
from app.conf.milvus_config import milvus_config

# 从配置文件读取切片集合名称，与配置解耦，便于环境切换
CHUNKS_COLLECTION_NAME = milvus_config.chunks_collection


def step_2_prepare_collection(state):
    """
    创建chunks对应的集合
    :param state:
    :return:
    """
    # 1. 获取 Milvus 客户端
    milvus_client = get_milvus_client()
    # 2. 判断是否存在集合
    if not milvus_client.has_collection(collection_name=milvus_config.chunks_collection):
        # 创建集合
        # 创建集合对应的列信息
        schema = milvus_client.create_schema(
            auto_id=True,       # 主键自增长
            enable_dynamic_field=True,  # 动态字段
        )

        # add fields to schema
        schema.add_field(field_name="chunk_id",datatype=DataType.INT64, is_primary=True,auto_id= True)
        schema.add_field(field_name="item_name",datatype=DataType.VARCHAR, max_length=65535)
        schema.add_field(field_name="file_title",datatype=DataType.VARCHAR, max_length=65535)
        schema.add_field(field_name="content",datatype=DataType.VARCHAR, max_length=65535)
        schema.add_field(field_name="title",datatype=DataType.VARCHAR, max_length=65535)
        schema.add_field(field_name="parent_title",datatype=DataType.VARCHAR, max_length=65535)
        schema.add_field(field_name="part",datatype=DataType.INT8)
        schema.add_field(field_name="dense_vector",datatype=DataType.FLOAT_VECTOR,dim=1024)
        schema.add_field(field_name="sparse_vector",datatype=DataType.SPARSE_FLOAT_VECTOR)
    # 查询快, 配置索引
    index_params = milvus_client.prepare_index_params()

    index_params.add_index(
        field_name="dense_vector",
        index_name="dense_vector_index",
        # HNSW(Hierarchical Navigable Small Worlds)是目前性能最好, 最常用的基于图的索引,检索速度极快,精度极高
        index_type="HNSW",
        # 使用cosins作为稠密向量相似度计算
        metric_type="COSINE",
        # M: 图中每个节点的最大连接数
        # efConstruction: 构建索引时的搜索范围(越大精度越高 )
        params={"M": 32, "efConstruction": 300}
    )
    index_params.add_index(

        field_name="sparse_vector",
        index_name="sparse_vector_index",
        index_type="sparse_inverted_index",
        metric_type="IP",
        params={"inverted_index_algo": "DAAT_MAXSCORE", "quantization": "none"}
    )
    # 创建集合
    milvus_client.create_collection(
        collection_name=milvus_config.chunks_collection,
        schema=schema,
        index_params=index_params
    )
    return milvus_client


def step_3_delete_old_data(milvus_client, item_name):
    """
    根据item_name删除旧数据
    :param milvus_client:
    :param item_name:
    :return:
    """
    milvus_client.delete(
        collection_name=CHUNKS_COLLECTION_NAME,
        filter=f"item_name=='{item_name}'"
    )
    milvus_client.load_collection(collection_name=CHUNKS_COLLECTION_NAME)


def step_4_insert_chunks(chunks, milvus_client):
    """
    插入集合数据
    :param chunks:
    :return:
    """
    insert_result = milvus_client.insert(collection_name=CHUNKS_COLLECTION_NAME, data= chunks)
    # 成功插入了几条
    insert_count = insert_result.get("insert_count")
    logger.info(f"成功插入了 {insert_count} 条数据")

    # 获取插入的id
    ids = insert_result.get("ids",[])
    if ids and len(ids) ==len( chunks):
        for index, chunk in enumerate(chunks):
            chunks['chunk_id'] = ids[index]

    return chunks


def node_import_milvus(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 导入向量库 (node_import_milvus)
    为什么叫这个名字: 将处理好的向量数据写入 Milvus 数据库。
    未来要实现:
    1. 连接 Milvus。
    2. 根据 item_name 删除旧数据 (幂等性)。
    3. 批量插入新的向量数据。
    """
    function_name = sys._getframe().f_code.co_name
    logger.info(f">>> [{function_name}]开始执行了！现在的状态为：{state}")
    add_running_task(state['task_id'], function_name)
    try:
        # 1. 获取输入的数据
        chunks = state.get("chunks")
        if not chunks:
                logger.error(">>> chunks参数错误！请检查！")
                raise ValueError(">>> chunks参数错误！请检查！")
        # 2. 没有集合创建集合
        milvus_client = step_2_prepare_collection(state)
        # 3. 删除旧数据
        step_3_delete_old_data(milvus_client, chunks[0]['item_name'])
        # 4. 批量插入新的向量数据
        with_id_chunks = step_4_insert_chunks(chunks, milvus_client)

        # 5.更新状态
        state['chunks'] = with_id_chunks

    except Exception as e:
        # 错误处理
        logger.error(f">>> [{function_name}]执行失败！错误信息为：{e}")
        raise  # 终止

    finally:
        logger.info(f">>> [{function_name}]开始结束了！现在的状态为：{state}")
        add_done_task(state['task_id'], function_name)

    return state

