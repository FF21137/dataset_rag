"""
主要目标:
    1. 录用文本大模型识别当前chunk所对应的item_name! 用于区分不同的文档
    2. 使用嵌入模型, 将item_name生成向量存储到向量数据库
    3. 修改state[chunks"] -> chunk{title, parent_title, part, file_title, content, item_name}
实现步骤:
    1. 校验和取值, (file_title, chunks)
    2. 构建上下文环境, 每个chunks取前5-> 拼接成context文本
    3. 调用模型, 拼接提示词, 识别chunks对应的item_name
    5. item_name生成向量, (稠密/稀疏)
    6. 存储向量到向量数据库 kb_item_name(id/ file_title/ item_name/稠密 |稀疏)
"""
# 导入基础库：系统、路径、类型注解（类型注解提升代码可读性和可维护性）
import os
import sys
from typing import List, Dict, Any, Tuple

# 导入Milvus客户端（向量数据库核心操作）、数据类型枚举（定义集合Schema）
from pymilvus import MilvusClient, DataType
# 导入LangChain消息类（标准化大模型对话消息格式）
from langchain_core.messages import SystemMessage, HumanMessage
from sympy.polys.subresultants_qq_zz import res

from app.conf.milvus_config import milvus_config
# 导入自定义模块：
# 1. 流程状态载体：ImportGraphState为LangGraph流程的统一状态管理对象
from app.import_process.agent.state import ImportGraphState
# 2. Milvus工具：获取单例Milvus客户端，实现连接复用
from app.clients.milvus_utils import get_milvus_client
# 3. 大模型工具：获取大模型客户端，统一模型调用入口
from app.lm.lm_utils import get_llm_client
# 4. 向量工具：BGE-M3模型实例、向量生成方法（稠密+稀疏向量）
from app.lm.embedding_utils import get_bge_m3_ef, generate_embeddings
# 5. 稀疏向量工具：归一化处理，保证向量长度为1，提升检索准确性
from app.utils.normalize_sparse_vector import normalize_sparse_vector
# 6. 任务工具：更新任务运行状态，用于任务监控和管理
from app.utils.task_utils import add_running_task, add_done_task
# 7. 日志工具：项目统一日志入口，分级输出（info/warning/error）
from app.core.logger import logger
# 8. 提示词工具：加载本地prompt模板，实现提示词与代码解耦
from app.core.load_prompt import load_prompt

from app.utils.escape_milvus_string_utils import escape_milvus_string

# --- 配置参数 (Configuration) ---
# 大模型识别商品名称的上下文切片数：取前5个切片，避免上下文过长导致大模型输入超限
DEFAULT_ITEM_NAME_CHUNK_K = 5
# 单个切片内容截断长度：防止单切片内容过长，占满大模型上下文
SINGLE_CHUNK_CONTENT_MAX_LEN = 800
# 大模型上下文总字符数上限：适配主流大模型输入限制，默认2500
CONTEXT_TOTAL_MAX_CHARS = 2500
import sys

from app.core.logger import logger
from app.import_process.agent.state import ImportGraphState


def step_1_get_inputs(state: ImportGraphState) -> Tuple[str, List[Dict]]:
    """
    函数功能: 接受并校验数据
    作用:
        1. 从流程状态中获取文件标题, 切片列表
        2. 做多层空值兜底, 避免后续流程因为空值报错
        2. 基础数据类型检验, 保证下游输入有效性
    :param state: 流程状态
    :return: file_title, chunks
    """
    # 1. 多层兜底获取文件标题: 获取文件标题, 默认为空字符串
    file_title = state.get("file_title", "")
    # 2. 多层兜底获取切片列表: 获取切片列表, 默认为空列表
    chunks = state.get("chunks", [])
    if not chunks:
        raise ValueError("chunks没有值，无法继续进行，抛出异常处理！")
    if not file_title:
        # file_title没有值！
        # md_path中获取文件名即可
        file_title = os.path.basename(state.get('md_path'))
        logger.info(f"file_title确实，获取md_path进行截取！{file_title}")
        state['file_title'] = file_title
    logger.info(f"步骤1: 输入加校验完成, 获取到{len( chunks)}个有效片段")
    return  file_title,  chunks


def step_2_build_context(chunks: List[Dict],k: int = DEFAULT_ITEM_NAME_CHUNK_K, max_len: int = CONTEXT_TOTAL_MAX_CHARS) -> str:
    """
    函数功能: 构建大模型商品识别标准化上下文
        1. 限制切片数量, 仅取前k个切片, 避免上下文过长
        2. 限制字符长度, 单切片, 上下文双重字符限制, 适配llm输入上限
        3. 格式化内容, 带序号的格式化内容, 提高大模型识别的精度
        4. 过滤无效切片, 跳过空内容, 非字典类型切片,保证上下文的有效性
    :param chunks: 切片列表
    :param k: 取切片的数量
    :param max_len: 最大字符限制数
    :return:
    """
    # 1. 判断是否为空字符,为空直接返回
    if not chunks:
        return ""
    # 定义列表存储格式化后的{内容
    parts = []
    # 定义变量: 统计字符数
    total_chars = 0

    # 遍历前k个切片,避免上下文长
    for index, chunk in enumerate(chunks[:k]):
        # 跳非字典类型切片, 防止键取值错误
        if not isinstance(chunk, dict):
            logger.debug(f"第{index + 1}是非字典类型切片, 跳过")
            continue
        # 提取切片的标题和内容, 去除首位空格, 过滤无效字符
        chunk_title = chunk.get("title", "").strip()
        chunk_content = chunk.get("content", "").strip()
        # 判断内容或标题是否为空,为空跳过
        if not(chunk_title or chunk_content):
            logger.debug(f"第{index + 1}个切片内容或标题为空, 跳过")
        # 单片段内容截断, 避免单片段内容过长
        if len(chunk_content) > SINGLE_CHUNK_CONTENT_MAX_LEN:
            chunk_content = chunk_content[:SINGLE_CHUNK_CONTENT_MAX_LEN]
            logger.debug(f"第{index + 1}个切片内容过长,截断为{SINGLE_CHUNK_CONTENT_MAX_LEN}个字符")
        # 构建格式化后的内容: 序号 + 标题  + 内容, 提升大模型识别的精度
        piece = f"切片{index + 1}\n标题: {chunk_title}\n内容: {chunk_content}\n"
        # 添加格式化后的内容到列表
        parts.append(piece)
        # 统计字符数
        total_chars += len(piece)

        # 判断字符数是否超过限制数, 超过则
        if total_chars > max_len:
            logger.debug(f"字符数超过限制数{max_len},以停止拼接后续的切片")
            break

    # 拼接成字符串,并去掉空格
    context = "\n\n".join(parts).strip()
    # 最终二次截断
    final_context = context[:max_len]
    logger.info(f"步骤2: 上下文构建完成, 最终上下文长度为{len(final_context)}个字符")
    return final_context



def step_3_call_llm(file_title: str, context: str)-> str:
    """
    函数功能: 调用大模型实现商品名称/型号的精准识别
    核心逻辑:
        1. 上下为空 -> 直接放回file_title
        2. 上下文非空 -> 加载标准化prompt模板, 构建大模型对话消息
        3. 掉用大模型对返回结果做清洗, 过滤无效字符
        4. 大模型返回为空, 调用异常 -> 均返回file_title,保证流程不断
    :param file_title: 处理后的文件标题
    :param context: 步骤2构建的结构化片段上下文
    :return: 清洗后的商品名称
    """
    logger.info("开始执行步骤3: 调用大模型识别商品名称")
    if not context:
        logger.warning("上下文为空,跳过调用大模型, 直接返回file_title作为商品名称")
        return file_title
    try:
        # 加载商品识别prompt模板,
        human_prompt = load_prompt("item_name_recognition", file_title=file_title, context=context)
        # 加载系统提示词, 定义大模型角色, (商品识别专家, 仅返回纯结果)
        system_prompt = load_prompt("product_recognition_system")
        logger.debug(f"大模型调用提示词构建完成, 系统提示词为: {system_prompt}, 人类提示词为: {human_prompt}")
        # 获取大模型客户端, json_model=False, 要去返回纯文本
        llm = get_llm_client(json_mode=False)
        if not llm:
            logger.error("步骤3: 获取大模型客户端失败, 使用文件标题兜底")
            return file_title
        # 标准化大模型对话.提示词,
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=human_prompt)
        ]
        # 调用大模型, 获取结果
        res = llm.invoke(messages=messages)
        # 优先取content字段,若content为空,则返回空字符串
        item_name = getattr(res, "content", "").strip()
        # 清洗结果, 过滤无效字符: 空格, 回车, 换行符,制表符
        item_name = item_name.replace(" ", "").replace("\n", "").replace("\r", "").replace("\t", "")
        # 判断清洗后的商品名称是否为空,为空则返回file_title
        if not item_name:
            logger.warning(f"步骤3: 获取商品名称为空, 使用文件标题作为商品名称")
            return file_title
        logger.info(f"步骤3: 获取商品名称成功, 商品名称为: {item_name}")
        return item_name
    except Exception as e:
        logger.error(f"步骤3: 调用大模型异常, 错误信息为: {e}")
        return file_title


def step_4_upload_chunks(state: ImportGraphState, item_name:str, chunks: List[Dict]):
    """
    函数功能:回填商品名称到流程状态和文本切片
    核心逻辑:
        1. 全局状态更新, 将item_name存入state,供下游所有节点使用
        2. 切片数据补全, 为每个chunks添加item_name,保证数据一致性
        3. 状态同步: 更新state中chunks,确保切片修改全局生效
    :param state: 流程状态对象
    :param item_name: 步骤3识别清洗后的商品名称
    :param chunks: 校验后的chunks列表
    :return:
    """
    # 将商品名称存入全局状态
    state["item_name"] = item_name
    # 遍历chunks, 为每个chunks添加item_name
    for chunk in chunks:
        chunk["item_name"] = item_name
    # 状态同步: 更新state中chunks,确保切片修改全局生效
    state["chunks"] = chunks
    logger.info(f"步骤4: 回填商品名称成功, 共为{len(chunks)}个切片添加item_name字段, 值为: {item_name}")




def step_5_generate_vectors(item_name):
    """
    函数功能: 为商品名称生成BGE-M3稠密和稀疏双向量, (milvus检索核心)
    核心说明:
        稠密向量(dense_vector): BGE-M3固定1024维, 记录文本深层语义信息
        稀疏向量(sparse_vector): 变长键值对, 记录文本关键词, 特征位置信息
    依赖工具:
        generate_embeddings:封装了 BGE-M3嵌入模型,批量生成, 双向量, 兼容单条/批量输入
    :param item_name: 步骤3识别的商品名称(非空,为空时返回空向量)
    :return: (dense_vector, sparse_vector)
    """
    logger.info("开始执行步骤5: 为商品名称生成BGE-M3稠密和稀疏双向量")
    # 非空验证
    if not item_name:
        logger.warning("商品名称为空, 返回空向量")
        return None, None
    try:
        # 调用向量生成工具, 传入列表,支持单条/批量输入
        vector_result= generate_embeddings([item_name])
        # 判断生成的结果是否为空, 不为空才进行后续的解析
        if vector_result and "dense" in vector_result and "sparse" in vector_result:
            # 获取稠密向量, 取批量结果第1个
            dense_vector= vector_result["dense"][0]
            # 获取稀疏向量, 取批量结果第1个
            sparse_vector= vector_result["sparse"][0]
            logger.info(f"步骤5: 为商品名称生成向量成功")
        else:
            logger.warning("步骤5: 获取向量结果为空, 返回空向量")
            dense_vector,sparse_vector = None, None
    except Exception as e:
        logger.error(f"步骤5: 为商品名称生成向量异常, 错误信息为: {e}")
        dense_vector,sparse_vector = None, None
    return dense_vector, sparse_vector

def step_6_save_to_milvus(state: ImportGraphState, file_title: str, item_name: str, dense_vector, sparse_vector):
    """
    函数功能: 将商品名称, 文件标题, 双向量持久化到milvus向量数据库
    核心逻辑:
        1. 配置校验: 检查Milvus连接地址和集名配置, 缺失则跳过
        2. 客户端获取: 获取单例milvus客户端, 连接失败则跳过
        3. 集合初始化: 无集合则创建集合, 有集合则直接使用
        4. 幂等性处理: 删除同名的商品数据, 避免重复村粗
        5. 数据插入: 构造符合Schema的数据, 非空向量才添加
        6. 集合加载: 插入后强制加载集合, 确保数据立即可查
    :param state: 流程状态对象
    :param file_title: 文件标题
    :param item_name: 识别后的商品名称
    :param dense_vector: 稠密向量
    :param sparse_vector: 稀疏向量
    :return:
    """
    # 从环境变量加载配置
    milvus_url = os.environ.get("MILVUS_URL")
    collection_name =  milvus_config.item_name_collection
    # 配置校验: 检查Milvus连接地址和集名配置, 缺失则跳过
    if not all([milvus_url, collection_name]):
        logger.warning("Milvus客户端连接失败：缺少MILVUS_URL或MILVUS_COLLECTION_NAME环境变量配置")
        return

    logger.info("开始执行步骤6: 将商品名称, 文件标题, 双向量持久化到milvus向量数据库")
    try:
    # 获取 Milvus 客户端, 连接失败则跳过
        client = get_milvus_client()
        if not client:
            logger.error("无法获取Milvus客户端, 跳过数据保存")
            return
        # 集合初始化
        if not client.has_collection(collection_name=collection_name):
            logger.info(f"集合{collection_name}不存在, 正在创建集合...")
            # 创建集合: 自曾主键 + 动态字段, 适配灵活的数据存储
            schema = client.create_schema(auto_id=True, enable_dynamic_field=True)
            # 添加自增主字段, INT64类型, 唯一标识每条数据
            schema.add_field(
                field_name="pk",
                data_type=DataType.INT64,
                is_primary=True,
                auto_id=True

            )
            # 添加文件标题字段: VARCHAR类型, 存储文件标题
            schema.add_field(
                field_name="file_title",
                data_type=DataType.VARCHAR,
                max_length=65535
            )
            # 添加商品名称字段: VARCHAR类型, 存储商品名称
            schema.add_field(
                field_name="item_name",
                data_type=DataType.VARCHAR,
                max_length=65535
            )
            # 添加稠密向量字段: FLOAT_VECTOR类型, 存储稠密向量
            schema.add_field(
                field_name="dense_vector",
                data_type=DataType.FLOAT_VECTOR,
                dims=1024
            )
            # 添加稀疏向量字段: SPARSE_FLOAT_VECTOR类型, 存储稀疏向量
            schema.add_field(
                field_name="sparse_vector",
                data_type=DataType.SPARSE_FLOAT_VECTOR,
            )
            # 构建索引参数:为向量字段添加索引,提高检索性能
            index_params = client.prepare_index_params()
            # 优化版稠密向量索引: HNSW + COSINE
            index_params.add_index(
                field_name="dense_vector",
                index_name="dense_vector_index",
                # HNSW(Hierarchical Navigable Small Worlds)是目前性能最好, 最常用的基于图的索引,检索速度极快,精度极高
                index_type="HNSW",
                # 使用cosins作为稠密向量相似度计算
                metric_type="COSINE",
                # M: 图中每个节点的最大连接数
                # efConstruction: 构建索引时的搜索范围(越大精度越高 )
                params={"M": 16, "efConstruction": 200}
            )
            # 稀疏向量索引:专用的SPARSE_INVERTED_INDEX_IP ,关闭量化保证精度
            index_params.add_index(
                field_name="sparse_vector",
                index_name="sparse_vector_index",
                index_type="SPARSE_INVERTED_INDEX_IP",
                metric_type="IP",
                params={"inverted_index_algo": "DAAT_MAXSCORE", "quantization": "none"}
            )
            # 创建集合
            client.create_collection(collection_name=collection_name, schema=schema, index_params=index_params)
            logger.info(f"集合{collection_name}创建成功")
        # 幂等性处理: 删除同名的商品数据, 避免重复村粗
        clean_item_name = (item_name or  "").strip()
        if clean_item_name:
            client.load_collection(collection_name=collection_name)
            # 商品转义,防止特殊字符导致Milvus过滤表达式异常
            safe_item_name = escape_milvus_string(clean_item_nama)
            filter_expr = f"item_name = '{safe_item_name}'"
            #执行删除操作
            client.delete(collection_name=collection_name, filter=filter_expr)
            logger.info(f"步骤6: 删除同名商品数据成功, 删除条件为: {filter_expr}")
        # 数据插入: 构造符合Schema的数据, 非空向量才添加
        data = {
            "file_title": file_title,
            "item_name": item_name
        }
        # 添加稠密向量字段,非空才添加
        if dense_vector is not None:
            data["dense_vector"] = dense_vector
        # 添加稀疏向量字段,非空才添加
        if sparse_vector is not None:
            data["sparse_vector"] = sparse_vector
        # 插入数据: 列表格式支持批量插入
        client.insert(collection_name=collection_name, data=data)
        # 集合加载: 插入后强制加载集合, 确保数据立即可查
        client.load_collection(collection_name=collection_name)
        # 最终同步商品名称到全局状态
        state["item_name"] = item_name
        logger.info(f"步骤6: 将商品名称, 文件标题, 双向量持久化到milvus向量数据库成功")

    except Exception as e:
        logger.error(f"步骤6: 将商品名称, 文件标题, 双向量持久化到milvus向量数据库异常, 错误信息为: {e}")




def node_item_name_recognition(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 主体识别 (node_item_name_recognition)
    为什么叫这个名字: 识别文档核心描述的物品/商品名称 (Item Name)。
    未来要实现:
    1. 取文档前几段内容。
    2. 调用 LLM 识别这篇文档讲的是什么东西 (如: "Fluke 17B+ 万用表")。
    3. 存入 state["item_name"] 用于后续数据幂等性清理。
    """
    function_name = sys._getframe().f_code.co_name
    logger.info(f">>> [{function_name}]开始执行了！现在的状态为：{state}")
    add_running_task(state['task_id'], function_name)
    try:
        # =========================1. 提取并校验数据============================
        # 作用: 从状态地址中提取文件标题, 切片列表
        # 输出: 文件标题, 切片列表, 无切片抛出异常或终止
        file_title, chunks =step_1_get_inputs( state)
        if not chunks:
            logger.warning(f">>> [{function_name}]无切片！请检查输入数据！")
            return state
        # =========================2. 构建上下文环境============================
        # 作用: 构建上下文环境, 每个切片取前5-> 拼接成context文本
        # 输出: 拼接后的context文本
        context = step_2_build_context(chunks)
        # =========================3. 调用模型,识别商品名称============================
        # 作用: 构造提示词, 调用模型, 识别商品名称
        # 输出: 识别的商品名称字符串
        item_name = step_3_call_llm(file_title, context)
        # =========================4. 回填商品名称到状态和切片===========================
        # 作用: 将识别的结果写入state["item_name"], 并同步更新到每一个chunks的元数据中
        # 输出: 状态字典新增的item_name字段, 被修改的chunks列表
        step_4_upload_chunks(state, item_name, chunks)
        # =========================5. 生成双路向量(稠密 + 稀疏)============================
        # 作用: 调用BGE-M3模型, 为商品名称生成稠密语义向量和稀疏语义向量
        # 输出: 稠密语义向量, 稀疏语义向量: dense_vector, sparse_vector
        dense_vector, sparse_vector = step_5_generate_vectors(item_name)
        # =========================6. 存储向量到向量数据库============================
        # 作用: 将商品名称及其生成双路向量存储到向量数据库,用于后续检索
        # 输出: 无返回值, 数据以持久化
        step_6_save_to_milvus(state,file_title, item_name, dense_vector, sparse_vector)

        logger.info(f"{function_name}核心节点执行完成！识别结果: {item_name},已存入Milvus数据库中！")
    except Exception as e:
        # 错误处理
        logger.error(f">>> [{function_name}]执行失败！错误信息为：{e}")
        raise  # 终止

    finally:
        logger.info(f">>> [{function_name}]开始结束了！现在的状态为：{state}")
        add_done_task(state['task_id'], function_name)

    return state

# ===================== 本地测试方法（直接运行调试，无需启动LangGraph） =====================
def test_node_item_name_recognition():
    """
    商品名称识别节点本地测试方法
    功能：模拟LangGraph流程输入，独立测试node_item_name_recognition节点全链路逻辑
    适用场景：本地开发、调试、单节点功能验证，无需启动整个LangGraph流程
    测试前准备：
        1. 确保项目环境变量配置完成（MILVUS_URL/ITEM_NAME_COLLECTION等）
        2. 确保大模型、Milvus、BGE-M3服务均可正常访问
        3. 确保prompt模板（item_name_recognition/product_recognition_system）已存在
    使用方法：
        直接运行该函数：if __name__ == "__main__": test_node_item_name_recognition()
    """
    logger.info("=== 开始执行商品名称识别节点本地测试 ===")
    try:
        # 1. 构造模拟的ImportGraphState状态（模拟上游节点产出数据）
        mock_state = ImportGraphState({
            "task_id": "test_task_123456",  # 测试任务ID
            "file_title": "华为Mate60 Pro手机使用说明书",  # 模拟文件标题
            "file_name": "华为Mate60Pro说明书.pdf",  # 模拟原始文件名（兜底用）
            # 模拟文本切片列表（上游切片节点产出，含title/content字段）
            "chunks": [
                {
                    "title": "产品简介",
                    "content": "华为Mate60 Pro是华为公司2023年发布的旗舰智能手机，搭载麒麟9000S芯片，支持卫星通话功能，屏幕尺寸6.82英寸，分辨率2700×1224。"
                },
                {
                    "title": "拍照功能",
                    "content": "华为Mate60 Pro后置5000万像素超光变摄像头+1200万像素超广角摄像头+4800万像素长焦摄像头，支持5倍光学变焦，100倍数字变焦。"
                },
                {
                    "title": "电池参数",
                    "content": "电池容量5000mAh，支持88W有线超级快充，50W无线超级快充，反向无线充电功能。"
                }
            ]
        })

        # 2. 调用商品名称识别核心节点
        result_state = node_item_name_recognition(mock_state)

        # 3. 打印测试结果（调试用）
        logger.info("=== 商品名称识别节点本地测试完成 ===")
        logger.info(f"测试任务ID：{result_state.get('task_id')}")
        logger.info(f"最终识别商品名称：{result_state.get('item_name')}")
        logger.info(f"切片数量：{len(result_state.get('chunks', []))}")
        logger.info(f"第一个切片商品名称：{result_state.get('chunks', [{}])[0].get('item_name')}")

        # 4. 验证Milvus存储（可选）
        milvus_client = get_milvus_client()
        collection_name = milvus_config.item_name_collection
        if milvus_client and collection_name:
            milvus_client.load_collection(collection_name)
            # 检索测试结果
            item_name = result_state.get('item_name')
            safe_name = escape_milvus_string(item_name)
            res = milvus_client.query(
                collection_name=collection_name,
                filter=f'item_name=="{safe_name}"',
                output_fields=["file_title", "item_name"]
            )
            logger.info(f"Milvus中检索到的数据：{res}")

    except Exception as e:
        logger.error(f"商品名称识别节点本地测试失败，原因：{str(e)}", exc_info=True)


# 测试方法运行入口：直接执行该文件即可触发测试
if __name__ == "__main__":
    # 执行本地测试
    test_node_item_name_recognition()