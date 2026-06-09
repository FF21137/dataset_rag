"""
节点功能:
    完成md内容的切块
切割步骤:
    1. 参数校验: 读数据
    2. 粗粒度切分, 语义完善, 使用标题切割
    3. 特殊场景: 一个文档没有标题, 给他一个默认标题
    4. 细粒度切块: 大小和重叠
        大: 再切分, 设置重叠
        小: 进行合并处理
    5. 数据备份和chunks属性修改
    6. 返回state
"""
import re
import json
import os
import sys
# 统一类型注解，避免混用any/Any
from typing import List, Dict, Any, Tuple
# LangChain文本分割器（标注核心用途，便于理解）
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 项目内部工具/状态/日志导入（保持原有路径）
from app.utils.task_utils import add_running_task, add_done_task
from app.import_process.agent.state import ImportGraphState
from app.core.logger import logger  # 项目统一日志工具，核心替换print

# --- 配置参数 (Configuration) ---
# 单个Chunk最大字符长度：超过则触发二次切分（适配大模型上下文窗口）
default_max_content_length = 2000
# 短Chunk合并阈值：同父标题的短Chunk会被合并，减少碎片化
min_content_length = 500

import sys

from app.core.logger import logger
from app.import_process.agent.state import ImportGraphState


def step_1_get_content(state):
    """
    函数功能: 获取md文件内容和文件标题, 并对内容进行预处理
    :param state: 状态
    :return: md_content, file_title
    """
    md_content = state.get('md_content')
    # 判断md_content是否为空
    if not md_content:
        logger.error(">>> [node_document_split] md_content为空！")
        raise ValueError(">>> [node_document_split] md_content为空！")
    # 将md_content中的换行符替换为\n
    md_content = md_content.replace("\r\n", "\n").replace("\r", "\n")
    # 获取md_content中的标题
    file_title =state.get('file_title','default_file')
    logger.info(f'输入的数据加载成功, 文件标题为: {file_title}')
    return md_content, file_title

    pass


def step_2_split_by_title(md_content, file_title):
    """
    将md内容以标题进行粗颗粒切分
    :param md_content: 标准化后的md内容: str
    :param file_title: 所属文件标题，用于标记章节归属
    :return: [{标题: 内容}], 有效标题数量, 原始md内容行数
    """
    # 1. 前置准备
    # 1.1 正则匹配标题
    title_pattern = r'^\s*#{1,6}\s+.+'
    # 1.2 将md内容按\n进行切分
    lines = md_content.split('\n')
    # 1.3 定义需要的变量: current_title, current_content, title_count, is_code_chunks,sections
    current_title = ""
    current_content = []
    title_count = 0
    is_code_chunks = False
    sections = []
    # 2. 遍历 lines
    for line in lines:
        # 去除空格
        stripped_line = line.strip()
        # 2.1 判断是否代码区块
        if stripped_line.startswith("```")or stripped_line.startswith("~~~"):
            is_code_chunks = not is_code_chunks
            current_content.append(line)
            continue
        # 判断标题是否有效: 非代码块内 + 匹配正则
        is_valid_title = (not is_code_chunks) and re.match(title_pattern, stripped_line)
        if is_valid_title:
            # 判断current_title是否为空, 处理第一标题的边界情况
            if current_title:
                # 只要不是第一次就先存储
                sections.append({
                    "title": current_title,
                    "content": "\n".join(current_content),
                    "file_title": file_title
                })
            current_title = line.strip()
            current_content = [current_content]
            title_count += 1
            logger.debug(f"找到标题: {current_title}")
        else:
            # 添加到当前内容
            current_content.append(line)
    # 3. 处理最后一行
    if current_title:
        sections.append({
            "title": current_title,
            "content": "\n".join(current_content),
            "file_title": file_title
        })
    logger.info(f"步骤2：MD标题切分完成，识别到{title_count}个有效标题，原始文本共{len(lines)}行")
    # 4. 返回结果
    return sections, title_count, len(lines)


def step_3_handle_no_title(md_content, sections, title_count, file_title):
    """
    无标题兜底
    功能: 若md中未识别到任何标题, 将全文作为整体处理, 避免后续逻辑异常
    :param md_content:  标准化后md完整内容
    :param sections:  切分好的章节列表
    :param title_count: 有效标题数量
    :param file_title: 所属文件标题
    :return: 兜底后的章节列表
    """
    if title_count == 0:
        logger.warning(f"无标题，将全文作为整体处理,文件: {file_title}")
        return [{"title": "无标题", "content": md_content, "file_title": file_title}]
    # 有标题情况,直接放回
    logger.debug(f'检测到有效标题: {title_count}个, 文件: {file_title}')
    return sections


def split_long_section(section, default_max_content_length):
    """
    函数功能: chunk超过限制,进行二次切割
    :param section:
    :param default_max_content_length:
    :return:
    """
    # 1. content获取
    content = section.get('content')
    # 2.判断content是否超长, 没有直接返回
    if len(content) < default_max_content_length:
        return [section]
    # 3. 超长了,进行二次切割
    # 创建一个RecursiveCharacterTextSplitter对象
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=default_max_content_length,
        chunk_overlap=100,
        separators=["\n\n", "\n", " ", ""]
    )
    sub_sections = []
    for index, chunk in enumerate(splitter.split_text(content),start=1):
        text = chunk.strip()
        sub_title = f"{section.get('title')}_{index}"
        part = index
        file_title = section.get('file_title')
        sub_sections.append({
            "title": sub_title,
            "content": text,
            "file_title": file_title,
            "parent":file_title,
            "part": part
        })
        # 返回结果
    return sub_sections


def merge_short_sections(final_sections, min_content_length):
    """
    小的chunk在合并
    :param final_section: 子章节列表
    :param min_content_length: 最小chunk字符长度
    :return:
    """
    if not final_sections:
        logger.debug("带合并的chunk为空, 直接返回")
    # 1.
    merged_sections = []
    # 2.当前处理块
    pre_section = None
    for section in final_sections:
        # 2.1 判断当前块是否为空
        if pre_section is None:
            pre_section = section
            continue
        # pre_section(上次的块) 是第一次  section是当前块
        is_current_short= len(pre_section.get('content')) < min_content_length
        is_same_parent_title = pre_section.get('parent_title') == section.get('parent_title')
        if is_current_short and is_same_parent_title:
            # 上一次是短块, 且是同一级标题
            # 合并前清理, 去掉下一块开头的重复的父标题
            parent_title = section.get('parent_title', "")
            next_content = section['content']
            pre_section['content'] += "\n\n" + next_content
            #
            pre_section["part"] = section.get('part')

        else:
            # 和上一块不是同级标题, 或者不是短块
            merged_sections.append(pre_section)
            pre_section = section
    # 3. 添加最后一块
    if pre_section is not None:
        merged_sections.append(pre_section)

    # 4. 返回结果
    return merged_sections




def step_4_refine_chunks(sections, default_max_content_length):
    """
    函数功能: 单个章节内容超过限制时, 按[段落 -> 句子 -> 空格]从粗到细进行切分,保留语义
    :param sections: 原始章节字典,
    :param default_max_content_length: 单个chunk最大字符长度, 默认使用全局配置
    :return: 切分好的子章节列表, 每个子章节带父标题/序号等元信息
    """
    # 
    final_sections=  []
    # 超过先切块
    for section in sections:
        sub_section = split_long_section(section, default_max_content_length)
        final_sections.extend(sub_section)

    # 小于再合并
    final_sections = merge_short_sections(final_sections,min_content_length)
    # 补全属性和参数
    for section in final_sections:
        section["part"] = section.get('part') or 1
        section["parent_title"] = section.get('parent_title') or section.get('title')


    # 返回结果
    return final_sections


def step_5_backup_chunks(state, sections):
    """
    将切割后的chunks进行存储
    :param state: 本地地址
    :param sections: 要存储的内容
    :return:
    """
    local_dir = state.get("local_dir")
    if not local_dir:
        logger.warning("未配置备份目录, 跳过chunks结果备份")
        return
    try:
        # 创建目录, 如果目录不存在不报错
        os.makedirs(local_dir, exist_ok=True)
        # 将目录路径 和 文件名 拼接成完整的文件路径
        backup_file_path = os.path.join(local_dir, "chunks.json")
        with open(backup_file_path, "w", encoding="utf-8") as f:
            json.dump(sections, f, ensure_ascii=False, indent=4)

        logger.info(f"已经将内容保存到: {backup_file_path}")
    except Exception as e:
        logger.error(f"备份chunks结果失败, 错误信息: {e}")


def node_document_split(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 文档切分 (node_document_split)
    为什么叫这个名字: 将长文档切分成小的 Chunks (切片) 以便检索。
    未来要实现:
    1. 基于 Markdown 标题层级进行递归切分。
    2. 对过长的段落进行二次切分。
    3. 生成包含 Metadata (标题路径) 的 Chunk 列表。
    """
    function_name = sys._getframe().f_code.co_name
    logger.info(f">>> [{function_name}]开始执行了！现在的状态为：{state}")
    add_running_task(state['task_id'], function_name)

    try:
        # 1. 数据校验
        md_content, file_title = step_1_get_content(state)
        # 2. 粗粒度切分
        sections, title_count, line_count = step_2_split_by_title(md_content, file_title)
        # 3. 特殊场景: 一个文档没有标题, 给他一个默认标题
        sections = step_3_handle_no_title(md_content, sections, title_count, file_title)
        # 4. 细粒度切块: 大小和重叠
        sections = step_4_refine_chunks(sections,default_max_content_length)
        # 5. 数据备份和chunks属性修改, ( chunks -> state  )
        state['chunks'] = sections
        step_5_backup_chunks(state,sections)
    except Exception as e:
        # 错误处理
        logger.error(f">>> [{function_name}]MD切割失败！错误信息为：{e}")
        raise  # 终止

    finally:
        logger.info(f">>> [{function_name}]开始结束了！现在的状态为：{state}")
        add_done_task(state['task_id'], function_name)

    return state