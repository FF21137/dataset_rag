"""
    主要目标: 将md图片进行单独处理, 方便后续去模型识别图片含义
    主要动作: 图片 -> 图片服务器 -> 图片网络地址     (100上文) 图片 (100下文) -> 视觉模型 -> 图片总结
            --> [图片的总结](图片的网络地址) -> state -> md_content == 新的内容(图片处理后的数据) || md_path = 处理后的md地址

    技术总结: minIO
            视觉模型: 提示词 + 访问

    总结步骤:
        1. 校验并且获取本次操作的数据
            参数: state : md_path, md_content
            响应: 1. 校验后的md_content, 2. md路径对象  3. 获取图片的文件夹 images
        2. 识别md中使用的图片,
            参数: 1. md_content 2. images图片地址
            响应: [(图片名, 图片地址, (上文,下文))]
        3. 进行图片的总结和处理
            参数: [(图片名, 图片地址, (上文,下文))] | md文件的名称, (提示词中md的文件名就是存储图片images的文件名
            响应: {图片名: 总结}
        4. 上床文件到minio并且更新md的内容
            参数: minio_client | {图片名: 总结...} | [(图片名, 图片地址, (上文,下文))] | md_content(旧) | md文件名
            响应: new_md_content
        5. 进行数据的最终处理和备份
            参数: new_md_content , 原md地址  -> xx.md -> xx_new.md
            响应: new_md_path
            state[md_path] = new_md_path
"""
import base64
import os
import re
import sys
from collections import deque
from os.path import splitext
from pathlib import Path

from httpx import delete
from minio.deleteobjects import DeleteObject
from requests import post

from app.clients.minio_utils import get_minio_client
from app.conf.lm_config import lm_config
from app.conf.minio_config import minio_config
from app.core.load_prompt import load_prompt
from app.core.logger import logger
from app.import_process.agent.state import ImportGraphState
from app.lm.lm_utils import get_llm_client
from app.utils.rate_limit_utils import apply_api_rate_limit
from app.utils.task_utils import add_running_task, add_done_task

# MinIO支持的图片格式集合（小写后缀，统一匹配标准）
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}


def is_supported_image(filename: str) -> bool:
    """
    判断文件是否为MinIO支持的图片格式（后缀不区分大小写）
    :param filename: 文件名（含后缀）
    :return: 支持返回True，否则False
    """
    return os.path.splitext(filename)[1].lower() in IMAGE_EXTENSIONS
def step_1_get_content(state:ImportGraphState)-> tuple[str, Path, Path]:
    """
    获取ma内容
    :param state:
    :return:
    """
    # 1. 获取ma文件地址
    md_file_path = state['md_path']
    if not md_file_path:
        raise ValueError("文件地址不能为空!!")
    md_path_obj = Path(md_file_path)
    if not md_path_obj.exists():
        raise FileNotFoundError(f"md_path: {md_file_path}不存在!!")
    # 2. 读取md文件内容
    if not state["md_content"]:
        # 没有在读取, 有代表是从pdf节点解析过来的
        with md_path_obj.open('r', encoding='utf-8') as f:
            md_content = f.read()
        state["md_content"] = md_content

    # 3. 获取图片文件夹
    images_dir_obj = md_path_obj.parent / "images"
    # 4. 返回结果
    return md_content, md_path_obj, images_dir_obj


def find_image_in_md_content(md_content:  str, image_file:  str, context_len=100) :
   """
   函数功能: 在md中找到对对应文件位置上下文
   :param md_content: md文件内容
   :param image_file: 图片文件名(含后缀)
   :param context_len: 获取上下文的长度
   :return: 
   """
   pattern = re.compile(r"!\[.*?\]\(.*?" + re.escape(image_file) + r".*?\)")
   results = []

   # 遍历所有md标签项查找图片
   for match in pattern.finditer(md_content):
       start, end = match.span()

       pre_text = md_content[max(0, start - context_len):start]
       post_text = md_content[end:min(len(md_content), end + context_len)]
       results.append((pre_text, post_text))
       logger.info(f"图片 {image_file} 在md文件中找到上下文: {pre_text}...{post_text}")
   if not  results:
       logger.warning(f"图片 {image_file} 在md文件中没有找到上下文")
   return  results





def step_2_scan_images(md_content:str, images_dir_obj:  Path)-> list[tuple[str, str, tuple[str, str]]]:
    """
    进行md中的图片识别, 并且截取图片对应的上下文
    :param md_content: md文件内容
    :param images_dir_obj: 图片文件夹
    :return: 图片 图片地址, 图片的上下文
    """
    # 1. 创建一个列表存储图片信息
    targets = []
    for image_file in os.listdir(images_dir_obj):
        # 遍历每个文件的名字
        # 检查图片是否可用
        if not is_supported_image(image_file):
            logger.warning(f"图片 {image_file} 不可用,不是图片格式,无需处理")
            continue

        # 是md, 进行md查询, 看是否存在, 存在读取对应上下文
        content_data = find_image_in_md_content(md_content, image_file)
        if not content_data:
            logger.warning(f"图片 {image_file} 没有在md里面使用,上下文为空!!")
            continue
        targets.append((image_file,str(images_dir_obj / image_file),content_data))


    return  targets


def step_3_generate_summaries(targets, stem):
    """
    函数功能: 利用视觉模型生成图片的摘要
    :param targets: [图片名称, 图片地址, (上文, 下文)]
    :param stem: 文件夹名称
    :return:{图片名: 总结和描述, 图片名: 总结描述}
    """
    summaries = {}

    request_times = deque()
    # 遍历每一张图片, 向视觉大模型发送图片获取结果
    for image_file, image_path, context in targets:
        # 1. 访问限速问题
        apply_api_rate_limit(request_times,max_requests=9)
        # 2. 向视觉模型发送请求
        # 2.1 模型对象
        vm_model= get_llm_client(model=lm_config.lv_model)
        # 2.2 准备提示词
        prompt = load_prompt("image_summary",root_folder=stem,image_content=context)

        with open (image_path, "rb") as f:
            image_base64 = base64.b64encode(f.read()).decode("utf-8")
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url":{
                            "url": f"data:image/jpeg;base64,{image_base64}"
                        },
                    },

                    {"type": "text", "text":f'{ prompt}'}
                ],
            },
        ]
        # 2.3 执行获取结果
        response = vm_model.invoke(messages)
        summary = response.content.strip().replace("\n", "")
        summaries[image_file] = summary
        logger.info(f"图片 {image_file} 总结为: {summary}")
    logger.info(f"图片总结完毕, 共计 {len(summaries)} 张图片")
    return summaries


def step_4_upload_images_and_replace_md(summaries, targets, md_content, stem):
    """
    将我们的图片传递到minio服务器
    替换原md中的图片和描述
    :param summaries: 图片名: 描述
    :param targets:   图片名, 图片地址, (上下文)
    :param md_content: 原md的文件内容
    :param stem:    文件夹名称
    :return: 新md文件
    """
    # 理解minio存储结果,: 桶/ upload-images/文件夹名称/ 图片对象.jpg
    minio_client = get_minio_client()
    # 1. 删除minio中的对应文件的图片
    # 1.1 获取删除的对象
    object_list = minio_client.list_objects(minio_config.bucket_name,
                                            prefix=f"{minio_config.minio_img_dir[1:]}/{ stem}",
                                            recursive=True
                                            )
    # 需要添加DeleteObject
    delete_object_list = [DeleteObject(obj.object_name) for obj in object_list]

    errors = minio_client.remove_objects(minio_config.bucket_name,delete_object_list)
    for error in errors:
        logger.error(f"删除对象失败: {error}")

    logger.info(f'已经完成了{stem}下的对象清空, 删除了 {len(delete_object_list)} 个对象')

    images_url = {"图片名.xx": "url"}

    for image_file, image_path, _ in targets:
        try:
            minio_client.fput_object(
                bucket_name=minio_config.bucket_name,
                object_name=f"{minio_config.minio_img_dir}/{stem}/{image_file}",
                file_path=image_path,
                content_type="image/jpeg",
            )
            # 地址: 协议 + 端点+ 通名 + 对象名
            images_url[image_file] = f"http://{minio_config.endpoint}/{minio_config.bucket_name}{minio_config.minio_img_dir}/{stem}/{image_file}"
            logger.info(f"图片 {image_file} 上传成功, 地址为: {images_url[image_file]}")
        except Exception as e:
            logger.error(f"图片 {image_file} 上传失败, 错误信息: {e}")

    # 3. md中图片替换
    # summaries = {图片名: 描述}
    # images_url = {"图片名.xx": "url"}
    # 汇总: {图片名: (描述, url地址)}
    image_infos ={}
    for image_file, summary in summaries.items():
        if url := images_url.get(image_file):
            image_infos[image_file] = (summary, url)
    logger.info(f'图片汇总结果: {image_infos}')

    if image_infos:

        for image_file, (summary, url) in image_infos.items():
            # 使用正则
            # rep = re.compile(r"!\[.*?\]\(.*?"+image_file+".*?\)")
            rep = re.compile(r"!\[.*?\]\(.*?" + re.escape(image_file) + r".*?\)")
            md_content = rep.sub(f"![{ summary}]({url})", md_content)
        logger.info(f"已经完成了md内容的替换, 新的内容为: {md_content}")
    return md_content


def step_5_replace_md_and_save(new_md_content, md_path_obj):
    """
    完成新md的的磁盘备份, 并且返回老地址
    :param new_md_content: 新md内容
    :param md_path_obj:   老地址
    :return: 新地址
    """
    # 设置下新地址
    new_md_path_str = os.path.splitext(md_path_obj)[0] + "_new_md"

    with open(new_md_path_str,"w",encoding="utf-8")as f:
        f.write(new_md_content)
    logger.info(f"已经完成md文件的保存, 新md文件保存在: {new_md_path_str}")

    return new_md_path_str

    



def node_md_img(state: ImportGraphState) -> ImportGraphState:

    """
    节点: 图片处理 (node_md_img)
    为什么叫这个名字: 处理 Markdown 中的图片资源 (Image)。
    未来要实现:
    1. 扫描 Markdown 中的图片链接。
    2. 将图片上传到 MinIO 对象存储。
    3. (可选) 调用多模态模型生成图片描述。
    4. 替换 Markdown 中的图片链接为 MinIO URL。
    """
    function_name = sys._getframe().f_code.co_name
    logger.info(f">>> [{function_name}]开始执行了！现在的状态为：{state}")
    add_running_task(state['task_id'], function_name)
    # 1. 校验并且获取本次操作的数据
        # 参数: state : md_path, md_content
        # 响应: 1. 校验后的md_content, 2. md路径对象  3. 获取图片的文件夹 images
    md_content, md_path_obj, images_dir_obj = step_1_get_content( state)
    # 判断图片文件夹是否存在
    if not images_dir_obj.exists():
        logger.info(f'{function_name}没有图片,直接返回state')
        return  state

    # 2. 识别md中使用的图片,
        # 参数: 1. md_content 2. images图片地址
        # 响应: [(图片名, 图片地址, (上文,下文))]
    targets = step_2_scan_images(md_content, images_dir_obj)

    # 3. 调用多模态大模型生成图片摘要
    summaries = step_3_generate_summaries(targets, md_path_obj.stem)

    # 4. 上传图片到minio同时替换md中的图片
    new_md_content = step_4_upload_images_and_replace_md(summaries, targets, md_content, md_path_obj.stem)

    # 5. 替换新md内容和保存修改
    new_md_file_path = step_5_replace_md_and_save(new_md_content, md_path_obj)

    state['md_path'] = new_md_file_path
    state["md_content"] = new_md_content
    logger.info(f"[{function_name}]执行完毕, 状态为: {state}")
    add_done_task(state['task_id'], function_name)

    return  state

if __name__ == "__main__":
    """本地测试入口：单独运行该文件时，执行MD图片处理全流程测试"""
    from app.utils.path_util import PROJECT_ROOT
    logger.info(f"本地测试 - 项目根目录：{PROJECT_ROOT}")

    # 测试MD文件路径（需手动将测试文件放入对应目录）
    test_md_name = os.path.join(r"output\hak180产品安全手册", "hak180产品安全手册.md")
    test_md_path = os.path.join(PROJECT_ROOT, test_md_name)

    # 校验测试文件是否存在
    if not os.path.exists(test_md_path):
        logger.error(f"本地测试 - 测试文件不存在：{test_md_path}")
        logger.info("请检查文件路径，或手动将测试MD文件放入项目根目录的output目录下")
    else:
        # 构造测试状态对象，模拟流程入参
        test_state = {
            "md_path": test_md_path,
            "task_id": "test_task_123456",
            "md_content": ""
        }
        logger.info("开始本地测试 - MD图片处理全流程")
        # 执行核心处理流程
        result_state = node_md_img(test_state)
        logger.info(f"本地测试完成 - 处理结果状态：{result_state}")