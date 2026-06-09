import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

import requests

from app.conf.mineru_config import mineru_config
from app.core.logger import logger
from app.import_process.agent.state import ImportGraphState, create_default_state
from app.utils.task_utils import add_running_task, add_done_task


def step_1_validate_paths(state):
    """
        步骤1：校验PDF文件路径和输出目录
        核心职责：参数非空校验 | PDF文件有效性校验 | 输出目录自动创建
        返回：合法的PDF文件Path对象、输出目录Path对象
        异常：ValueError(参数缺失)、FileNotFoundError(文件无效)
        """
    log_prefix = "[step_1_validate_paths] "
    pdf_path = state.get("pdf_path", "").strip()
    local_dir = state.get("local_dir", "").strip()

    # 参数非空校验
    if not pdf_path:
        raise ValueError(f"{log_prefix}工作流状态缺失有效参数：pdf_path，当前值：{repr(pdf_path)}")
    if not local_dir:
        raise ValueError(f"{log_prefix}工作流状态缺失有效参数：local_dir，当前值：{repr(local_dir)}")

    # 转换为Path对象统一处理路径
    pdf_path_obj = Path(pdf_path)
    output_dir_obj = Path(local_dir)

    # PDF文件有效性校验（存在且为文件，非目录）
    if not pdf_path_obj.exists():
        raise FileNotFoundError(f"{log_prefix}PDF文件不存在，绝对路径：{pdf_path_obj.absolute()}")
    if not pdf_path_obj.is_file():
        raise FileNotFoundError(f"{log_prefix}指定路径非文件（是目录），绝对路径：{pdf_path_obj.absolute()}")

    # 确保输出目录存在，不存在则递归创建
    if not output_dir_obj.exists():
        logger.info(f"{log_prefix}输出目录不存在，自动创建：{output_dir_obj.absolute()}")
        output_dir_obj.mkdir(parents=True, exist_ok=True)

    return pdf_path_obj, output_dir_obj


def step_2_upload_and_poll(pdf_path_obj, output_dir_obj):
    """
    将pdf文件使用minerU解析，并且获取md对应的下载的url地址！！
    :param pdf_path_obj: 上传解析pdf文件的 path对象
    :return: str -> url , minerU解析后md文件zip压缩包的下载地址
    """
    # 1. 申请上传解析的地址
    # 前置准备和参数： url api | token | 准备固定格式的请求头
    token = mineru_config.api_key
    url = f"{mineru_config.base_url}/file-urls/batch"
    header = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}"
    }
    data = {
        "files": [
            {"name": f"{pdf_path_obj.name}"}
        ],
        "model_version": "vlm"
    }
    response = requests.post(url, headers=header, json=data)
    # 结果处理 请求http状态码不是200 或者 返回结果的状态码 不是0 请求失败！
    if response.status_code != 200 or response.json()['code'] != 0:
        logger.error(f"[step_2_upload_and_poll]请求minerU解析接口失败，请检查输入文件路径是否正确！！")
        raise RuntimeError(f"[step_2_upload_and_poll]请求minerU解析接口失败，请检查输入文件路径是否正确！！")
    uploaded_url = response.json()['data']['file_urls'][0] # 上这个地址上传文件
    batch_id = response.json()['data']['batch_id'] # 处理id，后续根据这个id获取结果！

    # 2. 将文件上传到对应的解析地址
    # 使用Put请求，将pdf_path_obj文件传递到uploaded_url地址即可！
    # 注意： 不能直接使用put! 这块很大概率报错！ 原因：电脑开了各种代理，put的请求头，添加一些额外的参数头！将文件真的转存到第三方的文件存储服务器！
    # 文件存储服务器检查都比较严格！ 拒绝存储！报错！ get post 宽进宽出  put严进严出！
    http_session = requests.Session()
    http_session.trust_env = False # 1.禁止走代理 2. 复用请求对象
    try:
        with open(pdf_path_obj,'rb') as f:
            file_data = f.read()
        upload_response = http_session.put(uploaded_url,data=file_data)
        if upload_response.status_code != 200:
            logger.error(f"[step_2_upload_and_poll]上传文件到minerU失败，请检查输入文件路径是否正确！！")
            raise RuntimeError(f"[step_2_upload_and_poll]上传文件到minerU失败，请检查输入文件路径是否正确！！")
    except Exception as e:
        logger.error(f"[step_2_upload_and_poll]上传文件到minerU失败，请检查输入文件路径是否正确！！")
        raise RuntimeError(f"[step_2_upload_and_poll]上传文件到minerU失败，请检查输入文件路径是否正确！！")
    finally:
        http_session.close()
    # 3. 轮询获取解析结果
    # 循环获取！确保获取到结果，再先后执行！！
    # 设计一个循环，3秒获取一次！ 最多等待10分钟600 -> 600页pdf
    url = f"{mineru_config.base_url}/extract-results/batch/{batch_id}"
    timeout_seconds = 600  # 1s -> 1页pdf
    poll_interval = 3  #间隔时间是3秒
    start_time = time.time() # 进去起始时间

    while True:
        # 3.1 超时判断 不能站在第一次角度！ 站在宏观的角度！
        if time.time() - start_time > timeout_seconds:
            logger.error("[step_2_upload_and_poll]请求minerU解析接口超时，请检查输入文件路径是否正确！！")
            raise TimeoutError("[step_2_upload_and_poll]请求minerU解析接口超时，请检查输入文件路径是否正确！！")
        # 3.2 向指定的url地址获取本次解析的结果
        res = requests.get(url, headers=header)
        # 3.3 解析结果判断和获取zip_url
        if res.status_code != 200:
            # 5xx系列我们会给与机会，直到timeout
            # http的状态码 1xx 2xx 3xx 4xx  【5xx】
            if 500 <= res.status_code < 600:
                time.sleep(poll_interval)
                continue
            raise RuntimeError(f"[step_2_upload_and_poll]请求minerU解析接口失败，返回的状态码{res.status_code}！！")

        json_data = res.json() # 获取本次结果
        if json_data['code'] != 0:
           # ！= 0 很大概率token过期了，后续没有钱了！
           raise RuntimeError(f"[step_2_upload_and_poll]请求minerU解析接口失败，返回的错误:{json_data['code']}信息{json_data['msg']}！！")

        # 判断下解析状态
        extract_result = json_data['data']['extract_result'][0]
        if extract_result['state'] == 'done':
            # 解析完毕可以获取结果
            full_zip_url = extract_result['full_zip_url']
            logger.info(f"已经完成pdf的解析，耗时：{time.time()-start_time}s,解析结果：{full_zip_url}")
            return full_zip_url
        else:
            # 还没有解析完
            time.sleep(poll_interval)


def step_3_download_and_extract(zip_url, output_dir_obj, stem):
    """
    下载指定md.zip文件地址, 并且解压, 返回解压后的md文件地址
    :param zip_url: zip文件下载地址
    :param output_dir_obj: 存储的文件夹
    :param stem: pdf的文件名
    :return: 返回md文件地址
    """
    # 1. 下载zip文件 response响应体
    response  = requests.get(zip_url)
    if response.status_code != 200:
        logger.error(f"[step_3_download_and_extract]下载文件失败,请检查文件路径知否正确!!")
        raise RuntimeError(f"[step_3_download_and_extract]下载文件失败,请检查文件路径知否正确!!")
    # 2. 将响应体的文件保存到本地
    zip_save_path = output_dir_obj / f"{stem}_result.zip"
    with open(zip_save_path, "wb") as f:
        f.write(response.content)
    logger.info(f"[step_3_download_and_extract]保存下载文件成功, 保存路径为:{zip_save_path}!!")
    # 3.清空旧目录
    extract_target_dir = output_dir_obj /stem
    # 判断旧目录是否存在
    if extract_target_dir.exists():
        # 递归删除旧目录
        shutil.rmtree(extract_target_dir)
    # 创建一个新的目录
    extract_target_dir.mkdir(parents=True, exist_ok=True)
    # 4. 进行zip文件的解析
    # python zip解压模块,
    with zipfile.ZipFile(zip_save_path, "r") as zip_file_object:
        # extractall(): 解压zip文件内容到指定目录下
        zip_file_object.extractall(extract_target_dir)
    # 5. 返回md文件的地址
    # .glob("*.md")匹配文件夹下所有的md文件
    md_file_list = list(extract_target_dir.glob("*.md"))

    # 判断md_file_list是否为空
    if not md_file_list:
        logger.error(f"[step_3_download_and_extract]解析文件失败,请检查文件路径知否正确!!")
        raise RuntimeError(f"[step_3_download_and_extract]解析文件失败,请检查文件路径知否正确!!")
    target_md_file = None
    for md_file in md_file_list:
        if md_file.name == stem+".md":
            target_md_file = md_file

    if not target_md_file:
        for md_file in md_file_list:
            # lower():将字符串转换为小写
            if md_file.name.lower() =="full.md":
                target_md_file = md_file
    if not target_md_file:
        target_md_file = md_file_list[0]

    # 不是原文件名时进行重命名
    if target_md_file.stem != stem:
        # target_md_file.with_name: Path对象方法, 保持文件目录不变,只替换文件名
        target_md_file = target_md_file.rename(target_md_file.with_name(f'{stem}.md'))

    final_md_str_path = str(target_md_file.resolve())
    logger.info(f"[step_3_download_and_extract]解析文件成功, 解析结果保存在:{final_md_str_path}!!")
    return final_md_str_path

def node_pdf_to_md(state: ImportGraphState) -> ImportGraphState:
    """
    节点: PDF转Markdown (node_pdf_to_md)
    为什么叫这个名字: 核心任务是将 PDF 非结构化数据转换为 Markdown 结构化数据。
    未来要实现:
    1 .进入日志和任务状态配置
    2. 进行参数校验
    3. 调用 MinerU (magic-pdf) 工具。将 PDF 转换成 Markdown 格式。
    4. 下载zip包, 并解析和提取-> local_dir
    5. 将md_path地址进行赋值
    6. 结束的日志和任务状态的配置.

    """
    function_name = sys._getframe().f_code.co_name
    logger.info(f">>> [{function_name}]开始执行了！现在的状态为：{state}")
    add_running_task(state['task_id'], function_name)

    try:
        # 进行参数校验
        # 步骤1：校验PDF路径和输出目录
        pdf_path_obj, output_dir_obj = step_1_validate_paths(state)

        # 步骤2：上传PDF至MinerU并轮询解析结果
        zip_url = step_2_upload_and_poll(pdf_path_obj, output_dir_obj)

        # 步骤3：下载ZIP包并提取MD文件
        md_path = step_3_download_and_extract(zip_url, output_dir_obj, pdf_path_obj.stem)

        # 更新工作流状态：记录MD文件路径和内容
        state["md_path"] = md_path
        logger.info(f"【{function_name}】MD文件生成成功，路径：{md_path}")

        # 读取MD文件内容，捕获异常仅警告不终止
        try:
            with open(md_path, "r", encoding="utf-8") as f:
                state["md_content"] = f.read()
            logger.debug(f"【{function_name}】MD文件内容读取成功，内容长度：{len(state['md_content'])}字符")
        except Exception as e:
            logger.error(f"【{function_name}】读取MD文件内容失败：{str(e)}")

        logger.info(f"【{function_name}】节点执行完成，更新后工作流状态键：{list(state.keys())}")


    except Exception as e:
        # 错误处理
        logger.error(f">>> [{function_name}]PDF转Markdown失败！错误信息为：{e}")
        raise # 终止

    finally:
        logger.info(f">>> [{function_name}]开始结束了！现在的状态为：{state}")
        add_done_task(state['task_id'], function_name)

    return  state

if __name__ == "__main__":

    # 单元测试：验证PDF转MD全流程
    logger.info("===== 开始node_pdf_to_md节点单元测试 =====")

    from app.utils.path_util import PROJECT_ROOT
    logger.info(f"测试获取根地址：{PROJECT_ROOT}")

    test_pdf_name = os.path.join("doc", "hak180产品安全手册.pdf")
    test_pdf_path = os.path.join(PROJECT_ROOT, test_pdf_name)

    # 构造测试状态
    test_state = create_default_state(
        task_id="test_pdf2md_task_001",
        pdf_path=test_pdf_path,
        local_dir=os.path.join(PROJECT_ROOT, "output")
    )

    node_pdf_to_md(test_state)

    logger.info("===== 结束node_pdf_to_md节点单元测试 =====")