import os
import shutil
import uuid
from typing import List, Dict, Any
from datetime import datetime
import uvicorn
# 第三方库
from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
# 项目内部工具/配置/客户端
from app.clients.minio_utils import get_minio_client
from app.utils.path_util import PROJECT_ROOT
from app.utils.task_utils import (
    add_running_task,
    add_done_task,
    get_done_task_list,
    get_running_task_list,
    update_task_status,
    get_task_status,
)
from app.import_process.agent.state import get_default_state
from app.import_process.agent.main_graph import kb_import_app  # LangGraph全流程编译实例
from app.core.logger import logger  # 项目统一日志工具



# 初始化FastAPI应用实例
# 标题和描述会在Swagger文档(http://ip:port/docs)中展示
app = FastAPI(
    title="File Import Service",
    description="Web service for uploading files to Knowledge Base (PDF/MD → 解析 → 切分 → 向量化 → Milvus入库)"
)

# 跨域中间件配置：解决前端调用后端接口的跨域限制
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 允许所有前端域名访问（生产环境建议指定具体域名）
    allow_credentials=True,  # 允许携带Cookie等认证信息
    allow_methods=["*"],  # 允许所有HTTP方法（GET/POST/PUT/DELETE等）
    allow_headers=["*"],  # 允许所有请求头
)


# --------------------------
# 静态页面路由：返回文件导入前端页面import.html
# 访问地址：http://localhost:8000/import
# --------------------------
@app.get("/import",response_class=FileResponse)
async def get_import_page():
    """返回文件导入的前端页面"""
    # 获取html.文件的绝对地址
    html_file_path = PROJECT_ROOT/ "app/import_process/page/import.html"
    logger.info(f'前端页面访问，文件绝对路径：{html_file_path}')
    # 判断文件是否存在
    if not os.path.exists(html_file_path):
        logger.error(f"前端页面文件不存在，路径：{html_file_path}")
        raise HTTPException(status_code=404, detail="import.html page not found")

    # 返回文件内容
    return FileResponse(
        path=html_file_path,
        media_type="text/html"  # 指定返回的文件类型为HTML,确保浏览器能正确解析HTML文件
        )
# 定义一个调用import_graph的函数
def run_import_graph(task_id: str, local_file_path: str,local_dir: str):
    """
    开启图的执行调用
    :param task_id:
    :param local_file_path:
    :param local_dir:
    :return:
    """
    # add_done_task(task_id, "upload_file")
    add_running_task(task_id, "upload_file")

    try:
        update_task_status(task_id, "processing")
        init_state = get_default_state()
        init_state['task_id'] = task_id
        init_state["local_file_path"] = local_file_path
        init_state["local_dir"] = local_dir
        # 执行图
        for event in kb_import_app.stream(init_state):
            for node_name,result in event.items():
                logger.info(f'节点:{node_name},已经完成,执行结果:{result}')
        update_task_status(task_id, "completed")
        logger.info(f"{task_id}====图执行完成! ====")
    except Exception as e:
        logger.exception("====图执行失败! 放生异常====")
        update_task_status(task_id, "failed")


# 文件上传接口
@app.post("/upload")
async def upload_file(background_tasks: BackgroundTasks,files: list[UploadFile] = File(...)):
    """上传文件接口"""

    # 1. 整理输出的位置 putput/日期文件
    today_str = datetime.now().strftime("%Y%m%d")
    base_out_path = PROJECT_ROOT / "output" / today_str
    # 2.记录每个文集上传的id
    task_ids = []
    # 3. 循环处理每个上传的文件
    for file in files:
        task_id = str(uuid.uuid4())
        task_ids.append(task_id)

        # 记录上传的文件
        add_running_task(task_id, "upload_file")
        # 文件的dir_path
        dir_path = base_out_path / task_id
        dir_path.mkdir(parents=True, exist_ok=True)
        # 文件的local_file_path
        local_file_path = dir_path / file.filename

        # 将上传的文件写入local_file_path
        with local_file_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        add_done_task(task_id, "upload_file")
        background_tasks.add_task(run_import_graph, task_id, local_file_path, dir_path)
        logger.info(f"{task_id}====上传完成! ====")
        # 4. 最终返回结果即可
    return {
        "code":200,
        "message": f"完成了文件上传,并开启了异步任务,文件数量:{len( files)}",
        "task_ids": task_ids}


# --------------------------
# 核心接口：任务状态查询接口
# 前端轮询此接口获取单个任务的处理进度和状态
# 访问地址：http://localhost:8000/status/{task_id} （GET请求）
# --------------------------
@app.get("/status/{task_id}", summary="任务状态查询", description="根据TaskID查询单个文件的处理进度和全局状态")
async def get_task_progress(task_id: str):
    """
    任务状态查询接口
    前端轮询此接口（如每秒1次），获取任务的实时处理进度
    返回数据均来自内存中的任务管理字典（task_utils.py），高性能无IO

    :param task_id: 全局唯一任务ID（由/upload接口返回）
    :return: 包含任务全局状态、已完成节点、运行中节点的JSON响应
    """
    # 构造任务状态返回体
    task_status_info: Dict[str, Any] = {
        "code": 200,
        "task_id": task_id,
        "status": get_task_status(task_id),  # 任务全局状态：pending/processing/completed/failed
        "done_list": get_done_task_list(task_id),  # 已完成的节点/阶段列表
        "running_list": get_running_task_list(task_id)  # 正在运行的节点/阶段列表
    }
    # 记录状态查询日志，方便追踪前端轮询情况
    logger.info(
        f"[{task_id}] 任务状态查询，当前状态：{task_status_info['status']}，已完成节点：{task_status_info['done_list']}")
    return task_status_info



if __name__ == '__main__':
    uvicorn.run(app, host="127.0.0.1", port=8000)

