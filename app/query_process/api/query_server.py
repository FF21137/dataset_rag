from pathlib import Path
import uuid
import uvicorn
from fastapi import FastAPI, BackgroundTasks, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.middleware.cors import CORSMiddleware

from app.core.logger import logger
from app.core.logger import PROJECT_ROOT
from app.query_process.agent.state import create_query_default_state
from app.utils.task_utils import *
from app.utils.sse_utils import create_sse_queue, SSEEvent, sse_generator
from app.clients.mongo_history_utils import *
from app.query_process.agent.main_graph import query_app

# 后续导入启动图对象
#from app.query_process.main_graph import query_app


# 定义fastapi对象
app = FastAPI(title="query service",description="掌柜智库查询服务！")
# 跨域问题解决
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
# 健康检查
@app.get("/health")
async def health_check():
    logger.info("触发后端健康检查接口,数据一切正常!!")
    return {"status": "ok"}

#返回chat.html页面
@app.get("/chat.html")
async def chat_html():
    # 获取html.文件的绝对地址
    chat_html_path = PROJECT_ROOT / "app/query_process/page/chat.html"
    if not chat_html_path.exists():
        raise HTTPException(status_code=404, detail="chat.html文件不存在")
    return FileResponse(chat_html_path)

#发起提问的接口
# 定义接受参数的类型
class QueryRequest(BaseModel):
    query: str = Field(..., title="查询内容,必需传递")
    session_id: str = Field(..., title="用户会话ID,可以不传递, 后台uuid生成一个")
    is_stream: bool = Field(False, title="是否流式返回结果")

#
def run_query_graph(query: str, session_id: str, is_stream: bool):
    # 本次调用任务开始,
    update_task_status(session_id, "processing", is_stream)
    state = create_query_default_state(
        session_id=session_id,
        original_query=query,
        is_stream=is_stream
    )
    try:
        query_app.invoke(state)
    except Exception as e:
        logger.exception(f'---session_id:{session_id}查询异常:{str(e)}')
        update_task_status(session_id, "completed", is_stream)
        # 推送指定类型的事件
        push_to_session(session_id, SSEEvent.FINAL, {"error": str(e)})

@app.post("/query")
async def query(request: QueryRequest, background_tasks: BackgroundTasks):
    """

    :param request: 请求参数
    :param background_tasks: 异步执行函数
    :return:
    """
    query = request.query
    # 获取session_id: 判断是否传递session_id,如果没有传递,则生成一个
    session_id = request.session_id or str(uuid.uuid4())
    is_stream = request.is_stream

    # 判断是否流式返回结果,先返回一个结果, 开始处理 | 后台运行图, 结果向前端推送
    if is_stream:

        # 使用流式处理,将数据插入队列中 : {session_id, queue[update_task_state,]}
        # 创建session_id对应的队列
        create_sse_queue(session_id)
        # 异步执行
        background_tasks.add_task(run_query_graph, query, session_id, is_stream)
        return {
            "session_id": session_id,
            "message": "本次查询处理中...",
        }
    else:
        # 同步执行
        run_query_graph(query, session_id, is_stream)
        answer= get_task_result(session_id,"answer")
        logger.info(f"query:{query}开启同步处理,处理结果为:{answer}")
        # 获取结果
        return {
            "answer": answer,
            "session_id": session_id,
            "message": "本次处理查询完毕! ",
            "done_list":[]
            }

# sse推送结果
@app.get("/stream/{session_id}")
async def stream(session_id: str, request: Request):



    logger.info(f"session_id:{session_id}客户端, 已经和后台建立长连接!")
    return StreamingResponse(
                sse_generator(session_id, request),
                media_type="text/event-stream"
                )

# 获取历史会话
@app.get("/history/{session_id}")
async def get_history(session_id: str,limit: int = 10):
    """

    :param session_id:
    :param limit:
    :return:
    """
    chats = get_recent_messages(session_id, limit)
    logger.info(f"session_id:{session_id}获取历史会话成功,查询数据:{chats}")
    return {
        "session_id": session_id,
        "chats": chats
    }
# 删除历史会话
@app.delete("/history/{session_id}")
async def delete_history(session_id: str):
    """

    :param session_id:
    :return:
    """
    delete_count = clear_history(session_id)
    logger.info(f"session_id:{session_id}删除历史会话成功,删除数量:{delete_count}")
    return {
        "delete_count": delete_count,
        "message": f"{session_id}聊天记录删除成功!"
    }

if __name__ == '__main__':
    uvicorn.run(app, host="127.0.0.1", port=8001)