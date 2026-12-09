"""week02 用到的工具集合，一个工具一个模块。"""

from tools.delete_file import delete_file
from tools.get_current_time import get_current_time
from tools.web_search import web_search
from tools.write_file import write_file

# 工具白名单：Agent 只认识这里注册过的工具
TOOLS = [web_search, get_current_time, write_file, delete_file]

__all__ = ["TOOLS", "delete_file", "get_current_time", "web_search", "write_file"]
