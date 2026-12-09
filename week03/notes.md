# Week 3：LangGraph 核心概念

配套代码：[graph_basics.py](graph_basics.py) 演示图结构与对话流程，[checkpoint.py](checkpoint.py) 封装 Checkpoint 缓存工具。

```bash
uv run python week03/graph_basics.py            # 图结构：五个示例
uv run python week03/graph_basics.py memory     # 持久化：内存版
uv run python week03/graph_basics.py save       # 持久化：写入 SQLite
uv run python week03/graph_basics.py load       # 持久化：新进程恢复
```

## 一、一句话理解 LangGraph

Agent 本质是一个**带环的状态机**：把"模型思考、调用工具、判断下一步"拆成节点，用边描述跳转，用 State 在节点之间传递数据。LangGraph 就是把这种流程显式画出来的运行时。

```mermaid
flowchart LR
    S([START]) --> A[model]
    A -->|有 tool_call| B[tools]
    B --> A
    A -->|没有 tool_call| E([END])
```

## 二、五个要素

| 要素 | 是什么 | 代码里怎么写 |
|---|---|---|
| Graph | 整张流程图，负责组织和执行 | `StateGraph(State)` + `builder.compile()` |
| State | 所有节点共享的数据，随执行不断更新 | `TypedDict`，需要合并的字段加 `Annotated[..., reducer]` |
| Node | 一个处理步骤，本质是普通函数 | `builder.add_node("名字", 函数)` |
| Edge | 节点之间的跳转关系 | `add_edge` / `add_conditional_edges` |
| START / END | 虚拟的入口 / 出口节点 | `from langgraph.graph import START, END` |

## 三、State：图的共享内存

### 1. 用 TypedDict 声明结构

```python
class BasicState(TypedDict):
    text: str
```

State 不是"某个节点私有的变量"，而是**整张图共享**的一份数据。每个节点都能读到它的全部字段。

### 2. 节点返回的是"增量"，不是完整 State

```python
def shout(state: BasicState) -> dict:
    return {"text": state["text"].upper()}  # 只返回要改的字段
```

LangGraph 会把返回值合并进 State。没返回的字段保持不变，所以节点不需要重复写一遍完整状态。

### 3. Reducer：多个值如何合并

默认规则是**覆盖**：后写的值直接替换旧值。如果希望"追加/累加"，用 `Annotated` 声明 reducer：

```python
class ParallelState(TypedDict):
    parts: Annotated[list[str], operator.add]  # 列表追加
    messages: Annotated[list[BaseMessage], add_messages]  # 消息按 id 追加/更新
```

| 写法 | 合并行为 | 典型用途 |
|---|---|---|
| `text: str` | 新值覆盖旧值 | 单个结果、路由标记 |
| `Annotated[list, operator.add]` | 列表拼接 | 并行节点的产出汇总 |
| `Annotated[list, add_messages]` | 按消息 id 追加或更新 | 对话历史 |

**为什么必须用 reducer**：示例 3 中两个节点在同一个超步里并行执行，都返回 `parts`。没有 reducer 就变成"谁后写谁生效"，结果随机丢数据；有了 `operator.add`，两份结果都会被保留。

## 四、Node：一个函数就是一个节点

```python
builder.add_node("shout", shout)
```

- 入参：完整 State
- 返回：`dict`，表示对 State 的部分更新
- 节点名是字符串，边的路由用的就是这个字符串
- 节点函数可以是同步的，也可以是 `async` 的

节点里不该关心"我下一步去哪"，跳转由边负责——这是 LangGraph 和普通函数调用的核心区别。

## 五、Edge：控制流

### 1. 普通边：固定跳转

```python
builder.add_edge("shout", "decorate")
```

执行完 `shout` 一定去 `decorate`，和写死的顺序流程一样。

### 2. 条件边：运行时决定

```python
def pick_branch(state: BranchState) -> Literal["weather", "chat"]:
    return state["route"]


builder.add_conditional_edges("classify", pick_branch, {"weather": "weather", "chat": "chat"})
```

- 第一个参数：从哪个节点出发
- 第二个参数：路由函数，读 State 返回下一个节点名
- 第三个参数：映射表，把返回值翻译成节点名，同时起到"合法路由白名单"的作用

### 3. 并行边：一个节点连出多条边

```python
builder.add_edge(START, "outline")
builder.add_edge(START, "example")
```

`START` 同时连到两个节点，它们会在同一个超步（superstep）里执行。后续节点 `merge` 有两条入边，会等两条都完成才执行，天然形成"扇出 → 汇总"。

### 4. 循环边：把边连回去

```python
builder.add_edge("tools", "model")  # 回边
```

示例 4 的 ReAct 循环就是：`model` 有条件地去 `tools`，`tools` 无条件回到 `model`，直到模型不再发起工具调用才走 `END`。**循环必须有终止条件**，否则会一直转，实际运行时用 `recursion_limit` 兜底。

## 六、START 与 END

它们是**虚拟节点**，不对应任何函数：

- `START`：图的入口。`add_edge(START, "第一个节点")` 表示从这里开始执行
- `END`：图的出口。走到 `END` 这次调用就结束，返回最终 State
- 可以有多个节点连到 `END`（示例 2 的两个分支），也可以从 `START` 连出多条边（示例 3 的并行）

## 七、编译与执行

### 1. compile()：声明 → 可执行

```python
graph = builder.compile()
```

编译阶段会校验图的结构（入口是否存在、边指向的节点是否注册过、State 的 reducer 是否可用等），然后产出可执行对象。**没编译的 builder 不能直接运行。**

### 2. invoke()：只要最终结果

```python
final_state = graph.invoke({"text": "hello langgraph"})
# {'text': 'HELLO LANGGRAPH!!!'}
```

入参是初始 State，出参是执行完的完整 State。

### 3. stream()：看每一步

```python
for step in graph.stream(payload, stream_mode="updates"):
    for node, update in step.items():
        print(node, update)
```

`stream_mode="updates"` 每次产出一个 `{节点名: 该节点的增量}`，适合调试和前端逐步展示。常用模式还有 `"values"`（每步完整 State）和 `"messages"`（逐 token 输出）。

### 4. 执行限制与可视化

```python
graph.invoke(payload, config={"recursion_limit": 12})  # 最多执行的超步数
graph.get_graph().draw_mermaid()  # 导出 Mermaid 图结构
```

`recursion_limit` 是循环图的保险丝；超过后抛 `GraphRecursionError`，week02 的 `search_agent.py` 就是用它拦截死循环的。

## 八、Checkpoint 持久化

### 1. 它是什么

Checkpoint 是图**每执行完一个超步就把完整 State 存下来的快照**。开启后每次 `invoke` / `stream` 都会自动写入，解决四类问题：

- **多轮对话**：同一个会话下一轮自动带上历史，不用手动拼 messages
- **会话隔离**：用 `thread_id` 区分不同用户、不同话题
- **断点恢复**：人工确认中断、运行报错、进程重启后，都能从上次位置继续
- **时间旅行**：查看任意历史快照，从旧快照重放或分叉

### 2. 开启方式

```python
graph = builder.compile(checkpointer=InMemorySaver())

config = {"configurable": {"thread_id": "user-a"}}
graph.invoke({"messages": [HumanMessage(content="第一句")]}, config)
graph.invoke({"messages": [HumanMessage(content="第二句")]}, config)  # 自动带上第一轮
```

三个要点：

1. checkpointer 在 `compile()` 时传入，不是 `invoke()` 时传
2. 每次执行都要给 `configurable.thread_id`，它既是会话 ID，也是 checkpoint 的分组键
3. 同一 thread 的 State 自动续接，不同 thread 完全隔离

### 3. 三种实现

| 实现 | 存储位置 | 适用场景 |
|---|---|---|
| `InMemorySaver` | 进程内存 | 开发调试、单元测试；进程退出即丢失 |
| `SqliteSaver` | 本地 SQLite 文件 | 单机应用、演示；重启后仍在 |
| `PostgresSaver` | 数据库 | 生产环境、多实例共享 |

SQLite 版需要安装 `langgraph-checkpoint-sqlite`（项目里已通过 `uv add` 加入依赖）。

### 4. 常用 API

```python
snapshot = graph.get_state(config)
snapshot.values  # 当前的完整 State
snapshot.next  # 下一步要执行的节点；为空说明已跑完
snapshot.metadata  # step / source / writes 等元信息
snapshot.config  # 含 checkpoint_id

for item in graph.get_state_history(config):  # 新 → 旧
    print(item.metadata["step"], item.values)

graph.update_state(config, {"messages": [...]})  # 手动写入，生成新快照
```

- `get_state`：拿最新快照，也是人工确认后继续执行的依据
- `get_state_history`：遍历全部快照，每条都有 `checkpoint_id`
- `update_state`：人工修正状态、注入消息，Human-in-the-loop 常用
- 把带 `checkpoint_id` 的 config 交给 `get_state` 可读取任意历史点；`invoke(None, ...)` 可从该快照继续执行（时间旅行）

### 5. 存了什么

每个超步一条记录：全量 State、待执行节点 `next`、metadata（step / source / writes / parent checkpoint）、`checkpoint_id`。所以既能恢复执行，也能按 id 回溯。

### 6. 示例观察

`checkpoint.py` 只封装缓存工具（`memory_saver` / `sqlite_saver` / `thread_config` / `get_snapshot` / `get_history`），对话流程和调用方式放在 `graph_basics.py` 的示例 5 与 `memory` / `save` / `load` 命令里。

```bash
uv run python week03/graph_basics.py memory     # 内存版：多轮累积、thread 隔离、历史快照
uv run python week03/graph_basics.py save       # 写入 week03/checkpoints.db
uv run python week03/graph_basics.py load       # 新进程恢复并继续第 3 轮
```

`save` 跑完后关掉进程再跑 `load`，历史仍在；这就是它和 `InMemorySaver` 的本质区别——存储介质决定了生命周期。

### 7. 与 week02 的关系

week02 的 `search_agent.py` 已经用了 `InMemorySaver()` + `thread_id`：`HumanInTheLoopMiddleware` 的 `interrupt` 之所以能暂停并在 `Command(resume=...)` 后继续，就是因为 checkpoint 保存了执行位置和状态。把它换成 `SqliteSaver`，进程重启后仍能恢复。

## 九、graph_basics 的四个示例对照

| 示例 | 演示的边 | 观察点 |
|---|---|---|
| basic | 普通边 | State 如何被节点逐步修改 |
| branch | 条件边 | 同一张图按输入走不同分支 |
| parallel | 并行边 | reducer 如何合并两个节点同时写入的字段 |
| react | 条件边 + 回边 | 循环如何形成、如何终止 |

## 十、和 week02 的 search_agent 对照

| week02 里的东西 | 对应本周概念 |
|---|---|
| `create_agent(model, tools)` | 官方预置好的图：model 节点 + tools 节点 + 条件边 + 回边 |
| `state["messages"]` | State，字段用 `add_messages` reducer |
| `guard_tool_call` 中间件 | 包在 tools 节点外的一层逻辑 |
| `InMemorySaver()` | 按 `thread_id` 保存每轮执行后的 State |
| `recursion_limit=MAX_STEPS` | 图执行的步数上限 |
| `stream(stream_mode="updates")` | 与示例 4 完全一致的执行方式 |

自己动手写完示例 4，再回头看 `create_agent`，会发现它只是把"模型节点、工具节点、循环边"替你组装好了。

## 十一、自检

- [ ] 能说清 State、Node、Edge 三者的职责边界
- [ ] 知道节点返回的是部分更新，不是完整 State
- [ ] 能解释 reducer 解决什么问题，什么场景必须用
- [ ] 能区分普通边、条件边、并行边、循环边
- [ ] 知道 START / END 是虚拟节点
- [ ] 能说清 compile 前后对象的区别，以及 invoke 与 stream 的差别
- [ ] 知道 checkpointer 在 compile 时传，thread_id 在每次执行时传
- [ ] 能说清 InMemorySaver 与 SqliteSaver 的生命周期差异
- [ ] 会用 get_state / get_state_history 查看快照与历史
