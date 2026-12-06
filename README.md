# Serpulo Lab

让 AI 在 Docker 里修改自己的 Mindustry 玩家代码，在原版服务器上练习，再由宿主比较新旧两个版本。长期目标是让同一套策略在陌生的塞普罗进攻地图上获胜。AI 自己选练习图、提假设、写工具和安排练习，人负责固定玩家权限与晋级标准。[两条铁律](AGENTS.md)

## 开始

宿主需要 Linux 或 WSL、Python 3.10+ 和可用的 Docker 引擎。使用 Vertex 服务账号时还需要宿主的 `openssl`。首次构建会下载 Mindustry v160.8 原版服务端并核对 SHA-256。

```sh
./labctl setup
./labctl doctor
./labctl practice --arena A --seconds 30
./labctl train --profile quick --rounds 1
```

初始玩家只会根据眼前的矿和核心库存选择采矿。练习可直接运行。自主开发使用宿主上的模型。可通过 `SERPULO_LLM_ENDPOINT` 指定完整的 Chat Completions 地址、`SERPULO_LLM_MODEL` 指定模型，并通过 `SERPULO_LLM_API_KEY` 或 `GOOGLE_APPLICATION_CREDENTIALS` 选择认证方式。Vertex 服务账号可自动推导 global 端点。也可把 `model`、`endpoint`、`credentials_file`、`proxy`（可选）存进仅自己可读的 `lab.local.json`。密钥只在宿主上使用。

## 训练和监测

```sh
./labctl train --rounds 1            # 一轮正式训练
./labctl train --forever --jobs 3    # 连续正式训练（并发 3 路原版评测），Ctrl-C 停止
./labctl status --watch              # 在另一个终端每两秒查看正在进行的对局
./labctl history --profile standard  # 每轮的假设、对照分数、晋级原因和 token 用量
./labctl audit --jobs 3              # 用当前正式版本单独跑保留图
```

要关闭终端后继续跑，执行 `nohup ./labctl train --forever > .lab/train.log 2>&1 &`。需要保持宿主和 Docker 运行。重新执行同一训练命令会从最后一次晋级的版本继续。未完成的对照会记为中断。训练器对临时基础设施故障等待 30 秒后重试。

| 评测 | 每个版本的对局 | 晋级条件 |
| --- | --- | --- |
| `quick` 快速验收 | 一张训练图，32 秒，一次 | 优于旧版，只更新快速验收版本 |
| `standard` 正式训练 | 两张训练图，每张两次，每局最多 480 秒。通过后，在独立验证图再打两次 | 训练对照改善，验证对照持平或改善 |
| `audit` 盲测 | 一张开发阶段不可用的保留图，默认三次，每局最多 900 秒 | 供人查看，不更新版本 |

同一组对照两边使用同一张图、同一时限和原版 1 倍速，轮换出场顺序。胜负由服务端的实际终局事件确认，超时单列。先比较胜局、负局，再比较敌核心受损和相对开局新增的生产、出兵里程碑。任一张图胜局减少，或胜局持平但负局增加，都会挡住晋级。实战崩溃和编译失败也会保留原版本。

## 调试窗口与 Windows 客户端

首次使用或更新游戏桥接代码后运行 `./labctl setup`。另开一个 WSL 终端运行 `./labctl debug`，Windows 浏览器打开 [本机调试窗口](http://127.0.0.1:8765/)。也可以运行 `./labctl debug --interactive`，启动时就开好互动局。

| 在 Windows 上使用 | 入口 | 用法 |
| --- | --- | --- |
| 看实时或历史记录 | 窗口的“训练观察”与“训练开发” | 选择对局或轮次，展开时间线查看决策摘要、工具参数、返回值或错误。旧对局显示原日志保留的内容。 |
| 旁观正在进行的训练或练习 | Mindustry v160.8 → 加入游戏 → 添加服务器 → `127.0.0.1:6567` | 窗口显示“转播中”即可加入。转播发送当前普通玩家副本的世界快照和实时更新，旁观输入在转播端丢弃。对局更换后可重新连接。 |
| 与 AI 同场调试 | 窗口的“互动调试”→“新建互动局”，游戏连接 `127.0.0.1:6568` | AI 默认待命。在游戏聊天中输入 `@ai` 加问题或指令，也可在窗口发消息。`@ai run 30` 试跑当前策略 30 秒，`@ai stop` 停止动作。 |

策略可以用 `game("decision", summary="…")` 在改变计划时记录简短意图。新对局还会为玩家指令记录动作摘要，并在过大的参数或结果预览上标记截断。调试局从所选版本配置（默认 `standard`）的当前冠军创建私有源码副本。AI 可在沙箱内编辑、构建，并通过同一套 SDK 和玩家执行链在当前互动局试跑。退出互动局后，记录留在 `.lab/debug/matches/` 供人复盘，训练器只从自己的对局和轮次读取反馈。

## 玩家能读什么、改什么

策略只有一个游戏入口 `from sdk import game`。客户端以普通玩家身份通过标准协议加入比赛。`world` 可分段读取登录时服务器发给这个玩家的原始世界数据流。`packets` 返回本局最近收到的游戏 RPC 包体、类型和序号，包括实体、方块和状态同步。两者的二进制数据均编码为 Base64。开启战争迷雾时，原始包只开放服务端按本队视野筛选过的实体同步，地图按可见地块查询。

AI 也可以按编号或坐标读取单位、地形、可见建筑、己方库存、运输带上物品的位置和工厂进度。移动、采矿、建造、运输、配置和指挥都走玩家指令。[接口参数](lab/training.py) · [客户端实现](bridge/PlayerIO.java)

```python
from sdk import game

state = game("self")
own = game("units", team=state["team"])["rows"]
positions = {unit["id"]: (unit["x"], unit["y"]) for unit in own}
core = state["core"]
inventory = game("sense", x=core["x"], y=core["y"], fields=["totalItems"])
frames = game("packets", after=0, limit=4)
```

例如，AI 可以保存本次命令的单位编号、目标和时间，随后再次读取位置，判断单位是否持续没有接近目标。它可以用同一方法比较运输带物品位置和下游库存。判断规则及恢复动作都可以写成自己的工具。每次试训结束，开发容器的 `/tmp/last-player.log`、`/tmp/last-observations.jsonl`、`/tmp/last-actions.jsonl` 提供玩家自己的诊断输出、近期观测和动作，失败的试训也可以复盘。

AI 的可写源码在开发容器的 `/work`，可增删 Python 或 Java 文件，修改 `build.sh`，编译和测试。`player.py` 是对局入口，标准输出用于游戏协议，调试输出写标准错误。每次评测从源码快照重新构建。开发步数用尽时，裁判会尝试评测最后一份有改动且能独立构建的源码。容器使用普通用户、只读根文件系统和临时工作盘，与网络出口、宿主目录、Docker 套接字及服务端控制台隔离。对局策略可经 `game("reason", prompt=...)` 向宿主请求文本，每局至多 12 次，推理占用对局时间。

## 版本和对局证据

```sh
./labctl status
./labctl history --profile quick --limit 3
./labctl show VERSION --file player.py
./labctl rollback --profile standard             # 回到当前版本的前任
./labctl rollback --profile standard --to VERSION
python3 -m unittest discover -s tests
SERPULO_TEST_GAME=1 python3 -m unittest discover -s tests  # 含原版联网、同步包和裁判终局测试
```

宿主的 `.lab/lab.sqlite3` 保存试训与提交时的源码快照、每轮记录和快速/正式两个独立版本指针。拒绝、平局或中断会保留旧版本，已归档源码仍然可查。下一轮开发可以调阅近期候选源码，以及训练图上新旧版本各自的操作次数、错误和得分。盲测报告只供宿主查看。

开发工具调用保存在 `.lab/rounds/<轮号>/developer.jsonl`。每局的 `.lab/matches/<对局编号>/` 包含玩家与服务器日志、动作、近期普通观测、裁判采样和 `result.json`。动作量很大时保留日志首段及最后 60 条，记录省略数量。训练源码快照只含文本源文件。

游戏代码和关卡来自 Anuken 的 Mindustry v160.8。玩家客户端按上游网络 API 编译。项目使用 GPLv3。[上游源码](https://github.com/Anuken/Mindustry/tree/v160.8) · [原版发行包](https://github.com/Anuken/Mindustry/releases/tag/v160.8) · [许可证](LICENSE)
