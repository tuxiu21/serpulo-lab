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

## V2 持续研究实验

先完成上面的环境和模型配置。V2 与原来的 `train` 共用训练控制器锁、冠军和独立裁判，同一工作目录一次运行一个控制器。普通玩家权限与跨地图约束对所有研究项目都有效。

```sh
./labctl import-source ../mindustry-stack/Mindustry   # 可选，传入含 v160.8 提交的上游 Git 仓库
./labctl v2 --sessions 1                             # 一次主脑会话，可跨进程继续
./labctl v2 --forever --jobs 3                       # 连续运行，三路正式评测
./labctl research                                    # 在另一终端读取项目、交接报告和最近动作
./labctl dashboard                                   # 只读看板 http://127.0.0.1:8766/
./labctl status --watch                              # 冠军、会话和比赛状态
```

主脑从当前冠军开始。它决定研究任务、是否委派、是否整合以及何时送评。每次会话默认有 24 个主脑步骤，可以通过 `delegate` 分批或一起启动至多两个项目，每个项目 16 步。使用 `--steps`、`--researchers 0|1|2`、`--worker-steps` 调整。项目同名续做，新项目从主脑当前玩家快照开始。主脑等待本批分脑交回报告，再用 `inspect` 检查文件、`adopt` 选择要覆盖的文件。没有自动合并。模型决定采用脚本、实时推理或混合策略。

* 每个项目都有独立无网络 Docker 工作区。文本快照总计最多 512 KB，单文件 160 KB，最多 128 个文件。成功导出的编辑和脚本修改会保存，`research/` 下的笔记和工具只供研究使用。保留 `player.py` 与 `build.sh`。临时文件、缓存、构建产物和游戏房间不跨会话。只保存通用知识，禁止将地图专属信息写入文件和长期记忆。
* `remember` 存放通用结论，`recall` 检索旧记录。普通文字交接与 `report` 均可结束会话。步数耗尽后额外请求一次交接总结，不会强制送评。即使评测拒绝也保留工作区。切换训练器或回滚冠军后，已有项目不会自动重置，主脑可用 `inspect` 和 `adopt` 从 `champion` 取文件。
* `source` 按关键字搜索或分段阅读选定的原版 Java 机制代码，索引由固定版本生成，不导入地图资产。离线时仍可用 `game_spec` 查建筑和单位。所有训练实验只能使用 A、B。`room` 可新开或重置原版进攻或无限资源沙盒，`game` 直接通过普通玩家 SDK 操作，`run` 在同一房间试跑策略。另开练习、委派或结束会话会关闭该房间。`practice` 在正常资源条件下独立试跑 10 到 600 秒，反馈最近的玩家日志、动作与观测。
* 只有主脑显式 `submit` 才创建评测轮次。先独立构建，再走原有对照、必要的复测和验证流程。验证只返回汇总，保留图和个人互动局不进研究。默认 `standard`，用 `--profile quick` 做独立快速实验。获胜是长期目标，原有评测地图和时限不构成中等难度的认证。
* 主脑、分脑、玩家默认分别请求 `max`、`high`、`none`。服务商不支持时可加 `--lead-effort default --worker-effort default --player-effort default` 省略参数。开发工具会话只在内存里续传模型思考字段。每次开发请求最多 16384 输出 Token。默认 `--hourly-tokens 1800000` 会在会话之间查看最近一小时已结束会话的输入和输出总量，达到阈值时每分钟复查。长会话、异常退出与延迟返回可能使统计偏差或超额，不能作为账单硬上限。设为 0 可关闭限速。
* 数据在 `.lab/v2/<profile>/`。各项目的 `.json` 为工作快照，`.jsonl` 为记忆和实验摘要，`.events` 为工具状态、耗时及练习编号。`usage.jsonl` 按主脑会话记录用量。评测轮次另见 `./labctl history`。SIGUSR1 表示完成当前会话及已提交评测后退出，SIGTERM 表示立即停止，进程管理器可能按其重启策略重新启动。

### V2 研究看板

打开[独立看板](http://127.0.0.1:8766/) 或从新版调试窗口进入“研究看板”。左右栏标题可分别选择主脑、分脑、试训或实验室。右栏默认跟随活跃项目、对局或最新记录。点柱状图可定位步骤。每两秒刷新，暂停仅冻结当前页面。界面显示模型主动提供的公开进展、工具事件、交接报告和玩家意图。旧步骤可能没有说明。每次最多读取最近 12 个项目，每个项目 96 步、32 条研究记录，每个对局最多 160 条近期事件。看板无登录验证，默认仅本机访问。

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

AI 的可写源码在开发容器的 `/work`，可增删 Python 或 Java 文件，修改 `build.sh`，编译和测试。`player.py` 是对局入口，标准输出用于游戏协议，调试输出写标准错误。每次评测从源码快照重新构建。开发步数用尽时，裁判会尝试评测最后一份有改动且能独立构建的源码。容器使用普通用户、只读根文件系统和临时工作盘，与网络出口、宿主目录、Docker 套接字及服务端控制台隔离。对局策略可经 `game("reason", prompt=...)` 向宿主请求文本，也可通过 `game("reason_start", prompt=...)` 异步发起并用 `game("reason_poll")` 收取结果。推理期间游戏继续。同一玩家一次只能有一个未取回的请求，单次提示最多 18000 字符，每局共 216000 字符。可选参数 `effort` 取 none、low、high 或 max，`max_tokens` 默认 650、范围 64 到 2048，按每次申请额度扣除，每局合计最多 8192。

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
