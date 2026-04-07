# TFTAgent (AgentScope)

基于 AgentScope + ReAct 的多智能体云顶之弈推演系统。

项目目标是用结构化 LLM 决策驱动对局，同时将规则计算留在确定性状态机中，做到：
- 可运行：完整对局可推进到胜者产生
- 可观测：回合/阶段日志可回放关键决策
- 可扩展：规则与策略可持续迭代

## 当前能力

### 对局流程
- 5 名玩家异步对局
- 7 个阶段，每阶段 6 回合
- 第 6 回合为打野回合（不进行玩家对战）
- 第 1 阶段支持快速结算

### 经济与等级
- 基础收入 + 利息 + 连胜/连败收入
- 连胜/连败奖励档位：0/1/1/2/2/3
- 每回合固定 +2 经验
- 支持买经验（可多次）与 D 牌（可多次）
- 等级决定可上场弈子数量

### 阶段一礼包规则
- 固定总价值 10（金币价值 + 弈子价值）
- 弈子价值最多 5
- 仅掉落 3 费及以下弈子
- 固定发放 3 个随机散件

### 商店与买牌
- 等级概率发牌
- 买牌自动扣金
- 买牌执行层会优先靠近可合 2 星路径

### 升星与羁绊
- 3 合 1 自动升星（支持链式）
- 羁绊统计已修正：同名上场弈子不重复增加羁绊计数
- 阶段总结只展示已激活羁绊

### 装备系统
- 基于 items.json 的真实合成配方
- 合成会真实消耗散件
- 自动按弈子类别分配装备（如魔法/攻击/坦度倾向）

### 战斗与扣血
- 简化自动战斗
- 扣血规则：阶段基础伤害 + 胜方存活弈子伤害
- 日志中记录基础伤害与存活弈子贡献

### 风格与运营策略
- 支持风格注入（如贪经济、连败、后期）
- 每回合决策包含：
  - 经济动作（存钱/提人口/D牌）
  - 购买动作
  - 卖子动作（可卖备战区和上场区）
  - 连胜/连败节奏选择
- 连胜玩家尽量上满
- 连败玩家可不上满，但会根据血量自动收敛到稳血策略

## 项目结构

- TFT_main.py: 主程序入口，回合编排、广播与日志
- TFT_state.py: 状态机与规则引擎（经济、商店、升星、战斗）
- TFT_schemas.py: Pydantic 结构化输出协议
- TFT_config.py: 配置与卡池构造
- TFT_prompts.py: Prompt 模板
- tft_rag.py: 英雄/装备检索与合成辅助
- set17_data.md: Set17 英雄与羁绊源数据

## 技术栈与落点映射


### 1) AgentScope + ReAct（核心智能体层）
- 使用位置：TFT_main.py
- 关键对象：ReActAgent, Msg, DashScopeMultiAgentFormatter
- 作用：
  - 每位棋手由独立 ReActAgent 驱动
  - 每回合将局面信息组装成 prompt，产出结构化动作
  - 回合后进行 reflection，更新下一回合策略

### 2) LLM 接入（OpenAI 兼容协议）
- 使用位置：TFT_main.py
- 关键对象：OpenAIChatModel
- 作用：
  - 通过 LLM_MODEL_ID / LLM_BASE_URL / LLM_API_KEY 对接不同模型
  - 支持 DashScope/Qwen 与其他兼容 OpenAI 的服务

### 3) Pydantic（结构化协议与防幻觉）
- 使用位置：TFT_schemas.py, TFT_main.py
- 关键模型：ActionModel, ReflectionModel, SimpleTraitModel
- 作用：
  - 将“提人口、D牌、买卖子、节奏选择”约束为强类型字段
  - 非法输出可重试，失败走 fallback，避免状态机崩溃

### 4) 状态机规则引擎（确定性执行）
- 使用位置：TFT_state.py
- 关键能力：
  - 经济结算（利息、连胜连败）
  - 经验与升级（每回合 +2 经验，买经验）
  - 商店刷新、买卖单位、3合1升星
  - 自动上阵、配对、战斗与扣血

### 5) 异步编排（Asyncio）
- 使用位置：TFT_main.py
- 作用：
  - 使用 async/await 编排阶段、回合、玩家决策、反思与播报
  - 保持流程清晰并支持多 Agent 顺序/并发感知

### 6) RAG/检索增强（英雄与装备知识）
- 使用位置：tft_rag.py, TFT_main.py
- 数据来源：simulator/data/generated/champions.json, items.json
- 作用：
  - 为模型注入英雄与装备语义上下文
  - 根据装备配方进行真实合成并消耗散件

### 7) 配置与数据驱动
- 使用位置：TFT_config.py, set17_data.md
- 作用：
  - 等级概率、经济参数、评分权重、羁绊断点集中配置
  - 支持从 Set17 数据解析英雄与羁绊信息

### 8) 可观测性（文本 + JSON 行日志）
- 使用位置：TFT_main.py（round_player / round_combat / stage_summary / stage1_fast_forward）
- 作用：
  - 同时输出人类可读战报与机器可解析事件流
  - 支持回放、统计和后续策略评估

## 安装依赖

推荐 Python 3.9+。

```bash
pip install agentscope pydantic
```

## 环境变量

默认走 OpenAI 兼容接口（示例为 DashScope）。

Linux/macOS:

```bash
export LLM_API_KEY="your_api_key_here"
export LLM_MODEL_ID="qwen-max"
export LLM_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
```

Windows CMD:

```bat
set LLM_API_KEY="your_api_key_here"
set LLM_MODEL_ID="qwen-max"
set LLM_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
```

PowerShell:

```powershell
$env:LLM_API_KEY="your_api_key_here"
$env:LLM_MODEL_ID="qwen-max"
$env:LLM_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
```

可选路径变量：
- TFT_CHAMPIONS_PATH: champions.json 路径
- TFT_ITEMS_PATH: items.json 路径
- TFT_ROUND_LOG_PATH: 回合日志输出路径

## 运行

```bash
python TFT_main.py
```

## 日志说明

默认日志文件：sgs_round_log.txt（可由 TFT_ROUND_LOG_PATH 覆盖）。

日志包含两类信息：
- 可读播报文本
- JSON 行结构化事件

关键事件类型：
- round_player: 单玩家回合决策与执行明细
- round_combat: 对战结果
- stage_summary: 阶段总结（阵容、已激活羁绊、等级）
- stage1_fast_forward: 第一阶段快速结算汇总

关键字段示例：
- 金币链路：gold_start, gold_after_income, remaining_gold
- 经验链路：round_xp_gain, xp_buy_actual, round_level_after
- 运营链路：streak_plan, economy_action, reroll_actual
- 装备链路：components_gained, components_consumed_by_craft, equipped_items_assigned
- 战斗链路：damage, base_damage, survivor_star_sum

## 设计原则

- LLM 负责策略意图，规则引擎负责确定性执行
- 所有关键决策走 Pydantic 结构化协议
- 异常时有 fallback，保证对局不中断
- 通过详细日志支持回放、对比与调参

## 后续可扩展方向

- 细化站位与技能仿真
- 加入更完整的羁绊/装备数值
- 更精细的个体风格参数化（不同选手的提人口与D牌阈值）
- 增加批量跑局与统计分析脚本
