# 🧠 Self-Evolving Resize Agent

自进化的智能图像Retarget Agent，能够通过经验积累自动优化prompt和策略。

## 🎯 核心特性

### 1. **场景分类 (Scenario Classification)**
自动识别图像类型，针对不同场景应用不同策略：
- `repeated_objects`: 重复物体（格子、鱼群、建筑群）
- `landscape`: 风景（天空、地面、自然景观）
- `portrait`: 人像
- `architecture`: 单体建筑
- `abstract`: 抽象图案
- `mixed`: 混合场景

### 2. **置信度评分 (Confidence Scoring)**
Agent对每个plan提供置信度评分（0-1），帮助判断：
- 低置信度（<0.6）→ 可能需要人工介入
- 高置信度（>0.8）→ 可以跳过critic

### 3. **Critic评估 (Critic Evaluation)**
两种模式：
- **Agent Critic**: 自动评估结果质量
- **Human Critic**: 人工评估并提供反馈

### 4. **Prompt修订 (Prompt Revision)**
根据critic反馈自动改进prompt并重新生成（最多N轮）

### 5. **经验积累 (Experience Recording)**
记录每次操作的完整信息：
- 场景类型
- Action和Prompt
- 反馈和评分
- 置信度

### 6. **自动提炼 (Auto-Distillation)**
定期分析成功案例，自动提取prompt模式并更新规则文件

## 📁 文件结构

```
experience/
├── raw_records.jsonl              # 原始经验记录
├── action_stats.json              # Action统计信息
├── prompt_patterns.json           # 提取的prompt模式
├── human_guidance.md              # 人类指导意见（最高优先级）
└── scenarios/                      # 按场景分类的规则
    ├── repeated_objects_edit.md
    ├── repeated_objects_outpaint.md
    ├── landscape_edit.md
    ├── landscape_outpaint.md
    └── ...
```

## 🚀 使用方法

### 基础用法

```python
import asyncio
from pathlib import Path
from src.intelligent_evolve_resize_agent.graph import graph
from src.intelligent_evolve_resize_agent.schema import State

async def run():
    initial_state: State = {
        "input_image_path": "assets/images/fish.png",
        "target_ratio": 1.0,  # 转换为正方形
        "output_dir": Path("outputs/evolve"),
        "ask_for_critic": True,
        "critic_role": "agent",  # "human" or "agent"
        "max_revision_rounds": 2,
        "model": "gemini-2.5-flash-image"
    }
    
    app = graph.compile()
    result = await app.ainvoke(initial_state)
    
    print(f"Final ratio: {result['current_ratio'][-1]:.2f}")
    print(f"Output: {result['current_image_path'][-1]}")

asyncio.run(run())
```

### 运行示例

```bash
# 使用agent critic（自动评估）
python run_evolve_agent_example.py

# 或者使用已有的checkpoint脚本
python run_agent_checkpoint_evolve.py
```

## ⚙️ 配置选项

### State参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `ask_for_critic` | bool | True | 是否启用critic评估 |
| `critic_role` | str | "agent" | "human"或"agent" |
| `max_revision_rounds` | int | 2 | 最大修订轮次 |
| `model` | str | "gemini-2.5-flash-image" | 生成模型 |

### 配置文件

编辑 `src/intelligent_evolve_resize_agent/config.yaml` 可以调整：
- 各个agent的模型和温度
- 系统提示词
- Prompt模板

## 📊 工作流程

```
1. [Init] 初始化
   ↓
2. [Classify Scenario] 场景分类
   ↓
3. [Router] 决策路由
   ↓
4. [Edit/Outpaint] 执行操作
   ↓
5. [Critic] 评估结果
   ↓
6. [Record Experience] 记录经验
   ↓
7. [Router] 决定下一步
   - 如果需要revision → 回到步骤4
   - 如果达到目标 → 结束
   - 否则 → 继续下一个操作
```

## 🎓 经验管理

### 查看经验统计

```python
from src.intelligent_evolve_resize_agent.experience_manager import ExperienceManager
from pathlib import Path

exp_mgr = ExperienceManager(Path("experience"))

# 查看最近的经验
summary = exp_mgr.summarize_recent_experience(limit=20)
print(summary)

# 查看特定action的统计
stats = exp_mgr.get_action_stats("edit", "repeated_objects", "shrink_horizontal")
print(f"Success rate: {stats['success_rate']:.1%}")
```

### 手动添加指导意见

编辑 `experience/human_guidance.md`：

```markdown
### Repeated Objects (Added 2025-12-25)
- 对于鱼群，优先减少数量而不是压缩间距
- 具体指定从X个减少到Y个
```

### 触发手动提炼

```python
await exp_mgr.auto_distill_experience("edit", "repeated_objects", min_success=3)
```

## 📝 日志说明

关键日志标记：
- `🎯 [INIT]`: 初始化
- `🔍 [CLASSIFY]`: 场景分类
- `✏️  [EDIT]`: 编辑操作
- `🎨 [OUTPAINT]`: Outpainting操作
- `👁️  [CRITIC]`: Critic评估
- `🔄 [REVISE]`: Prompt修订
- `✨ [RECORD]`: 经验记录
- `🧠 [AUTO-DISTILL]`: 自动提炼
- `🔄 [ROUTER]`: 路由决策

## 🔧 高级功能

### 1. 自定义场景规则

编辑 `experience/scenarios/repeated_objects_edit.md`：

```markdown
### My Custom Pattern
- **Action**: `shrink_horizontal`
- **Prompt Template**: "..."
- **Examples**: ...
```

### 2. 调整提炼频率

在 `record_experience_node` 中修改：

```python
if summary["success"] >= 5:  # 改为你想要的阈值
    await experience_manager.auto_distill_experience(...)
```

### 3. 添加新的场景类型

1. 在 `schema.py` 的 `ImageScenario` 枚举中添加
2. 在 `experience_manager.py` 的 `_init_scenario_rules` 中添加初始化
3. 更新 `config.yaml` 的 `scenario_classifier` 提示词

## ⚠️ 注意事项

1. **首次运行**: 会自动创建 `experience/` 目录和默认规则文件
2. **Human Critic**: 使用时需要在终端交互输入反馈
3. **API调用**: 每次revision会额外调用生成API
4. **经验文件**: 可以随时手动编辑Markdown规则文件
5. **自动提炼**: 需要足够的成功案例才会触发

## 🐛 调试技巧

### 查看详细日志

所有关键步骤都有emoji标记的日志，便于追踪：

```bash
python run_evolve_agent_example.py 2>&1 | grep "\\[.*\\]"
```

### 检查经验记录

```bash
# 查看最近的记录
tail -n 10 experience/raw_records.jsonl | jq .

# 统计成功率
cat experience/raw_records.jsonl | jq -r '.feedback' | sort | uniq -c
```

### 测试单个节点

```python
from src.intelligent_evolve_resize_agent.graph import classify_scenario_node

state = {"current_image_path": ["test.jpg"]}
result = await classify_scenario_node(state)
print(result["image_scenario"])
```

## 📈 性能优化

1. **跳过Critic**: 设置 `ask_for_critic=False` 可以加速
2. **降低温度**: 在config.yaml中降低temperature提高一致性
3. **减少revision轮次**: 设置 `max_revision_rounds=1`
4. **使用缓存**: 相同图像的场景分类可以缓存

## 🤝 贡献指南

欢迎改进：
1. 添加新的场景类型
2. 优化prompt模板
3. 改进自动提炼算法
4. 添加更多统计分析功能

---

**Happy Evolving! 🚀**
