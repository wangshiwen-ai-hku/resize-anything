"""
Experience Manager: 管理agent的经验积累和进化
核心原则：奥卡姆剃刀 - 保持经验精炼、有效、可编辑
"""
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime
import json
from dataclasses import dataclass, asdict

from src.utils.colored_logger import log_info, log_success, log_warning, log_error


@dataclass
class ExperienceRecord:
    """单条经验记录"""
    timestamp: str
    task_type: str  # "edit" or "outpainting"
    scenario: str  # 图像场景类型
    action: str  # EditAction or PaddingStrategy
    prompt: str  # 使用的prompt
    image_path: str  # 操作的图像
    result_path: str  # 结果图像
    feedback: str  # "success", "partial", "failed"
    feedback_detail: str  # 具体反馈内容
    feedback_score: float  # 评分 0-1
    confidence: float  # plan的置信度
    original_ratio: float
    target_ratio: float
    result_ratio: float


class ExperienceManager:
    """经验管理器：记录、提炼、加载经验"""
    
    def __init__(self, experience_dir: Path):
        self.experience_dir = Path(experience_dir)
        self.experience_dir.mkdir(parents=True, exist_ok=True)
        
        # 经验文件路径
        self.raw_records_file = self.experience_dir / "raw_records.jsonl"
        self.action_stats_file = self.experience_dir / "action_stats.json"
        self.prompt_patterns_file = self.experience_dir / "prompt_patterns.json"
        self.human_guidance_file = self.experience_dir / "human_guidance.md"
        
        # 场景分类的规则文件
        self.scenarios_dir = self.experience_dir / "scenarios"
        self.scenarios_dir.mkdir(exist_ok=True)
        
        # 初始化文件
        self._init_experience_files()
    
    def _init_experience_files(self):
        """初始化经验文件（如果不存在）"""
        if not self.raw_records_file.exists():
            self.raw_records_file.touch()
            log_info(f"Created raw records file: {self.raw_records_file}")
        
        if not self.action_stats_file.exists():
            self.action_stats_file.write_text("{}", encoding='utf-8')
        
        if not self.prompt_patterns_file.exists():
            self.prompt_patterns_file.write_text("{}", encoding='utf-8')
        
        if not self.human_guidance_file.exists():
            self._create_default_human_guidance()
        
        # 为每个场景创建默认规则文件
        self._init_scenario_rules()
    
    def _init_scenario_rules(self):
        """初始化各场景的规则文件"""
        scenarios = ["repeated_objects", "landscape", "portrait", "architecture", "abstract", "mixed"]
        
        for scenario in scenarios:
            edit_file = self.scenarios_dir / f"{scenario}_edit.md"
            outpaint_file = self.scenarios_dir / f"{scenario}_outpaint.md"
            
            if not edit_file.exists():
                self._create_scenario_edit_rules(scenario, edit_file)
            
            if not outpaint_file.exists():
                self._create_scenario_outpaint_rules(scenario, outpaint_file)
    
    def _create_scenario_edit_rules(self, scenario: str, file_path: Path):
        """为特定场景创建编辑规则"""
        templates = {
            "repeated_objects": """# Edit Rules for Repeated Objects (重复物体场景)

## Successful Patterns

### Reduce Object Count
- **Action**: `shrink_horizontal` or `shrink_vertical`
- **Prompt Template**: "Reduce the number of [object] from X to Y while keeping their size and appearance unchanged"
- **Examples**:
  - "Reduce the number of columns from 5 to 3 while keeping their style unchanged"
  - "Reduce the number of fish from 8 to 5 while maintaining their size"

### Compress Spacing
- **Action**: `shrink_horizontal` or `shrink_vertical`
- **Prompt Template**: "Compress the [direction] spacing between [objects] by X% while keeping objects intact"

## Critical Rules
1. **NEVER change individual object's aspect ratio**
2. **Be specific about quantities** (from X to Y)
3. **Preserve object appearance**
""",
            "landscape": """# Edit Rules for Landscape (风景场景)

## Successful Patterns

### Crop Sky/Ground
- **Action**: `shrink_vertical`
- **Prompt Template**: "Crop the [sky/ground] area by X% while keeping the main landscape unchanged"

### Compress Horizon
- **Action**: `shrink_horizontal`
- **Prompt Template**: "Compress the horizontal span by X% while maintaining perspective"

## Critical Rules
1. **Preserve main landscape elements**
2. **Maintain natural perspective**
""",
        }
        
        content = templates.get(scenario, f"# Edit Rules for {scenario.title()}\n\n*To be populated with experience*\n")
        file_path.write_text(content, encoding='utf-8')
        log_info(f"Created scenario edit rules: {file_path.name}")
    
    def _create_scenario_outpaint_rules(self, scenario: str, file_path: Path):
        """为特定场景创建outpainting规则"""
        templates = {
            "repeated_objects": """# Outpaint Rules for Repeated Objects

## Successful Patterns

### Extend Pattern
- **Placement**: Based on pattern direction
- **Prompt Template**: "Extend the pattern of [objects] naturally. Keep original [objects] in exact position and unchanged."

## Critical Rules
1. **Maintain pattern consistency**
2. **Keep original objects unchanged**
""",
            "landscape": """# Outpaint Rules for Landscape

## Successful Patterns

### Extend Sky
- **Placement**: `top` or `center`
- **Prompt Template**: "Extend the sky with [description]. Keep the original landscape in exact position."

### Extend Ground
- **Placement**: `bottom` or `center`
- **Prompt Template**: "Extend the ground/water naturally. Keep original content unchanged."

## Critical Rules
1. **Match lighting and atmosphere**
2. **Maintain horizon line**
""",
        }
        
        content = templates.get(scenario, f"# Outpaint Rules for {scenario.title()}\n\n*To be populated with experience*\n")
        file_path.write_text(content, encoding='utf-8')
        log_info(f"Created scenario outpaint rules: {file_path.name}")
    
    def _create_default_human_guidance(self):
        """创建人类指导文件"""
        content = """# Human Guidance (人类指导意见)

*This file has the HIGHEST priority in system prompts*
*人类的指导意见优先级最高*

## General Principles

- 保持主体物体的长宽比不变
- 具体指定数量变化
- 明确指出要保持不变的内容

## Scenario-Specific Guidance

### Repeated Objects (重复物体)
- 对于鱼群、鸟群等生物，优先减少数量而不是压缩间距（密度改变会显得不自然）
- 对于建筑、格子等人造物，可以适当压缩间距

### Landscape (风景)
- 天空延伸时注意云层的连续性
- 地面延伸时注意透视关系

---
*Last Updated: {timestamp}*
*You can manually edit this file to guide the agent*
""".format(timestamp=datetime.now().isoformat())
        
        self.human_guidance_file.write_text(content, encoding='utf-8')
        log_success(f"Created human guidance file: {self.human_guidance_file}")
    
    def load_rules_for_scenario(self, task_type: str, scenario: str) -> str:
        """加载特定场景的规则"""
        file_name = f"{scenario}_{task_type}.md"
        file_path = self.scenarios_dir / file_name
        
        if file_path.exists():
            content = file_path.read_text(encoding='utf-8')
            log_info(f"✅ Loaded {task_type} rules for {scenario} ({len(content)} chars)")
            return content
        else:
            log_warning(f"⚠️  No rules found for {scenario}/{task_type}")
            return ""
    
    def load_human_guidance(self) -> str:
        """加载人类指导意见（最高优先级）"""
        if self.human_guidance_file.exists():
            content = self.human_guidance_file.read_text(encoding='utf-8')
            log_info(f"✅ Loaded human guidance ({len(content)} chars)")
            return content
        return ""
    
    def record_experience(self, record: ExperienceRecord):
        """记录一条原始经验"""
        with open(self.raw_records_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(asdict(record), ensure_ascii=False) + '\n')
        
        log_info(f"📝 Recorded experience: {record.task_type}/{record.scenario} - {record.feedback}")
        
        # 更新action统计
        self._update_action_stats(record)
    
    def _update_action_stats(self, record: ExperienceRecord):
        """更新action统计信息"""
        stats = self.load_action_stats()
        
        key = f"{record.task_type}:{record.scenario}:{record.action}"
        
        if key not in stats:
            stats[key] = {
                "success": 0,
                "failed": 0,
                "total": 0,
                "avg_confidence": 0.0,
                "avg_score": 0.0
            }
        
        stats[key]["total"] += 1
        if record.feedback == "success":
            stats[key]["success"] += 1
        else:
            stats[key]["failed"] += 1
        
        # 更新平均值
        n = stats[key]["total"]
        stats[key]["avg_confidence"] = (stats[key]["avg_confidence"] * (n-1) + record.confidence) / n
        stats[key]["avg_score"] = (stats[key]["avg_score"] * (n-1) + record.feedback_score) / n
        stats[key]["success_rate"] = stats[key]["success"] / stats[key]["total"]
        
        self.action_stats_file.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding='utf-8')
    
    def load_action_stats(self) -> Dict:
        """加载action统计"""
        if self.action_stats_file.exists():
            return json.loads(self.action_stats_file.read_text(encoding='utf-8'))
        return {}
    
    def get_action_stats(self, task_type: str, scenario: str, action: str) -> Optional[Dict]:
        """获取特定action的统计信息"""
        stats = self.load_action_stats()
        key = f"{task_type}:{scenario}:{action}"
        return stats.get(key)
    
    def get_recent_records(self, task_type: Optional[str] = None, scenario: Optional[str] = None, limit: int = 10) -> List[ExperienceRecord]:
        """获取最近的经验记录"""
        if not self.raw_records_file.exists():
            return []
        
        records = []
        with open(self.raw_records_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    if (task_type is None or data['task_type'] == task_type) and \
                       (scenario is None or data['scenario'] == scenario):
                        records.append(ExperienceRecord(**data))
        
        return records[-limit:]
    
    def summarize_recent_experience(self, limit: int = 20) -> Dict[str, any]:
        """总结最近的经验"""
        records = self.get_recent_records(limit=limit)
        
        summary = {
            "total": len(records),
            "success": sum(1 for r in records if r.feedback == "success"),
            "partial": sum(1 for r in records if r.feedback == "partial"),
            "failed": sum(1 for r in records if r.feedback == "failed"),
            "edit_count": sum(1 for r in records if r.task_type == "edit"),
            "outpaint_count": sum(1 for r in records if r.task_type == "outpainting"),
            "avg_score": sum(r.feedback_score for r in records) / len(records) if records else 0,
        }
        
        log_info(f"📊 Experience Summary: {summary['success']}/{summary['total']} successful, avg_score: {summary['avg_score']:.2f}")
        return summary

    async def auto_distill_experience(self, task_type: str, scenario: str, min_success: int = 3):
        """自动提炼经验规则（需要LLM）"""
        from langchain.chat_models import init_chat_model
        from langchain_core.messages import HumanMessage
        from src.config.manager import ConfigManager
        from dataclasses import asdict
        
        # 获取成功案例
        all_records = self.get_recent_records(task_type=task_type, scenario=scenario, limit=100)
        success_records = [r for r in all_records if r.feedback == "success"]
        
        if len(success_records) < min_success:
            log_warning(f"⚠️  Not enough successful cases for {task_type}/{scenario}: {len(success_records)}/{min_success}")
            return None
        
        # 按action分组
        grouped = {}
        for record in success_records:
            if record.action not in grouped:
                grouped[record.action] = []
            grouped[record.action].append(record.prompt)
        
        # 使用LLM分析
        config_path = Path(__file__).parent / "config.yaml"
        config = ConfigManager(config_path)
        agent_config = config.get_agent_config("edit_planner", "core")
        llm = init_chat_model(**asdict(agent_config.model))
        
        distilled_rules = []
        
        for action, prompts in grouped.items():
            if len(prompts) < 2:
                continue
            
            analysis_prompt = f"""Analyze these {len(prompts)} successful prompts for action "{action}" in {scenario} scenario:

{chr(10).join(f"{i+1}. {p}" for i, p in enumerate(prompts[:10]))}

Extract:
1. Common structure/pattern
2. Key phrases that work well
3. A concise template with [placeholders]

Output format:
**Pattern**: [one sentence description]
**Template**: [template with placeholders]
**Example**: [one concrete example]

Be extremely concise (max 3 lines total).
"""
            
            try:
                result = await llm.ainvoke([HumanMessage(content=analysis_prompt)])
                distilled_rules.append(f"\n### {action}\n{result.content}\n")
                log_success(f"✨ Distilled pattern for {action}")
            except Exception as e:
                log_error(f"❌ Failed to distill {action}: {e}")
        
        if distilled_rules:
            # 追加到场景规则文件
            file_path = self.scenarios_dir / f"{scenario}_{task_type}.md"
            current_content = file_path.read_text(encoding='utf-8') if file_path.exists() else ""
            
            # new_section = f"\n\n## Auto-Distilled Patterns ({datetime.now().strftime('%Y-%m-%d')})\n"
            new_section += "".join(distilled_rules)
            # new_section += "\n*These patterns were automatically extracted from successful cases*\n"
            
            file_path.write_text(current_content + new_section, encoding='utf-8')
            log_success(f"✅ Updated {file_path.name} with {len(distilled_rules)} new patterns")
            
            return distilled_rules
        
        return None
    
    def add_human_guidance(self, scenario: str, guidance: str):
        """添加人类指导意见"""
        content = self.human_guidance_file.read_text(encoding='utf-8')
        
        new_guidance = f"\n### {scenario.title()} (Added {datetime.now().strftime('%Y-%m-%d %H:%M')})\n"
        new_guidance += f"- {guidance}\n"
        
        # 在文件末尾添加
        content = content.rstrip() + new_guidance
        self.human_guidance_file.write_text(content, encoding='utf-8')
        log_success(f"✨ Added human guidance for {scenario}")
