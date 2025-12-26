"""
Example script for running the evolving resize agent
演示如何使用自进化的resize agent
"""
import asyncio
from pathlib import Path
from src.intelligent_evolve_resize_agent.graph import graph
from src.intelligent_evolve_resize_agent.schema import State
from datetime import datetime
import os
from langchain_core.runnables import RunnableConfig

async def run_evolve_agent(
    image_path: str,
    target_ratio: float,
    output_dir: str = "outputs/evolve",
    ask_for_critic: bool = True,
    critic_role: str = "agent",  # "human" or "agent"
    max_revision_rounds: int = 2
):
    """
    运行自进化的resize agent
    
    Args:
        image_path: 输入图像路径
        target_ratio: 目标宽高比
        output_dir: 输出目录
        ask_for_critic: 是否启用critic评估
        critic_role: critic角色 ("human" 或 "agent")
        max_revision_rounds: 最大修订轮次
    """
    os.makedirs(output_dir, exist_ok=True)
    import shutil
    shutil.copy(image_path, os.path.join(output_dir, "input_image.png"))
    # 初始化state
    initial_state: State = {
        "input_image_path": image_path,
        "target_ratio": target_ratio,
        "output_dir": Path(output_dir),
        "ask_for_critic": ask_for_critic,
        "critic_role": critic_role,
        "max_revision_rounds": max_revision_rounds,
        # "model": "gemini-2.5-flash-image"
        "model": "gemini-3-pro-image-preview"
    }
    
    print(f"\n{'='*60}")
    print(f"🚀 Starting Evolving Resize Agent")
    print(f"📸 Input: {image_path}")
    print(f"🎯 Target Ratio: {target_ratio}")
    print(f"👁️  Critic: {critic_role} (enabled: {ask_for_critic})")
    print(f"🔄 Max Revisions: {max_revision_rounds}")
    print(f"{'='*60}\n")
    
    # 编译并运行graph
    app = graph.compile()
    
    result = await app.ainvoke(initial_state, config = RunnableConfig(recursion_limit=200))
    
    print(f"\n{'='*60}")
    print(f"✅ Process Complete!")
    print(f"📊 Final Ratio: {result['current_ratio'][-1]:.2f}")
    print(f"📁 Output: {result['current_image_path'][-1]}")
    print(f"📝 Total Steps: {len(result['plans'])}")
    print(f"{'='*60}\n")
    
    return result

import argparse
parser = argparse.ArgumentParser(description="Resize agent checkpoint")
parser.add_argument("--image_path", "-i", type=str, default="2.jpg", help="Image path")
parser.add_argument("--target_ratio", "-r", type=str, default="1:2", help="Target ratio")
parser.add_argument("--force_reset", "-f", action="store_true", help="Force reset the checkpoint")
parser.add_argument("--model", "-m", type=str, default="flash", help="Model name")
parser.add_argument("--critic", "-c", type=str, default="human", help="Critic role")
args = parser.parse_args()

async def main():
    """示例：运行多个测试案例"""
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    
    image_path = f"assets/images/{args.image_path}"
    target_ratio = args.target_ratio
    output_name = image_path.split("/")[-1].split(".")[0] + '_' + str(target_ratio)
    output_name = output_name.replace(':', '_')
    if args.critic == "agent":
        # 示例1: 使用agent critic（自动评估）
        print("\n🔬 Example 1: Agent Critic (Automatic)")
        await run_evolve_agent(
            image_path=image_path,
            target_ratio=target_ratio,  # 转换为正方形
            output_dir=f"outputs/evolve/agent_{output_name}/" + str(timestamp) ,
            ask_for_critic=True,
            critic_role="agent",
            max_revision_rounds=2
        )
    
    # 示例2: 使用human critic（人工评估）
    elif args.critic == "human":
        print("\n🔬 Example 2: Human Critic (Manual)")
        await run_evolve_agent(
            image_path=image_path,
            target_ratio=target_ratio,
            output_dir=f"outputs/evolve/human_{output_name}/" + str(timestamp) ,
            ask_for_critic=True,
            critic_role="human",
            max_revision_rounds=10
        )
    else:
        # 示例3: 跳过critic（快速模式）
        print("\n🔬 Example 3: No Critic (Fast Mode)")
        await run_evolve_agent(
            image_path=image_path,
            target_ratio=target_ratio,
            output_dir=f"outputs/evolve/nocritic_{output_name}/" + str(timestamp) ,
            ask_for_critic=False,
            critic_role="agent",
            max_revision_rounds=0
        )
    


if __name__ == "__main__":
    asyncio.run(main())
