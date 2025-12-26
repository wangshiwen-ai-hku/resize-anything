import sys
import os
import asyncio
import warnings
from pathlib import Path
import glob
# Suppress Google Cloud FutureWarning about Python 3.10
warnings.filterwarnings("ignore", category=FutureWarning, module="google.api_core")

sys.path.insert(0, ".") # Add root to path

from src.intelligent_resize_agent.graph import graph
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from datetime import datetime
import argparse

parser = argparse.ArgumentParser(description="Resize agent checkpoint")
parser.add_argument("--image_path", "-i", type=str, default="2.jpg", help="Image path")
parser.add_argument("--target_ratio", "-r", type=str, default="1:2", help="Target ratio")
parser.add_argument("--force_reset", "-f", action="store_true", help="Force reset the checkpoint")
parser.add_argument("--model", "-m", type=str, default="flash", help="Model name")

args = parser.parse_args()

if args.model == "flash":
    MODEL = "gemini-2.5-flash-image"
elif args.model == "pro":
    MODEL = "gemini-3-pro-image-preview"
else:
    raise ValueError(f"Invalid model name: {args.model}")

IMAGE_PATH = f"assets/images/{args.image_path}"
TARGET_RATIO_STR = args.target_ratio

def parse_ratio(ratio_str):
    if isinstance(ratio_str, str) and ":" in ratio_str:
        w, h = map(int, ratio_str.split(":"))
        return w / h
    return float(ratio_str)

TARGET_RATIO = parse_ratio(TARGET_RATIO_STR)

# Generate a unique output directory based on image and target ratio
image_name = Path(IMAGE_PATH).stem
ratio_suffix = TARGET_RATIO_STR.replace(":", "_")
OUTPUT_DIR = f"outputs/resize_test/{image_name}_{ratio_suffix}"
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_DIR = f"{OUTPUT_DIR}/{timestamp}"

DB_PATH = "checkpoints.db"

async def main():
    # Ensure output dir exists
    output_path = Path(OUTPUT_DIR)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"Task: Resize {IMAGE_PATH} to {TARGET_RATIO_STR} ({TARGET_RATIO})")
    print(f"Output Directory: {output_path}")

    async with AsyncSqliteSaver.from_conn_string(DB_PATH) as memory:
        app = graph.compile(checkpointer=memory)
        
        # Unique thread ID for this specific resize task
        thread_id = f"resize_{image_name}_{ratio_suffix}_v1"
        config = {"configurable": {"thread_id": thread_id}}
        if args.force_reset:
            await memory.adelete_thread(thread_id)
            print(f"Force reset the checkpoint for {thread_id}")
            current_state = None
        else:
            current_state = await app.aget_state(config)
        
        initial_inputs = None
        if current_state is None or not current_state.values:
            print(f"Starting new session '{thread_id}'")
            initial_inputs = {
                "input_image_path": IMAGE_PATH,
                "target_ratio": TARGET_RATIO,
                "output_dir": output_path,
                "model": MODEL
            }
        else:
            print(f"Resuming session '{thread_id}'")
            # Update output_dir in the checkpoint if it changed (e.g. running locally vs elsewhere)
            if str(current_state.values.get("output_dir")) != str(output_path):
                print(f"Updating output_dir to: {output_path}")
                await app.aupdate_state(config, {"output_dir": output_path})
                # Refresh state
                current_state = await app.aget_state(config)

            print(f"Current Node: {current_state.next}")
            # print(f"Current Ratio History: {current_state.values.get('current_ratio', [])}")
            
            initial_inputs = None # Resume execution

        print("Running agent...")
        try:
            # stream_mode="updates" yields dictionaries of {node_name: {updated_state_keys}}
            async for event in app.astream(initial_inputs, config=config, stream_mode="updates"):
                for node, values in event.items():
                    print(f"\n=== Node '{node}' completed ===")
                    
                    if "current_ratio" in values:
                        ratios = values["current_ratio"]
                        if ratios:
                            print(f"  Current Ratio: {ratios[-1]:.2f}")
                    
                    if "plans" in values:
                        plans = values["plans"]
                        if plans:
                            latest_plan = plans[-1]
                            if hasattr(latest_plan, 'edit_prompt'):
                                print(f"  Edit Plan Executed: {latest_plan.action}")
                                print(f"  Prompt: {latest_plan.edit_prompt}")
                            elif hasattr(latest_plan, 'outpainting_prompt'):
                                print(f"  Outpainting Plan Executed: {latest_plan.placement}")
                                print(f"  Prompt: {latest_plan.outpainting_prompt}")
                    
                    if node == "outpainting" and "final_result" in values:
                        print("  Final Result Generated.")
        except KeyboardInterrupt:
            print("\nInterrupted by user. State saved to checkpoint.")
            sys.exit(0)
        except Exception as e:
            print(f"\nError occurred: {e}")
            import traceback
            traceback.print_exc()
            print("\nState saved to checkpoint. Run the script again to retry from the last checkpoint.")
            sys.exit(1)
        finally:
            print("State saved to checkpoint.")
            output_path = str(output_path)
            print(f"Output Directory: {output_path}")
            images = glob.glob(output_path + '/*.jpg') + glob.glob(output_path + '/*.png')
            for image in images:
                print("Generated image path ", image)  

if __name__ == "__main__":
    asyncio.run(main())
