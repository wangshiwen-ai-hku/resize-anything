#!/usr/bin/env python3
"""
可视化对比工具 - 并排显示所有中间结果
"""
import sys
import cv2
import numpy as np
from pathlib import Path


def create_comparison(output_dir: str):
    """创建对比图"""
    output_path = Path(output_dir)
    
    if not output_path.exists():
        print(f"Error: Directory not found: {output_dir}")
        return
    
    # 加载所有图像
    images = {}
    image_files = {
        "naive": output_path / "temp" / "naive_resize.jpg",
        "padded": output_path / "padded_image.jpg", 
        "final": output_path / "final_result.jpg"
    }
    
    for name, path in image_files.items():
        if path.exists():
            img = cv2.imread(str(path))
            if img is not None:
                images[name] = img
                print(f"✓ Loaded: {name} - {img.shape}")
            else:
                print(f"✗ Failed to load: {path}")
        else:
            print(f"✗ Not found: {path}")
    
    if len(images) < 2:
        print("Error: Need at least 2 images for comparison")
        return
    
    # 统一高度
    target_height = 800
    resized_images = []
    labels = []
    
    for name, img in images.items():
        h, w = img.shape[:2]
        scale = target_height / h
        new_w = int(w * scale)
        resized = cv2.resize(img, (new_w, target_height))
        
        # 添加标签
        labeled = resized.copy()
        label_text = {
            "naive": "Naive Resize (Baseline)",
            "padded": "Padded Image (Intermediate)",
            "final": "AI Generated (Final)"
        }
        cv2.putText(labeled, label_text.get(name, name), 
                   (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 
                   1, (0, 255, 0), 2)
        
        resized_images.append(labeled)
        labels.append(name)
    
    # 水平拼接
    comparison = np.hstack(resized_images)
    
    # 保存
    comparison_path = output_path / "comparison.jpg"
    cv2.imwrite(str(comparison_path), comparison)
    print(f"\n✅ Comparison saved: {comparison_path}")
    print(f"   Size: {comparison.shape[1]}x{comparison.shape[0]}")
    
    # 也创建一个竖直版本
    vertical_comparison = np.vstack(resized_images)
    vertical_path = output_path / "comparison_vertical.jpg"
    cv2.imwrite(str(vertical_path), vertical_comparison)
    print(f"✅ Vertical comparison saved: {vertical_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python visualize_results.py <output_dir>")
        print("\nExample:")
        print("  python visualize_results.py outputs/resize_test/portrait_400x780")
        sys.exit(1)
    
    output_dir = sys.argv[1]
    create_comparison(output_dir)
