"""
展示缺陷分割效果
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


def show_segmentation_results():
    """展示分割结果"""
    results_dir = Path("segmentation_results")
    
    # 读取结果JSON
    results_file = results_dir / "segmentation_results.json"
    if not results_file.exists():
        print("未找到结果文件")
        return
    
    with open(results_file, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    print("\n" + "="*80)
    print("🎨 汽车漆面缺陷分割效果展示")
    print("="*80)
    
    # 1. 显示统计信息
    print("\n【统计摘要】")
    iou_scores = [r['iou'] for r in results if r['iou'] is not None]
    print(f"  处理图像数量: {len(results)}")
    print(f"  平均IoU: {np.mean(iou_scores):.4f} ({np.mean(iou_scores)*100:.2f}%)")
    print(f"  最大IoU: {np.max(iou_scores):.4f} ({np.max(iou_scores)*100:.2f}%)")
    print(f"  最小IoU: {np.min(iou_scores):.4f} ({np.min(iou_scores)*100:.2f}%)")
    
    # 2. 显示最好和最差的结果
    sorted_results = sorted(results, key=lambda x: x['iou'] if x['iou'] else 0, reverse=True)
    
    print("\n【最佳分割结果】")
    for i, result in enumerate(sorted_results[:3], 1):
        print(f"  {i}. {result['image_name']}")
        print(f"     IoU: {result['iou']:.4f} ({result['iou']*100:.2f}%)")
        print(f"     缺陷像素: {result['statistics']['defect_pixels']}")
    
    print("\n【展示对比图】")
    # 显示3张对比图
    comparison_images = list(results_dir.glob("comparisons/*_comparison.jpg"))[:3]
    
    for idx, img_path in enumerate(comparison_images, 1):
        print(f"  [{idx}] 显示: {img_path.name}")
        
        # 读取图像
        with open(img_path, 'rb') as f:
            image_data = np.frombuffer(f.read(), np.uint8)
        img = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        plt.figure(figsize=(16, 12))
        plt.imshow(img_rgb)
        plt.title(f"样本 {idx}: 缺陷分割结果对比", fontsize=14, pad=15)
        plt.axis('off')
        plt.tight_layout()
        plt.show()
    
    # 3. 显示IoU可视化
    print("\n【IoU可视化】")
    iou_vis_images = list(results_dir.glob("comparisons/*_iou_visualization.jpg"))[:2]
    
    for idx, img_path in enumerate(iou_vis_images, 1):
        print(f"  [{idx}] 显示IoU计算过程: {img_path.name}")
        
        with open(img_path, 'rb') as f:
            image_data = np.frombuffer(f.read(), np.uint8)
        img = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        plt.figure(figsize=(18, 5))
        plt.imshow(img_rgb)
        plt.title(f"IoU计算过程可视化 - 样本 {idx}", fontsize=14, pad=15)
        plt.axis('off')
        plt.tight_layout()
        plt.show()
    
    # 4. 显示IoU分布图
    print("\n【IoU分布统计】")
    iou_dist_path = results_dir / "iou_distribution.jpg"
    if iou_dist_path.exists():
        with open(iou_dist_path, 'rb') as f:
            image_data = np.frombuffer(f.read(), np.uint8)
        img = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        plt.figure(figsize=(14, 5))
        plt.imshow(img_rgb)
        plt.title("IoU分布统计图", fontsize=14, pad=15)
        plt.axis('off')
        plt.tight_layout()
        plt.show()
    
    print("\n" + "="*80)
    print("✅ 展示完成!")
    print("="*80)
    print("\n💡 分析:")
    print("  ⚠ 当前IoU未达到50%目标，主要原因:")
    print("    1. 缺陷类型多样（污垢、流痕、划痕、水印）")
    print("    2. 缺陷对比度差异大")
    print("    3. 光照不均匀导致阈值难以统一")
    print("    4. 单一阈值方法的局限性")
    print("\n💡 改进建议:")
    print("    1. 针对不同缺陷类型使用不同参数")
    print("    2. 结合边缘检测和纹理特征")
    print("    3. 使用深度学习方法（如U-Net）")
    print("    4. 多尺度融合策略")
    print()


if __name__ == "__main__":
    show_segmentation_results()
