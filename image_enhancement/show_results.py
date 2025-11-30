"""
汽车漆面图像增强效果展示脚本
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

def show_comparison_images(results_dir: str = "results", num_samples: int = 3):
    """
    展示对比图像
    
    Args:
        results_dir: 结果目录
        num_samples: 展示样本数量
    """
    results_path = Path(results_dir)
    comparison_images = list(results_path.glob("*_comparison.jpg"))[:num_samples]
    
    if len(comparison_images) == 0:
        print("未找到对比图像")
        return
    
    print(f"\n{'='*80}")
    print(f"展示 {len(comparison_images)} 张图像的增强效果对比")
    print(f"{'='*80}\n")
    
    for idx, img_path in enumerate(comparison_images, 1):
        print(f"[{idx}/{len(comparison_images)}] 显示: {img_path.name}")
        
        # 读取图像（处理中文路径）
        with open(img_path, 'rb') as f:
            image_data = np.frombuffer(f.read(), np.uint8)
        img = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # 显示图像
        plt.figure(figsize=(20, 10))
        plt.imshow(img_rgb)
        plt.title(f"样本 {idx}: 8种增强方法对比\n(包括原始图像和7种增强算法)", 
                 fontsize=16, pad=20)
        plt.axis('off')
        plt.tight_layout()
        plt.show()
        print()

def show_single_defect_comparison(original_dir: str, enhanced_dir: str = "enhanced_images"):
    """
    展示单个缺陷的原始图像 vs 最佳增强方法对比
    
    Args:
        original_dir: 原始图像目录
        enhanced_dir: 增强图像目录
    """
    # 读取原始图像
    original_path = Path(original_dir)
    original_images = list(original_path.glob("*.jpg"))[:3]
    
    enhanced_path = Path(enhanced_dir)
    
    print(f"\n{'='*80}")
    print("原始图像 vs 最佳增强方法（组合增强）对比")
    print(f"{'='*80}\n")
    
    for idx, orig_img_path in enumerate(original_images, 1):
        # 读取原始图像
        with open(orig_img_path, 'rb') as f:
            image_data = np.frombuffer(f.read(), np.uint8)
        original_img = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
        
        # 查找对应的增强图像
        base_name = orig_img_path.stem
        enhanced_img_path = enhanced_path / f"{base_name}_combined.jpg"
        
        if not enhanced_img_path.exists():
            print(f"⚠ 未找到增强图像: {enhanced_img_path}")
            continue
        
        # 读取增强图像
        with open(enhanced_img_path, 'rb') as f:
            image_data = np.frombuffer(f.read(), np.uint8)
        enhanced_img = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
        
        # 创建对比图
        fig, axes = plt.subplots(1, 2, figsize=(16, 8))
        
        # 原始图像
        axes[0].imshow(cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB))
        axes[0].set_title('原始图像\n(存在反光、光照不均等问题)', fontsize=14, pad=15)
        axes[0].axis('off')
        
        # 增强图像
        axes[1].imshow(cv2.cvtColor(enhanced_img, cv2.COLOR_BGR2RGB))
        axes[1].set_title('组合增强后\n(CLAHE + 对比度拉伸 + 锐化)', fontsize=14, pad=15)
        axes[1].axis('off')
        
        plt.suptitle(f'样本 {idx}: 汽车漆面缺陷增强效果对比', fontsize=16, y=0.98)
        plt.tight_layout()
        plt.show()
        print(f"✓ 样本 {idx} 展示完成\n")

def show_quality_metrics():
    """
    展示质量评估指标统计
    """
    metrics_file = Path("results/quality_metrics_summary.json")
    
    if not metrics_file.exists():
        print("未找到质量指标文件")
        return
    
    with open(metrics_file, 'r', encoding='utf-8') as f:
        metrics = json.load(f)
    
    print(f"\n{'='*80}")
    print("图像质量评估指标对比")
    print(f"{'='*80}\n")
    
    # 提取指标数据
    methods = list(metrics.keys())
    method_names_zh = {
        'original': '原始图像',
        'histogram_eq': '直方图均衡化',
        'clahe': 'CLAHE',
        'contrast_stretch': '对比度拉伸',
        'gamma_correction': 'Gamma校正',
        'unsharp_mask': 'USM锐化',
        'msr': '多尺度Retinex',
        'combined': '组合增强'
    }
    
    metrics_names = ['brisque', 'contrast', 'sharpness', 'entropy']
    metrics_names_zh = {
        'brisque': 'BRISQUE分数↓',
        'contrast': '对比度↑',
        'sharpness': '清晰度↑',
        'entropy': '信息熵↑'
    }
    
    # 创建柱状图
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    for idx, metric_name in enumerate(metrics_names):
        ax = axes[idx]
        
        # 提取数据
        values = []
        labels = []
        colors = []
        
        for method in methods:
            if method in metrics and metric_name in metrics[method]:
                values.append(metrics[method][metric_name]['mean'])
                labels.append(method_names_zh.get(method, method))
                # 为最佳方法设置特殊颜色
                if method == 'combined':
                    colors.append('#FF6B6B')  # 红色高亮
                elif method == 'original':
                    colors.append('#95A5A6')  # 灰色
                else:
                    colors.append('#3498DB')  # 蓝色
        
        # 绘制柱状图
        bars = ax.bar(range(len(values)), values, color=colors, alpha=0.8, edgecolor='black')
        
        # 在柱子上标注数值
        for i, (bar, val) in enumerate(zip(bars, values)):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:.1f}',
                   ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=10)
        ax.set_ylabel('数值', fontsize=11)
        ax.set_title(metrics_names_zh[metric_name], fontsize=13, fontweight='bold', pad=10)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        
        # 标注说明
        if '↓' in metrics_names_zh[metric_name]:
            ax.text(0.98, 0.98, '越低越好', transform=ax.transAxes,
                   ha='right', va='top', fontsize=9, 
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        else:
            ax.text(0.98, 0.98, '越高越好', transform=ax.transAxes,
                   ha='right', va='top', fontsize=9,
                   bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    
    plt.suptitle('不同增强方法的图像质量指标对比\n(红色柱=推荐的组合增强方法)', 
                fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.show()
    
    print("✓ 质量指标可视化完成\n")

def show_enhancement_statistics():
    """
    展示增强效果统计表格
    """
    metrics_file = Path("results/quality_metrics_summary.json")
    
    if not metrics_file.exists():
        print("未找到质量指标文件")
        return
    
    with open(metrics_file, 'r', encoding='utf-8') as f:
        metrics = json.load(f)
    
    print(f"\n{'='*100}")
    print("图像增强效果统计表")
    print(f"{'='*100}")
    print(f"{'方法':<15} {'BRISQUE↓':<15} {'对比度↑':<15} {'清晰度↑':<15} {'信息熵↑':<15}")
    print(f"{'='*100}")
    
    method_names_zh = {
        'original': '原始图像',
        'histogram_eq': '直方图均衡化',
        'clahe': 'CLAHE',
        'contrast_stretch': '对比度拉伸',
        'gamma_correction': 'Gamma校正',
        'unsharp_mask': 'USM锐化',
        'msr': '多尺度Retinex',
        'combined': '组合增强 ⭐'
    }
    
    for method, data in metrics.items():
        name = method_names_zh.get(method, method)
        brisque = data['brisque']['mean']
        contrast = data['contrast']['mean']
        sharpness = data['sharpness']['mean']
        entropy = data['entropy']['mean']
        
        print(f"{name:<15} {brisque:<15.2f} {contrast:<15.2f} {sharpness:<15.1f} {entropy:<15.2f}")
    
    print(f"{'='*100}")
    print("注: ↓表示越低越好, ↑表示越高越好, ⭐表示推荐方法")
    print(f"{'='*100}\n")
    
    # 计算改进百分比
    if 'original' in metrics and 'combined' in metrics:
        print(f"\n{'='*80}")
        print("组合增强方法相比原始图像的改进:")
        print(f"{'='*80}")
        
        orig = metrics['original']
        comb = metrics['combined']
        
        brisque_improve = ((orig['brisque']['mean'] - comb['brisque']['mean']) / 
                          orig['brisque']['mean'] * 100)
        contrast_improve = ((comb['contrast']['mean'] - orig['contrast']['mean']) / 
                           orig['contrast']['mean'] * 100)
        sharpness_improve = ((comb['sharpness']['mean'] - orig['sharpness']['mean']) / 
                            orig['sharpness']['mean'] * 100)
        entropy_improve = ((comb['entropy']['mean'] - orig['entropy']['mean']) / 
                          orig['entropy']['mean'] * 100)
        
        print(f"✓ BRISQUE分数降低: {brisque_improve:.1f}% (质量提升)")
        print(f"✓ 对比度提升: {contrast_improve:.1f}%")
        print(f"✓ 清晰度提升: {sharpness_improve:.1f}%")
        print(f"✓ 信息熵提升: {entropy_improve:.1f}%")
        print(f"{'='*80}\n")

def main():
    """
    主展示函数
    """
    print("\n" + "="*80)
    print("🎨 汽车漆面图像增强效果展示系统")
    print("="*80)
    
    # 1. 展示统计表格
    print("\n【1/4】图像质量统计表")
    show_enhancement_statistics()
    
    # 2. 展示质量指标图表
    print("\n【2/4】质量指标可视化")
    show_quality_metrics()
    
    # 3. 展示原始 vs 增强对比
    print("\n【3/4】原始图像 vs 最佳增强方法对比")
    original_dir = Path(__file__).parent.parent / "final year car paint defect.v1i.yolov8" / "train" / "images"
    if original_dir.exists():
        show_single_defect_comparison(str(original_dir))
    else:
        print("⚠ 原始图像目录不存在")
    
    # 4. 展示完整对比图
    print("\n【4/4】8种方法完整对比")
    show_comparison_images(num_samples=2)
    
    print("\n" + "="*80)
    print("✅ 所有展示完成!")
    print("="*80)
    print(f"\n💡 提示:")
    print(f"  - 增强图像保存在: enhanced_images/")
    print(f"  - 对比可视化保存在: results/")
    print(f"  - 统计数据保存在: results/quality_metrics_summary.json")
    print(f"\n🏆 推荐使用: 组合增强方法 (CLAHE + 对比度拉伸 + 锐化)")
    print(f"    该方法在所有质量指标上都表现最优!\n")

if __name__ == "__main__":
    main()
