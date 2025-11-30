"""
汽车漆面缺陷分割系统
使用Bradley-Roth自适应阈值 + 形态学处理
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


class DefectSegmentation:
    """汽车漆面缺陷分割类"""
    
    def __init__(self, output_dir: str = "segmentation_results"):
        """
        初始化分割器
        
        Args:
            output_dir: 输出目录
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # 创建子目录
        (self.output_dir / "masks").mkdir(exist_ok=True)
        (self.output_dir / "overlays").mkdir(exist_ok=True)
        (self.output_dir / "comparisons").mkdir(exist_ok=True)
    
    def read_image_with_chinese_path(self, image_path: str) -> np.ndarray:
        """
        读取带中文路径的图像
        
        Args:
            image_path: 图像路径
            
        Returns:
            图像数组
        """
        with open(image_path, 'rb') as f:
            image_data = np.frombuffer(f.read(), np.uint8)
        return cv2.imdecode(image_data, cv2.IMREAD_COLOR)
    
    def bradley_roth_threshold(self, gray: np.ndarray, 
                               window_size: int = 51, 
                               t: float = 0.15) -> np.ndarray:
        """
        Bradley-Roth自适应阈值分割
        使用积分图实现快速计算
        
        Args:
            gray: 灰度图像
            window_size: 窗口大小（必须为奇数）
            t: 阈值参数（0-1之间）
            
        Returns:
            二值化图像
        """
        # 确保window_size为奇数
        if window_size % 2 == 0:
            window_size += 1
        
        rows, cols = gray.shape
        
        # 计算积分图
        integral = cv2.integral(gray)
        
        # 创建输出图像
        binary = np.zeros_like(gray)
        
        # 半窗口大小
        half_window = window_size // 2
        
        # 对每个像素应用自适应阈值
        for i in range(rows):
            for j in range(cols):
                # 计算窗口边界
                x1 = max(0, j - half_window)
                y1 = max(0, i - half_window)
                x2 = min(cols, j + half_window + 1)
                y2 = min(rows, i + half_window + 1)
                
                # 使用积分图计算窗口内的平均值
                count = (x2 - x1) * (y2 - y1)
                sum_val = (integral[y2, x2] - integral[y1, x2] - 
                          integral[y2, x1] + integral[y1, x1])
                
                # 计算阈值
                threshold = (sum_val / count) * (1.0 - t)
                
                # 应用阈值
                if gray[i, j] < threshold:
                    binary[i, j] = 255
        
        return binary
    
    def morphological_reconstruction(self, marker: np.ndarray, 
                                    mask: np.ndarray) -> np.ndarray:
        """
        形态学重建
        
        Args:
            marker: 标记图像
            mask: 掩码图像
            
        Returns:
            重建后的图像
        """
        kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        
        while True:
            expanded = cv2.dilate(marker, kernel)
            expanded = cv2.min(expanded, mask)
            
            if (expanded == marker).all():
                break
            marker = expanded
        
        return marker
    
    def segment_defects(self, image: np.ndarray, 
                       use_enhanced: bool = True,
                       window_size: int = 51,
                       threshold_param: float = 0.15,
                       min_area: int = 50) -> Tuple[np.ndarray, Dict]:
        """
        分割缺陷区域
        
        Args:
            image: 输入图像
            use_enhanced: 是否使用增强图像
            window_size: 自适应阈值窗口大小
            threshold_param: 阈值参数
            min_area: 最小连通域面积
            
        Returns:
            二值掩码和统计信息
        """
        # Step 1: 图像增强（如果需要）
        if use_enhanced:
            # 使用CLAHE增强
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Step 2: 自适应阈值（使用OpenCV优化的实现）
        # 使用高斯自适应阈值，更适合处理光照不均
        binary = cv2.adaptiveThreshold(
            gray, 255, 
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY_INV,
            blockSize=window_size if window_size % 2 == 1 else window_size + 1,
            C=2
        )
        
        # Step 3: 形态学处理 - 开运算去噪
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open, iterations=2)
        
        # Step 4: 形态学处理 - 闭运算填洞
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel_close, iterations=3)
        
        # Step 5: 膨胀操作，扩大缺陷区域
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        dilated = cv2.dilate(closed, kernel_dilate, iterations=2)
        
        # Step 6: 连通域分析和筛选
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(dilated, connectivity=8)
        
        # 创建最终掩码
        final_mask = np.zeros_like(dilated)
        
        valid_components = 0
        for i in range(1, num_labels):  # 跳过背景（标签0）
            area = stats[i, cv2.CC_STAT_AREA]
            
            # 筛选条件：面积大于最小阈值
            if area >= min_area:
                final_mask[labels == i] = 255
                valid_components += 1
        
        # 统计信息
        stats_info = {
            'total_components': int(num_labels - 1),
            'valid_components': int(valid_components),
            'defect_pixels': int(np.sum(final_mask > 0)),
            'defect_ratio': float(np.sum(final_mask > 0) / (final_mask.shape[0] * final_mask.shape[1]))
        }
        
        return final_mask, stats_info
    
    def load_yolo_annotation(self, label_path: str, 
                            img_width: int, 
                            img_height: int) -> np.ndarray:
        """
        加载YOLO格式的标注并转换为掩码
        
        Args:
            label_path: 标注文件路径
            img_width: 图像宽度
            img_height: 图像高度
            
        Returns:
            Ground truth掩码
        """
        mask = np.zeros((img_height, img_width), dtype=np.uint8)
        
        if not Path(label_path).exists():
            return mask
        
        with open(label_path, 'r') as f:
            lines = f.readlines()
        
        for line in lines:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            
            # class_id = int(parts[0])
            coords = [float(x) for x in parts[1:]]
            
            # 转换为像素坐标
            points = []
            for i in range(0, len(coords), 2):
                x = int(coords[i] * img_width)
                y = int(coords[i + 1] * img_height)
                points.append([x, y])
            
            # 绘制多边形
            if len(points) >= 3:
                points_array = np.array(points, dtype=np.int32)
                cv2.fillPoly(mask, [points_array], 255)
        
        return mask
    
    def calculate_iou(self, pred_mask: np.ndarray, 
                     gt_mask: np.ndarray) -> float:
        """
        计算IoU (Intersection over Union)
        
        Args:
            pred_mask: 预测掩码
            gt_mask: Ground truth掩码
            
        Returns:
            IoU值
        """
        # 确保是二值图像
        pred_binary = (pred_mask > 0).astype(np.uint8)
        gt_binary = (gt_mask > 0).astype(np.uint8)
        
        # 计算交集和并集
        intersection = np.logical_and(pred_binary, gt_binary).sum()
        union = np.logical_or(pred_binary, gt_binary).sum()
        
        if union == 0:
            return 0.0
        
        iou = intersection / union
        return iou
    
    def visualize_segmentation(self, image: np.ndarray, 
                              pred_mask: np.ndarray,
                              gt_mask: np.ndarray = None,
                              iou: float = None,
                              save_path: str = None):
        """
        可视化分割结果
        
        Args:
            image: 原始图像
            pred_mask: 预测掩码
            gt_mask: Ground truth掩码
            iou: IoU值
            save_path: 保存路径
        """
        if gt_mask is not None:
            fig, axes = plt.subplots(2, 2, figsize=(14, 12))
            axes = axes.flatten()
        else:
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # 原始图像
        axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axes[0].set_title('原始图像', fontsize=12, pad=10)
        axes[0].axis('off')
        
        # 分割掩码
        axes[1].imshow(pred_mask, cmap='gray')
        axes[1].set_title('分割结果（二值掩码）', fontsize=12, pad=10)
        axes[1].axis('off')
        
        # 叠加显示
        overlay = image.copy()
        overlay[pred_mask > 0] = [0, 255, 0]  # 绿色标记缺陷
        blended = cv2.addWeighted(image, 0.6, overlay, 0.4, 0)
        axes[2].imshow(cv2.cvtColor(blended, cv2.COLOR_BGR2RGB))
        axes[2].set_title('分割结果叠加显示', fontsize=12, pad=10)
        axes[2].axis('off')
        
        if gt_mask is not None:
            # Ground truth
            axes[3].imshow(gt_mask, cmap='gray')
            title = 'Ground Truth'
            if iou is not None:
                title += f'\nIoU: {iou:.4f} ({iou*100:.2f}%)'
            axes[3].set_title(title, fontsize=12, pad=10)
            axes[3].axis('off')
        
        # 总标题
        if iou is not None:
            if iou >= 0.5:
                status = '✓ 良好'
                color = 'green'
            else:
                status = '⚠ 需改进'
                color = 'orange'
            fig.suptitle(f'缺陷分割结果 | IoU: {iou:.4f} ({iou*100:.2f}%) {status}',
                        fontsize=14, fontweight='bold', color=color)
        else:
            fig.suptitle('缺陷分割结果', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ 可视化结果已保存: {save_path}")
        
        plt.close()
    
    def create_iou_visualization(self, pred_mask: np.ndarray,
                                 gt_mask: np.ndarray,
                                 iou: float,
                                 save_path: str = None):
        """
        创建IoU可视化图（展示交集和并集）
        
        Args:
            pred_mask: 预测掩码
            gt_mask: Ground truth掩码
            iou: IoU值
            save_path: 保存路径
        """
        fig, axes = plt.subplots(1, 4, figsize=(18, 4))
        
        # 预测结果
        axes[0].imshow(pred_mask, cmap='Blues')
        axes[0].set_title('预测掩码 (Candidate)', fontsize=11)
        axes[0].axis('off')
        
        # Ground truth
        axes[1].imshow(gt_mask, cmap='Oranges')
        axes[1].set_title('真实标注 (Ground Truth)', fontsize=11)
        axes[1].axis('off')
        
        # 交集
        intersection = np.logical_and(pred_mask > 0, gt_mask > 0).astype(np.uint8) * 255
        axes[2].imshow(intersection, cmap='Greens')
        axes[2].set_title(f'交集 (C ∩ G)\n像素数: {np.sum(intersection > 0)}', fontsize=11)
        axes[2].axis('off')
        
        # 并集
        union = np.logical_or(pred_mask > 0, gt_mask > 0).astype(np.uint8) * 255
        axes[3].imshow(union, cmap='Reds')
        axes[3].set_title(f'并集 (C ∪ G)\n像素数: {np.sum(union > 0)}', fontsize=11)
        axes[3].axis('off')
        
        # 添加IoU计算公式
        fig.suptitle(f'IoU = (C ∩ G) / (C ∪ G) = {iou:.4f} ({iou*100:.2f}%)',
                    fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        plt.close()
    
    def process_single_image(self, image_path: str, 
                            label_path: str = None,
                            use_enhanced: bool = True) -> Dict:
        """
        处理单张图像
        
        Args:
            image_path: 图像路径
            label_path: 标注文件路径
            use_enhanced: 是否使用增强
            
        Returns:
            处理结果字典
        """
        # 读取图像
        image = self.read_image_with_chinese_path(image_path)
        img_height, img_width = image.shape[:2]
        
        # 分割缺陷
        pred_mask, stats = self.segment_defects(image, use_enhanced=use_enhanced)
        
        # 加载ground truth（如果有）
        gt_mask = None
        iou = None
        if label_path and Path(label_path).exists():
            gt_mask = self.load_yolo_annotation(label_path, img_width, img_height)
            iou = self.calculate_iou(pred_mask, gt_mask)
        
        # 保存结果
        image_name = Path(image_path).stem
        
        # 保存掩码
        mask_path = self.output_dir / "masks" / f"{image_name}_mask.png"
        cv2.imwrite(str(mask_path), pred_mask)
        
        # 保存叠加图
        overlay = image.copy()
        overlay[pred_mask > 0] = [0, 255, 0]
        blended = cv2.addWeighted(image, 0.6, overlay, 0.4, 0)
        overlay_path = self.output_dir / "overlays" / f"{image_name}_overlay.jpg"
        cv2.imwrite(str(overlay_path), blended)
        
        # 可视化
        comparison_path = self.output_dir / "comparisons" / f"{image_name}_comparison.jpg"
        self.visualize_segmentation(image, pred_mask, gt_mask, iou, str(comparison_path))
        
        # 如果有ground truth，创建IoU可视化
        if gt_mask is not None:
            iou_vis_path = self.output_dir / "comparisons" / f"{image_name}_iou_visualization.jpg"
            self.create_iou_visualization(pred_mask, gt_mask, iou, str(iou_vis_path))
        
        result = {
            'image_name': image_name,
            'image_path': str(image_path),
            'statistics': stats,
            'iou': iou,
            'mask_path': str(mask_path),
            'overlay_path': str(overlay_path),
            'comparison_path': str(comparison_path)
        }
        
        return result
    
    def process_dataset(self, image_dir: str, 
                       label_dir: str = None,
                       sample_size: int = 10,
                       use_enhanced: bool = True):
        """
        批量处理数据集
        
        Args:
            image_dir: 图像目录
            label_dir: 标注目录
            sample_size: 采样数量
            use_enhanced: 是否使用增强
        """
        image_path = Path(image_dir)
        image_files = list(image_path.glob("*.jpg")) + list(image_path.glob("*.png"))
        
        if len(image_files) == 0:
            print(f"✗ 在 {image_dir} 中未找到图像文件")
            return
        
        # 随机采样
        import random
        if len(image_files) > sample_size:
            image_files = random.sample(image_files, sample_size)
        
        print(f"\n{'='*80}")
        print(f"汽车漆面缺陷分割系统")
        print(f"{'='*80}")
        print(f"开始处理 {len(image_files)} 张图像...\n")
        
        results = []
        iou_scores = []
        
        for idx, img_path in enumerate(image_files, 1):
            print(f"[{idx}/{len(image_files)}] 处理: {img_path.name}")
            
            try:
                # 查找对应的标注文件
                label_path = None
                if label_dir:
                    label_file = Path(label_dir) / f"{img_path.stem}.txt"
                    if label_file.exists():
                        label_path = str(label_file)
                
                # 处理图像
                result = self.process_single_image(str(img_path), label_path, use_enhanced)
                results.append(result)
                
                # 打印统计信息
                print(f"  ✓ 缺陷像素: {result['statistics']['defect_pixels']}")
                print(f"  ✓ 连通域数量: {result['statistics']['valid_components']}")
                if result['iou'] is not None:
                    iou_scores.append(result['iou'])
                    status = "✓" if result['iou'] >= 0.5 else "⚠"
                    print(f"  {status} IoU: {result['iou']:.4f} ({result['iou']*100:.2f}%)")
                print()
                
            except Exception as e:
                print(f"  ✗ 处理失败: {e}\n")
                continue
        
        # 保存结果
        results_file = self.output_dir / "segmentation_results.json"
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"✓ 结果已保存: {results_file}")
        
        # 统计报告
        print(f"\n{'='*80}")
        print("分割结果统计")
        print(f"{'='*80}")
        print(f"处理图像数量: {len(results)}")
        
        if len(iou_scores) > 0:
            avg_iou = np.mean(iou_scores)
            min_iou = np.min(iou_scores)
            max_iou = np.max(iou_scores)
            pass_rate = sum(1 for iou in iou_scores if iou >= 0.5) / len(iou_scores) * 100
            
            print(f"\nIoU指标:")
            print(f"  平均IoU: {avg_iou:.4f} ({avg_iou*100:.2f}%)")
            print(f"  最小IoU: {min_iou:.4f} ({min_iou*100:.2f}%)")
            print(f"  最大IoU: {max_iou:.4f} ({max_iou*100:.2f}%)")
            print(f"  达标率 (IoU≥50%): {pass_rate:.1f}% ({sum(1 for iou in iou_scores if iou >= 0.5)}/{len(iou_scores)})")
            
            # 可视化IoU分布
            self.plot_iou_distribution(iou_scores)
        
        print(f"{'='*80}\n")
        
        return results
    
    def plot_iou_distribution(self, iou_scores: List[float]):
        """
        绘制IoU分布图
        
        Args:
            iou_scores: IoU分数列表
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # 直方图
        axes[0].hist(iou_scores, bins=20, color='skyblue', edgecolor='black', alpha=0.7)
        axes[0].axvline(0.5, color='red', linestyle='--', linewidth=2, label='阈值 (IoU=0.5)')
        axes[0].axvline(np.mean(iou_scores), color='green', linestyle='--', linewidth=2, 
                       label=f'平均值 ({np.mean(iou_scores):.3f})')
        axes[0].set_xlabel('IoU值', fontsize=11)
        axes[0].set_ylabel('频数', fontsize=11)
        axes[0].set_title('IoU分布直方图', fontsize=13, fontweight='bold')
        axes[0].legend()
        axes[0].grid(axis='y', alpha=0.3)
        
        # 箱线图
        axes[1].boxplot(iou_scores, vert=True, patch_artist=True,
                       boxprops=dict(facecolor='lightblue', color='blue'),
                       medianprops=dict(color='red', linewidth=2),
                       whiskerprops=dict(color='blue'),
                       capprops=dict(color='blue'))
        axes[1].axhline(0.5, color='red', linestyle='--', linewidth=2, label='阈值 (IoU=0.5)')
        axes[1].set_ylabel('IoU值', fontsize=11)
        axes[1].set_title('IoU分布箱线图', fontsize=13, fontweight='bold')
        axes[1].legend()
        axes[1].grid(axis='y', alpha=0.3)
        
        plt.suptitle('缺陷分割IoU评估结果', fontsize=15, fontweight='bold')
        plt.tight_layout()
        
        save_path = self.output_dir / "iou_distribution.jpg"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ IoU分布图已保存: {save_path}")
        plt.close()


def main():
    """主函数"""
    # 创建分割器
    segmenter = DefectSegmentation(output_dir="segmentation_results")
    
    # 设置路径
    base_dir = Path(__file__).parent.parent
    image_dir = base_dir / "final year car paint defect.v1i.yolov8" / "train" / "images"
    label_dir = base_dir / "final year car paint defect.v1i.yolov8" / "train" / "labels"
    
    # 检查目录
    if not image_dir.exists():
        print(f"✗ 图像目录不存在: {image_dir}")
        return
    
    # 处理数据集
    results = segmenter.process_dataset(
        image_dir=str(image_dir),
        label_dir=str(label_dir),
        sample_size=10,
        use_enhanced=True
    )
    
    print("\n" + "="*80)
    print("✅ 缺陷分割任务完成!")
    print("="*80)
    print(f"输出目录: {segmenter.output_dir}")
    print(f"  - masks/: 二值分割掩码")
    print(f"  - overlays/: 叠加显示结果")
    print(f"  - comparisons/: 对比可视化")
    print(f"  - segmentation_results.json: 详细结果")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
