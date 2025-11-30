import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import os
from typing import Dict, List, Tuple
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class ImageEnhancer:
    """汽车漆面图像增强类"""
    
    def __init__(self, output_dir: str = "enhanced_images"):
        """
        初始化图像增强器
        
        Args:
            output_dir: 输出目录
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # 创建子目录
        self.results_dir = Path("results")
        self.results_dir.mkdir(exist_ok=True)
        
        # 加载BRISQUE模型
        self.brisque_model = None
        self.load_brisque_model()
        
    def load_brisque_model(self):
        """加载BRISQUE模型"""
        # OpenCV的quality模块在opencv-contrib-python中
        # 如果不可用，我们将使用自定义的质量评估方法
        print("⚠ 使用自定义图像质量评估方法 (OpenCV quality模块需要opencv-contrib-python)")
        self.brisque_model = None
    
    def histogram_equalization(self, image: np.ndarray) -> np.ndarray:
        """
        直方图均衡化增强
        
        Args:
            image: 输入图像
            
        Returns:
            增强后的图像
        """
        if len(image.shape) == 3:
            # 转换到YUV色彩空间,只对亮度通道进行均衡化
            yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YUV)
            yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
            enhanced = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)
        else:
            enhanced = cv2.equalizeHist(image)
        return enhanced
    
    def clahe_enhancement(self, image: np.ndarray, clip_limit: float = 2.0, 
                         tile_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
        """
        CLAHE (对比度受限自适应直方图均衡化) 增强
        
        Args:
            image: 输入图像
            clip_limit: 对比度限制阈值
            tile_size: 网格大小
            
        Returns:
            增强后的图像
        """
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
        
        if len(image.shape) == 3:
            # 转换到LAB色彩空间,只对亮度通道进行CLAHE
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        else:
            enhanced = clahe.apply(image)
        return enhanced
    
    def contrast_stretching(self, image: np.ndarray, 
                           percentile_low: float = 2, 
                           percentile_high: float = 98) -> np.ndarray:
        """
        对比度拉伸增强
        
        Args:
            image: 输入图像
            percentile_low: 低百分位数
            percentile_high: 高百分位数
            
        Returns:
            增强后的图像
        """
        enhanced = image.copy()
        
        if len(image.shape) == 3:
            for i in range(3):
                channel = image[:, :, i]
                p_low = np.percentile(channel, percentile_low)
                p_high = np.percentile(channel, percentile_high)
                enhanced[:, :, i] = np.clip((channel - p_low) * 255.0 / (p_high - p_low), 0, 255)
        else:
            p_low = np.percentile(image, percentile_low)
            p_high = np.percentile(image, percentile_high)
            enhanced = np.clip((image - p_low) * 255.0 / (p_high - p_low), 0, 255)
        
        return enhanced.astype(np.uint8)
    
    def adaptive_gamma_correction(self, image: np.ndarray, gamma: float = 1.2) -> np.ndarray:
        """
        自适应Gamma校正
        
        Args:
            image: 输入图像
            gamma: Gamma值
            
        Returns:
            增强后的图像
        """
        # 计算自适应gamma值
        mean_luminance = np.mean(image)
        adaptive_gamma = gamma * (128 / (mean_luminance + 1e-6))
        adaptive_gamma = np.clip(adaptive_gamma, 0.5, 2.5)
        
        # 归一化
        normalized = image / 255.0
        # Gamma校正
        corrected = np.power(normalized, adaptive_gamma)
        # 反归一化
        enhanced = (corrected * 255).astype(np.uint8)
        
        return enhanced
    
    def unsharp_masking(self, image: np.ndarray, sigma: float = 1.5, 
                       strength: float = 1.5) -> np.ndarray:
        """
        USM锐化增强
        
        Args:
            image: 输入图像
            sigma: 高斯模糊的标准差
            strength: 锐化强度
            
        Returns:
            增强后的图像
        """
        # 高斯模糊
        blurred = cv2.GaussianBlur(image, (0, 0), sigma)
        # 锐化
        enhanced = cv2.addWeighted(image, 1 + strength, blurred, -strength, 0)
        return enhanced
    
    def multi_scale_retinex(self, image: np.ndarray, 
                           sigmas: List[float] = [15, 80, 250]) -> np.ndarray:
        """
        多尺度Retinex增强 (MSR)
        
        Args:
            image: 输入图像
            sigmas: 多个尺度的sigma值
            
        Returns:
            增强后的图像
        """
        image_float = image.astype(np.float64) + 1.0
        retinex = np.zeros_like(image_float)
        
        for sigma in sigmas:
            blurred = cv2.GaussianBlur(image.astype(np.float64), (0, 0), sigma)
            retinex += np.log10(image_float) - np.log10(blurred + 1.0)
        
        retinex = retinex / len(sigmas)
        
        # 归一化到0-255
        retinex = (retinex - retinex.min()) / (retinex.max() - retinex.min() + 1e-6)
        enhanced = (retinex * 255).astype(np.uint8)
        
        return enhanced
    
    def combined_enhancement(self, image: np.ndarray) -> np.ndarray:
        """
        组合增强方法 (CLAHE + 对比度拉伸 + 轻微锐化)
        
        Args:
            image: 输入图像
            
        Returns:
            增强后的图像
        """
        # Step 1: CLAHE增强
        enhanced = self.clahe_enhancement(image, clip_limit=2.5, tile_size=(8, 8))
        
        # Step 2: 对比度拉伸
        enhanced = self.contrast_stretching(enhanced, percentile_low=1, percentile_high=99)
        
        # Step 3: 轻微锐化
        enhanced = self.unsharp_masking(enhanced, sigma=1.0, strength=0.8)
        
        return enhanced
    
    def calculate_brisque(self, image: np.ndarray) -> float:
        """
        计算BRISQUE分数 (分数越低,质量越好)
        使用简化的质量评估方法
        
        Args:
            image: 输入图像
            
        Returns:
            BRISQUE分数
        """
        return self.simple_quality_score(image)
    
    def calculate_niqe(self, image: np.ndarray) -> float:
        """
        计算NIQE分数 (分数越低,质量越好)
        使用简化的质量评估方法
        
        Args:
            image: 输入图像
            
        Returns:
            NIQE分数
        """
        return self.simple_quality_score(image)
    
    def simple_quality_score(self, image: np.ndarray) -> float:
        """
        简化的图像质量评分 (基于对比度、清晰度等)
        
        Args:
            image: 输入图像
            
        Returns:
            质量分数 (0-100, 越高越好)
        """
        # 转换为灰度图
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # 计算对比度 (标准差)
        contrast = np.std(gray)
        
        # 计算清晰度 (拉普拉斯方差)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        sharpness = np.var(laplacian)
        
        # 计算熵 (信息量)
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        hist = hist / hist.sum()
        hist = hist[hist > 0]
        entropy = -np.sum(hist * np.log2(hist))
        
        # 综合评分 (归一化)
        contrast_score = min(contrast / 80 * 40, 40)  # 最高40分
        sharpness_score = min(sharpness / 1000 * 40, 40)  # 最高40分
        entropy_score = min(entropy / 8 * 20, 20)  # 最高20分
        
        total_score = contrast_score + sharpness_score + entropy_score
        
        return 100 - total_score  # 转换为越低越好的分数
    
    def calculate_quality_metrics(self, image: np.ndarray) -> Dict:
        """
        计算全面的图像质量指标
        
        Args:
            image: 输入图像
            
        Returns:
            质量指标字典
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # 对比度
        contrast = np.std(gray)
        
        # 清晰度 (拉普拉斯方差)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        sharpness = np.var(laplacian)
        
        # 熵
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        hist = hist / hist.sum()
        hist = hist[hist > 0]
        entropy = -np.sum(hist * np.log2(hist))
        
        # 平均亮度
        brightness = np.mean(gray)
        
        # SNR (信噪比估计)
        signal = np.mean(gray)
        noise = np.std(gray)
        snr = signal / (noise + 1e-6)
        
        # BRISQUE和NIQE
        brisque_score = self.calculate_brisque(image)
        niqe_score = self.calculate_niqe(image)
        
        return {
            'contrast': float(contrast),
            'sharpness': float(sharpness),
            'entropy': float(entropy),
            'brightness': float(brightness),
            'snr': float(snr),
            'brisque': float(brisque_score),
            'niqe': float(niqe_score)
        }
    
    def enhance_image(self, image_path: str, methods: List[str] = None) -> Dict:
        """
        对单张图像应用多种增强方法
        
        Args:
            image_path: 图像路径
            methods: 要使用的增强方法列表
            
        Returns:
            包含增强结果和评估指标的字典
        """
        if methods is None:
            methods = ['original', 'histogram_eq', 'clahe', 'contrast_stretch', 
                      'gamma_correction', 'unsharp_mask', 'msr', 'combined']
        
        # 读取图像 - 使用cv2.imdecode解决中文路径问题
        try:
            with open(image_path, 'rb') as f:
                image_data = np.frombuffer(f.read(), np.uint8)
            image = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"无法解码图像: {image_path}")
        except Exception as e:
            raise ValueError(f"无法读取图像: {image_path}, 错误: {e}")
        
        results = {}
        
        # 原始图像
        if 'original' in methods:
            results['original'] = {
                'image': image.copy(),
                'metrics': self.calculate_quality_metrics(image)
            }
        
        # 直方图均衡化
        if 'histogram_eq' in methods:
            enhanced = self.histogram_equalization(image)
            results['histogram_eq'] = {
                'image': enhanced,
                'metrics': self.calculate_quality_metrics(enhanced)
            }
        
        # CLAHE
        if 'clahe' in methods:
            enhanced = self.clahe_enhancement(image)
            results['clahe'] = {
                'image': enhanced,
                'metrics': self.calculate_quality_metrics(enhanced)
            }
        
        # 对比度拉伸
        if 'contrast_stretch' in methods:
            enhanced = self.contrast_stretching(image)
            results['contrast_stretch'] = {
                'image': enhanced,
                'metrics': self.calculate_quality_metrics(enhanced)
            }
        
        # Gamma校正
        if 'gamma_correction' in methods:
            enhanced = self.adaptive_gamma_correction(image)
            results['gamma_correction'] = {
                'image': enhanced,
                'metrics': self.calculate_quality_metrics(enhanced)
            }
        
        # USM锐化
        if 'unsharp_mask' in methods:
            enhanced = self.unsharp_masking(image)
            results['unsharp_mask'] = {
                'image': enhanced,
                'metrics': self.calculate_quality_metrics(enhanced)
            }
        
        # 多尺度Retinex
        if 'msr' in methods:
            # MSR对彩色图像按通道处理
            if len(image.shape) == 3:
                enhanced = np.zeros_like(image)
                for i in range(3):
                    enhanced[:, :, i] = self.multi_scale_retinex(image[:, :, i])
            else:
                enhanced = self.multi_scale_retinex(image)
            results['msr'] = {
                'image': enhanced,
                'metrics': self.calculate_quality_metrics(enhanced)
            }
        
        # 组合增强
        if 'combined' in methods:
            enhanced = self.combined_enhancement(image)
            results['combined'] = {
                'image': enhanced,
                'metrics': self.calculate_quality_metrics(enhanced)
            }
        
        return results
    
    def visualize_results(self, results: Dict, save_path: str = None):
        """
        可视化增强结果
        
        Args:
            results: 增强结果字典
            save_path: 保存路径
        """
        n_methods = len(results)
        fig, axes = plt.subplots(2, (n_methods + 1) // 2, figsize=(20, 10))
        axes = axes.flatten()
        
        method_names = {
            'original': '原始图像',
            'histogram_eq': '直方图均衡化',
            'clahe': 'CLAHE',
            'contrast_stretch': '对比度拉伸',
            'gamma_correction': 'Gamma校正',
            'unsharp_mask': 'USM锐化',
            'msr': '多尺度Retinex',
            'combined': '组合增强'
        }
        
        for idx, (method, data) in enumerate(results.items()):
            if idx >= len(axes):
                break
            
            image = data['image']
            metrics = data['metrics']
            
            # 转换BGR到RGB用于显示
            if len(image.shape) == 3:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                image_rgb = image
            
            axes[idx].imshow(image_rgb, cmap='gray' if len(image.shape) == 2 else None)
            axes[idx].set_title(f"{method_names.get(method, method)}\n"
                               f"BRISQUE: {metrics['brisque']:.2f} | "
                               f"对比度: {metrics['contrast']:.1f}\n"
                               f"清晰度: {metrics['sharpness']:.1f} | "
                               f"熵: {metrics['entropy']:.2f}",
                               fontsize=10)
            axes[idx].axis('off')
        
        # 隐藏多余的子图
        for idx in range(len(results), len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ 可视化结果已保存: {save_path}")
        
        plt.close()
    
    def save_enhanced_images(self, results: Dict, image_name: str):
        """
        保存增强后的图像
        
        Args:
            results: 增强结果字典
            image_name: 原始图像名称
        """
        base_name = Path(image_name).stem
        
        for method, data in results.items():
            if method != 'original':
                save_path = self.output_dir / f"{base_name}_{method}.jpg"
                cv2.imwrite(str(save_path), data['image'])
        
        print(f"✓ 增强图像已保存到: {self.output_dir}")
    
    def process_dataset(self, image_dir: str, sample_size: int = 10):
        """
        批量处理数据集图像
        
        Args:
            image_dir: 图像目录
            sample_size: 采样数量
        """
        image_dir = Path(image_dir)
        image_files = list(image_dir.glob("*.jpg")) + list(image_dir.glob("*.png"))
        
        if len(image_files) == 0:
            print(f"在 {image_dir} 中未找到图像文件")
            return
        
        # 随机采样
        import random
        if len(image_files) > sample_size:
            image_files = random.sample(image_files, sample_size)
        
        print(f"\n开始处理 {len(image_files)} 张图像...")
        
        all_metrics = {method: [] for method in ['original', 'histogram_eq', 'clahe', 
                                                   'contrast_stretch', 'gamma_correction',
                                                   'unsharp_mask', 'msr', 'combined']}
        
        for idx, image_path in enumerate(image_files, 1):
            print(f"\n[{idx}/{len(image_files)}] 处理: {image_path.name}")
            
            try:
                # 增强图像
                results = self.enhance_image(str(image_path))
                
                # 收集指标
                for method, data in results.items():
                    all_metrics[method].append(data['metrics'])
                
                # 可视化并保存
                vis_path = self.results_dir / f"{image_path.stem}_comparison.jpg"
                self.visualize_results(results, str(vis_path))
                
                # 保存增强后的图像
                self.save_enhanced_images(results, image_path.name)
                
            except Exception as e:
                print(f"✗ 处理失败: {e}")
                continue
        
        # 计算平均指标
        print("\n" + "="*80)
        print("平均质量指标统计:")
        print("="*80)
        
        summary = {}
        for method, metrics_list in all_metrics.items():
            if len(metrics_list) > 0:
                avg_metrics = {}
                for key in metrics_list[0].keys():
                    values = [m[key] for m in metrics_list]
                    avg_metrics[key] = {
                        'mean': float(np.mean(values)),
                        'std': float(np.std(values)),
                        'min': float(np.min(values)),
                        'max': float(np.max(values))
                    }
                summary[method] = avg_metrics
        
        # 保存统计结果
        summary_path = self.results_dir / "quality_metrics_summary.json"
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"\n✓ 统计结果已保存: {summary_path}")
        
        # 打印摘要表格
        self.print_summary_table(summary)
        
        return summary
    
    def print_summary_table(self, summary: Dict):
        """
        打印摘要表格
        
        Args:
            summary: 统计摘要
        """
        method_names = {
            'original': '原始图像',
            'histogram_eq': '直方图均衡化',
            'clahe': 'CLAHE',
            'contrast_stretch': '对比度拉伸',
            'gamma_correction': 'Gamma校正',
            'unsharp_mask': 'USM锐化',
            'msr': '多尺度Retinex',
            'combined': '组合增强'
        }
        
        print("\n" + "="*120)
        print(f"{'方法':<15} {'BRISQUE↓':<12} {'NIQE↓':<12} {'对比度↑':<12} {'清晰度↑':<12} {'熵↑':<12} {'SNR↑':<12}")
        print("="*120)
        
        for method, metrics in summary.items():
            name = method_names.get(method, method)
            print(f"{name:<15} "
                  f"{metrics['brisque']['mean']:>6.2f}±{metrics['brisque']['std']:<4.2f} "
                  f"{metrics['niqe']['mean']:>6.2f}±{metrics['niqe']['std']:<4.2f} "
                  f"{metrics['contrast']['mean']:>6.2f}±{metrics['contrast']['std']:<4.2f} "
                  f"{metrics['sharpness']['mean']:>6.1f}±{metrics['sharpness']['std']:<4.1f} "
                  f"{metrics['entropy']['mean']:>6.2f}±{metrics['entropy']['std']:<4.2f} "
                  f"{metrics['snr']['mean']:>6.2f}±{metrics['snr']['std']:<4.2f}")
        
        print("="*120)
        print("注: ↓表示越低越好, ↑表示越高越好")


def main():
    """主函数"""
    print("="*80)
    print("汽车漆面图像增强系统")
    print("="*80)
    
    # 创建增强器
    enhancer = ImageEnhancer(output_dir="enhanced_images")
    
    # 设置图像目录 (使用绝对路径)
    base_dir = Path(__file__).parent.parent
    image_dir = base_dir / "final year car paint defect.v1i.yolov8" / "train" / "images"
    
    # 检查目录是否存在
    if not image_dir.exists():
        print(f"\n✗ 图像目录不存在: {image_dir}")
        print("请确保数据集已解压到正确位置")
        return
    
    # 处理数据集 (采样10张图像)
    summary = enhancer.process_dataset(str(image_dir), sample_size=10)
    
    print("\n" + "="*80)
    print("处理完成!")
    print("="*80)
    print(f"✓ 增强图像保存在: {enhancer.output_dir}")
    print(f"✓ 对比可视化保存在: {enhancer.results_dir}")
    print(f"✓ 统计报告保存在: {enhancer.results_dir / 'quality_metrics_summary.json'}")
    
    # 分析最佳方法
    if summary:
        print("\n" + "="*80)
        print("最佳增强方法推荐:")
        print("="*80)
        
        # 基于BRISQUE分数 (越低越好)
        brisque_scores = {method: metrics['brisque']['mean'] 
                         for method, metrics in summary.items() if method != 'original'}
        best_brisque = min(brisque_scores.items(), key=lambda x: x[1])
        print(f"✓ BRISQUE最优: {best_brisque[0]} (分数: {best_brisque[1]:.2f})")
        
        # 基于对比度 (越高越好)
        contrast_scores = {method: metrics['contrast']['mean'] 
                          for method, metrics in summary.items() if method != 'original'}
        best_contrast = max(contrast_scores.items(), key=lambda x: x[1])
        print(f"✓ 对比度最优: {best_contrast[0]} (对比度: {best_contrast[1]:.2f})")
        
        # 基于清晰度 (越高越好)
        sharpness_scores = {method: metrics['sharpness']['mean'] 
                           for method, metrics in summary.items() if method != 'original'}
        best_sharpness = max(sharpness_scores.items(), key=lambda x: x[1])
        print(f"✓ 清晰度最优: {best_sharpness[0]} (清晰度: {best_sharpness[1]:.1f})")


if __name__ == "__main__":
    main()
