#!/usr/bin/env python3
"""
查看GLB/GLTF/OBJ等3D模型的尺寸信息
"""

import argparse
import numpy as np
from pathlib import Path

try:
    import trimesh
except ImportError:
    print("请先安装trimesh: pip install trimesh")
    exit(1)


def _compute_obj_bounds_fallback(path: Path):
    """
    当 trimesh 无法加载 OBJ（常见原因：.mtl/贴图缺失、解析器兼容性）时，
    只根据顶点 v x y z 行计算 AABB bounds。
    """
    min_v = np.array([np.inf, np.inf, np.inf], dtype=np.float64)
    max_v = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float64)
    n_verts = 0

    try:
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                # OBJ 顶点行: v x y z [w]
                if not line.startswith("v "):
                    continue
                parts = line.strip().split()
                if len(parts) < 4:
                    continue
                try:
                    v = np.array(
                        [float(parts[1]), float(parts[2]), float(parts[3])],
                        dtype=np.float64,
                    )
                except ValueError:
                    continue
                min_v = np.minimum(min_v, v)
                max_v = np.maximum(max_v, v)
                n_verts += 1
    except OSError as e:
        print(f"✗ 读取OBJ失败: {e}")
        return None, 0

    if n_verts == 0 or not np.isfinite(min_v).all() or not np.isfinite(max_v).all():
        return None, 0
    return np.stack([min_v, max_v], axis=0), n_verts


def get_model_info(file_path: str, scale: float = 1.0):
    """获取3D模型的尺寸信息"""
    path = Path(file_path)
    
    if not path.exists():
        print(f"✗ 文件不存在: {file_path}")
        return None
    
    print(f"\n{'='*60}")
    print(f"模型: {path.name}")
    print(f"路径: {path}")
    print(f"格式: {path.suffix.lower() or '(无后缀)'}")
    if scale != 1.0:
        print(f"缩放: {scale} (对边界/尺寸做线性缩放)")
    print(f"{'='*60}")
    
    # 加载模型
    bounds = None
    try:
        # process=False 可以避免某些模型被“自动修复”导致尺寸变化
        mesh = trimesh.load(str(path), process=False)
    except Exception as e:
        mesh = None
        # OBJ 常见：材质/贴图缺失导致 trimesh loader 失败，走兜底
        if path.suffix.lower() == ".obj":
            print(f"⚠️ trimesh 加载OBJ失败，尝试兜底解析顶点计算尺寸。错误: {e}")
            bounds, n_verts = _compute_obj_bounds_fallback(path)
            if bounds is None:
                print("✗ 兜底解析失败：未读取到任何有效顶点 (v x y z)")
                return None
            print(f"  OBJ顶点数量(仅v行): {n_verts}")
        else:
            print(f"✗ 加载失败: {e}")
            return None
    
    # 处理Scene（GLB可能包含多个mesh）
    if bounds is None and isinstance(mesh, trimesh.Scene):
        print(f"\n[Scene信息]")
        print(f"  包含 {len(mesh.geometry)} 个几何体")
        
        # 合并所有几何体计算总边界
        geometries = list(mesh.geometry.values())
        if not geometries:
            print("  ✗ 没有几何体")
            return None
        
        # 获取整体边界盒
        bounds = mesh.bounds  # (2, 3) - [[min_x, min_y, min_z], [max_x, max_y, max_z]]
        
        for name, geom in mesh.geometry.items():
            if hasattr(geom, 'bounds') and geom.bounds is not None:
                geom_bounds = geom.bounds
                geom_size = geom_bounds[1] - geom_bounds[0]
                print(f"\n  几何体: {name}")
                print(f"    尺寸 (X, Y, Z): {geom_size[0]:.4f} x {geom_size[1]:.4f} x {geom_size[2]:.4f} m")
    elif bounds is None and mesh is not None:
        bounds = mesh.bounds
    
    if bounds is None:
        print("✗ 无法获取边界信息")
        return None

    # 应用缩放（线性缩放 AABB）
    if scale != 1.0:
        bounds = bounds * float(scale)
    
    # 计算尺寸
    size = bounds[1] - bounds[0]  # [width_x, depth_y, height_z]
    center = (bounds[0] + bounds[1]) / 2
    
    print(f"\n[整体尺寸]")
    print(f"  边界最小点: [{bounds[0][0]:.4f}, {bounds[0][1]:.4f}, {bounds[0][2]:.4f}]")
    print(f"  边界最大点: [{bounds[1][0]:.4f}, {bounds[1][1]:.4f}, {bounds[1][2]:.4f}]")
    print(f"  中心点:     [{center[0]:.4f}, {center[1]:.4f}, {center[2]:.4f}]")
    print(f"\n  尺寸 (长x宽x高):")
    print(f"    X (长): {size[0]:.4f} m  ({size[0]*100:.2f} cm)")
    print(f"    Y (宽): {size[1]:.4f} m  ({size[1]*100:.2f} cm)")
    print(f"    Z (高): {size[2]:.4f} m  ({size[2]*100:.2f} cm)")
    
    # 如果尺寸很大或很小，可能需要缩放
    max_dim = max(size)
    if max_dim > 10:
        print(f"\n  ⚠️ 模型可能单位是毫米，建议scale: {1/1000:.4f}")
    elif max_dim > 1:
        print(f"\n  ⚠️ 模型可能单位是厘米，建议scale: {1/100:.4f}")
    elif max_dim < 0.01:
        print(f"\n  ⚠️ 模型很小，建议scale: {100:.1f}")
    
    return {
        'bounds': bounds,
        'size': size,
        'center': center
    }


def main():
    parser = argparse.ArgumentParser(description="查看3D模型尺寸")
    parser.add_argument(
        "files", 
        nargs="+",
        help="GLB/GLTF/OBJ文件路径"
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="对模型坐标做线性缩放后再输出尺寸（例如 OBJ 是毫米单位可用 0.001）",
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("🔍 3D模型尺寸查看器")
    print("=" * 60)
    
    for file_path in args.files:
        get_model_info(file_path, scale=args.scale)
    
    print(f"\n{'='*60}")
    print("完成!")


if __name__ == "__main__":
    main()
