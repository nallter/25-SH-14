import argparse
import json
import os
import sys
from typing import Optional
from simulation.scenarios import (
    create_basic_scenario,
    create_boundary_priority_scenario,
    create_collision_avoidance_scenario,
    create_moving_targets_scenario,
)
from simulation.framework import Simulation

def _default_base_dir() -> str:
    """获取运行目录（支持 PyInstaller 冻结后的可执行文件）。"""
    if getattr(sys, 'frozen', False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


def _load_config(explicit_path: Optional[str] = None) -> dict:
    """按优先级加载配置：
    1) 显式 --config 路径
    2) 运行目录下 config.json（可执行文件旁）
    3) 当前工作目录下 config.json
    若均不存在则返回空字典。
    """
    candidates = []
    if explicit_path:
        candidates.append(explicit_path)
    base_dir = _default_base_dir()
    candidates.append(os.path.join(base_dir, 'config.json'))
    candidates.append(os.path.join(os.getcwd(), 'config.json'))
    for p in candidates:
        try:
            if p and os.path.isfile(p):
                with open(p, 'r', encoding='utf-8') as f:
                    return json.load(f)
        except Exception:
            # 配置损坏或格式错误时回退到空配置
            return {}
    return {}


def main():
    # 预解析 --config，以便用配置作为默认值
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument('--config', type=str, help='配置文件路径（JSON）')
    pre_args, _ = pre_parser.parse_known_args()
    cfg = _load_config(pre_args.config)

    parser = argparse.ArgumentParser(description='无人机艇协同搜索算法仿真', parents=[pre_parser])
    parser.add_argument('--scenario', type=str,
                        choices=['basic', 'boundary', 'collision', 'moving'],
                        help='选择测试场景 (basic, boundary, collision, moving)')
    parser.add_argument('--duration', type=int, help='仿真时长(秒)')
    parser.add_argument('--fps', type=int, help='帧率(每秒更新次数)')
    parser.add_argument('--visualize', action='store_true',
                        help='启用可视化')
    parser.add_argument('--enable-typical', action='store_true',
                        help='启用典型场景：5x5海里、2小时、8个目标、同一时刻不超过2个进入')

    # 将配置注入为默认值
    parser.set_defaults(
        scenario=cfg.get('scenario', 'basic'),
        duration=cfg.get('duration', 600),
        fps=cfg.get('fps', 2),
        visualize=bool(cfg.get('visualize', False)),
        enable_typical=bool(cfg.get('enable_typical', False)),
    )

    args = parser.parse_args()

    # 根据选择的场景创建MPC控制器
    if args.scenario == 'basic':
        mpc = create_basic_scenario()
    elif args.scenario == 'boundary':
        mpc = create_boundary_priority_scenario()
    elif args.scenario == 'collision':
        mpc = create_collision_avoidance_scenario()
    elif args.scenario == 'moving':
        mpc = create_moving_targets_scenario()
    
    # 典型场景配置：2小时=7200秒
    spawn_cfg = None
    duration = args.duration
    if args.enable_typical:
        duration = 7200
        spawn_cfg = {
            'enable': True,
            'total_targets': 8,
            'max_spawn_per_step': 2,
            'spawn_interval_seconds': 900  # 每15分钟尝试生成（总计8个，均匀分布）
        }
    else:
        # 使用配置文件中的 spawn_config（若提供）
        sc = cfg.get('spawn_config')
        if isinstance(sc, dict):
            spawn_cfg = sc
    
    # 创建并运行仿真
    sim = Simulation(mpc, duration=duration, fps=args.fps, spawn_config=spawn_cfg)
    sim.run(visualize=args.visualize)

if __name__ == "__main__":
    main()