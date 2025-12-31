#!/usr/bin/env python3
"""
WallSignal - WiFi-Assisted Human Pose and Through-Wall Localization System

Main entry point for running the system in different modes.

Usage:
    python run.py --mode camera              # Camera only
    python run.py --mode wifi --port COM3    # WiFi only
    python run.py --mode hybrid              # Full hybrid mode
    python run.py --mode demo                # Demo with simulated data
"""

import argparse
import sys
import os

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from loguru import logger
from src.core.config import Config, load_config
from src.core.system import WallSignalSystem


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="WallSignal - WiFi-Assisted Human Pose and Through-Wall Localization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python run.py --mode camera
        Run in camera-only mode for pose estimation
    
    python run.py --mode wifi --esp32-port COM3
        Run in WiFi-only mode for through-wall sensing
    
    python run.py --mode hybrid --esp32-port COM3 --visualize
        Run full hybrid mode with visualization
    
    python run.py --mode demo
        Run demo mode with simulated data
        """
    )
    
    parser.add_argument(
        '--mode',
        type=str,
        choices=['camera', 'wifi', 'hybrid', 'demo'],
        default='camera',
        help='Operating mode (default: camera)'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='configs/default_config.yaml',
        help='Path to configuration file'
    )
    
    parser.add_argument(
        '--esp32-port',
        type=str,
        default=None,
        help='ESP32 serial port (e.g., COM3, /dev/ttyUSB0)'
    )
    
    parser.add_argument(
        '--camera-id',
        type=int,
        default=0,
        help='Camera device ID (default: 0)'
    )
    
    parser.add_argument(
        '--visualize',
        action='store_true',
        help='Enable visualization dashboard'
    )
    
    parser.add_argument(
        '--no-visualize',
        action='store_true',
        help='Disable visualization'
    )
    
    parser.add_argument(
        '--headless',
        action='store_true',
        help='Run without GUI (for servers)'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        choices=['cuda', 'cpu', 'mps'],
        default='cuda',
        help='Computation device (default: cuda)'
    )
    
    parser.add_argument(
        '--log-level',
        type=str,
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        default='INFO',
        help='Logging level'
    )
    
    return parser.parse_args()


def setup_demo_mode(system: WallSignalSystem):
    """Configure system for demo mode with simulated data."""
    from src.wifi.csi_receiver import CSISimulator
    
    # Create simulator
    simulator = CSISimulator(subcarriers=52, sample_rate=100)
    
    # Replace real CSI receiver with simulator
    system.csi_receiver = simulator
    
    logger.info("Demo mode: Using simulated CSI data")


def main():
    """Main entry point."""
    args = parse_args()
    
    # Banner
    print("""
    ██╗    ██╗ █████╗ ██╗     ██╗     ███████╗██╗ ██████╗ ███╗   ██╗ █████╗ ██╗     
    ██║    ██║██╔══██╗██║     ██║     ██╔════╝██║██╔════╝ ████╗  ██║██╔══██╗██║     
    ██║ █╗ ██║███████║██║     ██║     ███████╗██║██║  ███╗██╔██╗ ██║███████║██║     
    ██║███╗██║██╔══██║██║     ██║     ╚════██║██║██║   ██║██║╚██╗██║██╔══██║██║     
    ╚███╔███╔╝██║  ██║███████╗███████╗███████║██║╚██████╔╝██║ ╚████║██║  ██║███████╗
     ╚══╝╚══╝ ╚═╝  ╚═╝╚══════╝╚══════╝╚══════╝╚═╝ ╚═════╝ ╚═╝  ╚═══╝╚═╝  ╚═╝╚══════╝
                                                                                    
             WiFi-Assisted Human Pose and Through-Wall Localization
    """)
    
    # Load configuration
    config = load_config(args.config)
    
    # Override with command line args
    config.device = args.device
    config.log_level = args.log_level
    
    if args.camera_id is not None:
        config.camera.device_id = args.camera_id
    
    if args.esp32_port:
        config.wifi.esp32_port = args.esp32_port
    
    if args.no_visualize or args.headless:
        config.visualization.enabled = False
    elif args.visualize:
        config.visualization.enabled = True
    
    # Mode-specific configuration
    if args.mode == 'camera':
        config.wifi.enabled = False
        config.fusion.enabled = False
        logger.info("Mode: Camera Only")
        
    elif args.mode == 'wifi':
        config.camera.enabled = False
        config.fusion.enabled = False
        logger.info("Mode: WiFi Only")
        
    elif args.mode == 'hybrid':
        logger.info("Mode: Full Hybrid")
        
    elif args.mode == 'demo':
        logger.info("Mode: Demo (Simulated Data)")
    
    # Create system
    system = WallSignalSystem(config)
    
    # Initialize
    if args.mode == 'demo':
        # Enable camera for demo
        config.camera.enabled = True
        config.wifi.enabled = True
        config.fusion.enabled = True
        
        if not system.initialize('hybrid'):
            logger.error("System initialization failed")
            return 1
        
        setup_demo_mode(system)
    else:
        if not system.initialize(args.mode):
            logger.error("System initialization failed")
            return 1
    
    # Run
    logger.info("Starting WallSignal system... Press 'q' to quit.")
    
    try:
        system.run()
    except KeyboardInterrupt:
        logger.info("Shutting down...")
    finally:
        system.stop()
    
    # Print stats
    stats = system.get_stats()
    logger.info(f"Session stats: {stats}")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
