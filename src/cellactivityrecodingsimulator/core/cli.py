"""Command-line interface for the simulator."""

import argparse
import os
import logging
from pathlib import Path

from .simulator import Simulator


# Constants
TEST_DIR = Path("test")
SETTINGS_FILE = Path("settings.json")
UNITS_FILE = Path("cells.json")
PROBE_FILE = Path("probe.json")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.
    
    Returns:
        Parsed arguments
    """
    parser = argparse.ArgumentParser(
        description='Unit Activity Recording Simulator'
    )
    parser.add_argument(
        '--example-dir', '-ed',
        type=str,
        default=os.environ.get('EXAMPLE_DIR'),
        help='Path to example directory. Can also be set via EXAMPLE_DIR env var.'
    )
    parser.add_argument(
        '--conditions', '-c',
        type=str,
        default='condition*',
        help='Condition folder pattern (default: condition*)'
    )
    parser.add_argument(
        '--plot', '-p',
        action='store_true',
        default=False,
        help='Enable plot display'
    )
    parser.add_argument(
        '--test', '-t',
        action='store_true',
        default=False,
        help='Test mode'
    )
    parser.add_argument(
        '--debug', '-d',
        action='store_true',
        default=False,
        help='Debug mode'
    )
    
    args = parser.parse_args()
    
    # Check required parameters
    if not args.example_dir and not args.test:
        parser.error("--example-dir is required or set EXAMPLE_DIR environment variable")
    
    return args


def init_logging(debug: bool) -> None:
    """Initialize logging configuration.
    
    Args:
        debug: Enable debug logging
    """
    if debug:
        logging.basicConfig(
            level=logging.DEBUG,
            format='%(asctime)s [%(levelname)s] %(message)s'
        )
    else:
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s [%(levelname)s] %(message)s'
        )


def find_conditions(dir: Path, pattern: str) -> list[str]:
    """Find condition directories matching pattern.
    
    Args:
        dir: Base directory
        pattern: Pattern to match (e.g., "condition*")
        
    Returns:
        List of condition names
    """
    founds = list(dir.glob(f"{pattern}"))
    
    if not founds:
        logging.warning(f"条件ファイルが見つかりません: {dir}/{pattern}")
        return []
    
    logging.info(f"該当した条件数: {len(founds)}")
    for i, condition_name in enumerate(founds, 1):
        logging.info(f"{i}. {condition_name}")
    
    return [f.stem for f in founds]


def main(project_root: Path, args: argparse.Namespace) -> None:
    """Main function to run simulations.
    
    Args:
        project_root: Project root directory
        args: Parsed command-line arguments
    """
    try:
        init_logging(args.debug)
        
        # Determine example directory
        if args.test:
            example_dir = project_root / TEST_DIR / "example"
            if not example_dir.exists():
                logging.error(f"実験ディレクトリが見つかりません: {example_dir}")
                return
            logging.info(f"実験ディレクトリ: {example_dir}")
        else:
            example_dir = Path(args.example_dir)
            if not example_dir.exists():
                logging.error(f"実験ディレクトリが見つかりません: {example_dir}")
                return
            logging.info(f"実験ディレクトリ: {example_dir}")
        
        # Find conditions
        condition_names = find_conditions(example_dir, args.conditions)
        if not condition_names:
            logging.error("実行する条件が見つかりませんでした")
            return
        
        # Run simulations
        success_count = 0
        for i, condition_name in enumerate(condition_names, 1):
            logging.info(f"\n[{i}/{len(condition_names)}] {condition_name} を実行中...")
            condition_dir = example_dir / condition_name
            
            # Load settings - ensure file exists
            settings_path = condition_dir / SETTINGS_FILE
            if not settings_path.exists():
                logging.error(f"設定ファイルが見つかりません: {settings_path}")
                logging.error("設定ファイルが存在しないため、この条件をスキップします。")
                continue
            
            # Create simulator with explicit settings path
            try:
                simulator = Simulator(settings=settings_path, verbose=args.debug)
                # Verify settings were loaded
                if simulator.settings is None:
                    logging.error(f"設定ファイルの読み込みに失敗しました: {settings_path}")
                    continue
            except Exception as e:
                logging.error(f"設定ファイルの読み込みでエラーが発生しました: {settings_path}")
                logging.error(f"エラー詳細: {e}", exc_info=True)
                continue
            
            # Run simulation
            result = simulator.run(
                experiment_dir=condition_dir,
                units_source=condition_dir / UNITS_FILE,
                probe_source=condition_dir / PROBE_FILE,
                plot=args.plot,
            )
            
            if result is not None:
                success_count += 1
            else:
                logging.error(f"実験が失敗しました: {condition_name}")
        
        logging.info(f"\n=== 実行完了 ===")
        logging.info(f"成功: {success_count}/{len(condition_names)}")
        
    except Exception as e:
        logging.error(f"メイン処理でエラー発生: {e}", exc_info=True)


def main_entry() -> None:
    """Entry point for the installed 'cars' command. Uses current directory as project root."""
    args = parse_args()
    main(project_root=Path.cwd(), args=args)
