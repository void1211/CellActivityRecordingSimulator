"""Core simulation logic."""

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional, Union
import logging
from tqdm import tqdm

from ..models.unit import Unit
from ..models.contact import Contact
from ..models.probe import ProbeObject
from ..models.recording import Recording
from ..settings.config import Settings, load_settings
from ..generators.template import BaseTemplate
from ..generators.noise import RandomNoise, DriftNoise, PowerLineNoise
from ..generators.background import (
    BackgroundUnitsGenerator,
    _compute_background_signal_one_contact,
    _compute_background_signal_one_contact_cupy,
)
from ..utils.io import save_recording_data
from ..utils.tools import make_save_dir


class Simulator:
    """Main simulator class for cell activity recording simulation."""
    
    def __init__(
        self,
        settings: Optional[Union[Settings, dict, Path]] = None,
        verbose: bool = False,
    ) -> None:
        """Initialize simulator.
        
        Args:
            settings: Settings object, dict, or path to settings file
            verbose: Enable verbose logging
        """
        self.settings = load_settings(settings)
        if hasattr(self.settings, 'to_dict'):
            self.settings_dict = self.settings.to_dict()
        else:
            self.settings_dict = self.settings
        
        self.verbose = verbose
        self._init_logging()
    
    def _init_logging(self) -> None:
        """Initialize logging configuration."""
        if self.verbose:
            logging.basicConfig(
                level=logging.DEBUG,
                format='%(asctime)s [%(levelname)s] %(message)s'
            )
        else:
            logging.basicConfig(
                level=logging.INFO,
                format='%(asctime)s [%(levelname)s] %(message)s'
            )
    
    def run(
        self,
        experiment_dir: Path,
        units_source: Optional[Union[Path, dict, list]] = None,
        probe_source: Optional[Union[Path, ProbeObject]] = None,
        plot: bool = False,
    ) -> Optional[Recording]:
        """Run a single simulation experiment.
        
        Args:
            experiment_dir: Directory containing experiment files
            units_source: Path to units file, dict, or list of units
            probe_source: Path to probe file or ProbeObject
            plot: Enable plotting
            
        Returns:
            Recording object or None if failed
        """
        try:
            logging.info("=== 実験開始 ===")
            
            # Load units
            if units_source is None:
                units_path = experiment_dir / "cells.json"
            elif isinstance(units_source, Path):
                units_path = units_source
            else:
                units_path = None
            
            from ..models.ground_truth import GroundTruthUnits
            gt_units = GroundTruthUnits.load(
                units_path if units_path else units_source,
                settings=self.settings,
            )
            logging.info(f"セルデータ読み込み完了: {len(gt_units.units)} units")
            
            # Load probe
            if probe_source is None:
                probe_path = experiment_dir / "probe.json"
            elif isinstance(probe_source, Path):
                probe_path = probe_source
            else:
                probe_path = None
            
            probe = ProbeObject.load(probe_path if probe_path else probe_source)
            logging.info(f"サイトデータ読み込み完了: {probe.get_contacts_num()} contacts")
            
            # Initialize save directory
            save_dir = self._init_save_dir(experiment_dir)
            
            # Generate spike templates (stage 1: condition cells)
            logging.info("=== スパイク活動の生成 ===")
            self._generate_templates(gt_units.units)
            
            # Generate noise (condition units passed to avoid overlap and density bias)
            logging.info("=== ノイズ生成と記録点への適用 ===")
            bg_units = self._generate_background_noise(probe, condition_units=gt_units.units)
            
            # Generate signals
            logging.info("=== 信号生成 ===")
            self._generate_signals(gt_units.units, probe, bg_units)
            
            # Save data
            logging.info("=== データの保存 ===")
            noise_units_list = bg_units.units if bg_units else None
            save_recording_data(
                save_dir,
                gt_units.units,
                probe.contacts,
                noise_units=noise_units_list,
                fs=self.settings_dict["baseSettings"]["fs"],
            )
            logging.info("データ保存完了")
            
            # Plot if requested (lazy import to avoid loading matplotlib at GUI startup)
            if plot:
                from ..visualization.plots import plot_ground_truth_units, plot_signals
                plot_ground_truth_units(gt_units.units, with_probe=True, probe=probe)
                plot_signals(probe.contacts)
            
            logging.info("=== 実験完了 ===")
            return Recording(
                settings=self.settings,
                units=gt_units.units,
                contacts=probe.contacts,
                noise_units=noise_units_list,
            )
            
        except Exception as e:
            logging.error(f"実験でエラー発生 - {e}", exc_info=True)
            return None
    
    def _init_save_dir(self, experiment_dir: Path) -> Path:
        """Initialize save directory.
        
        Args:
            experiment_dir: Experiment directory
            
        Returns:
            Save directory path
        """
        if self.settings_dict["baseSettings"]["pathSaveDir"] is None:
            save_dir = experiment_dir / "cars"
        else:
            save_dir = Path(self.settings_dict["baseSettings"]["pathSaveDir"]) / "cars"
        
        save_dir = make_save_dir(save_dir)
        self.settings_dict["baseSettings"]["pathSaveDir"] = save_dir
        return save_dir
    
    def _generate_background_noise(
        self,
        probe: ProbeObject,
        condition_units: Optional[list] = None,
    ) -> Optional[BackgroundUnitsGenerator]:
        """Generate background noise.
        
        Args:
            probe: ProbeObject with contacts
            condition_units: Optional list of condition (ground truth) units.
                When provided, noise cells are placed avoiding overlap with these,
                so density does not pile up around condition cells.
            
        Returns:
            BackgroundUnitsGenerator or None
        """
        noise_type = self.settings_dict["noiseSettings"]["noiseType"]
        duration_samples = int(
            self.settings_dict["baseSettings"]["duration"] *
            self.settings_dict["baseSettings"]["fs"]
        )
        
        bg_units = None
        
        if noise_type == "model":
            bg_units = BackgroundUnitsGenerator.generate(
                self.settings_dict,
                probe,
                condition_units=condition_units or [],
            )
            if bg_units:
                logging.info(f"ノイズ細胞の生成が完了: {len(bg_units.units)} 細胞")
            atten_time = float(self.settings_dict["spikeSettings"]["attenTime"])
            duration_samples = int(
                self.settings_dict["baseSettings"]["duration"]
                * self.settings_dict["baseSettings"]["fs"]
            )
            units_arrays = bg_units.get_units_arrays()
            n_contacts = probe.get_contacts_num()
            try:
                import cupy as cp  # noqa: F401
                _cupy_available = True
            except ImportError:
                _cupy_available = False
            device_choice = (self.settings_dict.get("baseSettings") or {}).get("noise_compute_device", "auto")
            use_gpu = (device_choice == "gpu" and _cupy_available) or (device_choice == "auto" and _cupy_available)
            use_cpu = device_choice == "cpu" or not _cupy_available
            if device_choice == "gpu" and not _cupy_available:
                logging.warning("ノイズ計算: 設定は GPU ですが CuPy が利用できません。CPU で実行します。")
            if use_gpu:
                logging.info("ノイズ割振: GPU (CuPy) を使用します (設定: %s)", device_choice)
                args_list = [
                    (c.x, c.y, c.z, units_arrays, atten_time, duration_samples)
                    for c in probe.contacts
                ]
                for i, contact in enumerate(tqdm(
                    probe.contacts,
                    desc="ノイズ割振中 (GPU)",
                    total=n_contacts,
                    position=0,
                )):
                    signal = _compute_background_signal_one_contact_cupy(args_list[i])
                    contact.set_signal("background", signal)
            elif use_cpu:
                max_workers = min(n_contacts, (os.cpu_count() or 4))
                if max_workers <= 1:
                    logging.info("ノイズ割振: CPU (1プロセス) を使用します (設定: %s)", device_choice)
                    for contact in tqdm(
                        probe.contacts,
                        desc="ノイズ割振中",
                        total=n_contacts,
                        position=0,
                    ):
                        noise = bg_units.make_background_activity(
                            contact, atten_time, self.settings_dict
                        )
                        contact.set_signal("background", noise)
                else:
                    logging.info(
                        "ノイズ割振: CPU (マルチプロセス, %s ワーカー) を使用します (設定: %s)",
                        max_workers, device_choice
                    )
                    args_list = [
                        (c.x, c.y, c.z, units_arrays, atten_time, duration_samples)
                        for c in probe.contacts
                    ]
                    with ProcessPoolExecutor(max_workers=max_workers) as executor:
                        futures = {
                            executor.submit(_compute_background_signal_one_contact, args): i
                            for i, args in enumerate(args_list)
                        }
                        for fut in tqdm(
                            as_completed(futures),
                            desc="ノイズ割振中",
                            total=n_contacts,
                            position=0,
                        ):
                            idx = futures[fut]
                            signal = fut.result()
                            probe.contacts[idx].set_signal("background", signal)
            logging.info("ノイズの記録点への適用が完了しました")
        elif noise_type in ["normal", "gaussian"]:
            for contact in tqdm(
                probe.contacts,
                desc="ノイズ割振中",
                total=probe.get_contacts_num(),
                position=0,
            ):
                noise = RandomNoise.generate(noise_type, self.settings_dict)
                contact.set_signal("background", noise.signal)
            logging.info("ノイズの記録点への適用が完了しました")
        elif noise_type == "none":
            import numpy as np
            for contact in tqdm(
                probe.contacts,
                desc="ノイズ割振中",
                total=probe.get_contacts_num(),
                position=0,
            ):
                contact.set_signal("background", np.zeros(duration_samples))
            logging.info("ノイズの記録点への適用が完了しました")
        else:
            logging.warning(f"Unknown noise type: {noise_type}")
        
        return bg_units
    
    def _generate_templates(self, units: list[Unit]) -> None:
        """Generate spike templates for units.
        
        Args:
            units: List of Unit objects
        """
        spike_type = self.settings_dict["spikeSettings"]["spikeType"]
        
        if spike_type in ["gabor", "exponential"]:
            if self.settings_dict["templateSimilarityControlSettings"]["enable"]:
                # Generate similar templates for groups (flatten for single tqdm)
                base_by_group = {}
                ordered = [
                    u for group_id in sorted(set(unit.group for unit in units))
                    for u in units if u.group == group_id
                ]
                for unit in tqdm(ordered, desc="条件細胞の生成", total=len(ordered)):
                    g = unit.group
                    if g not in base_by_group:
                        if not self._is_valid_template(unit):
                            unit.set_template_object(settings=self.settings_dict)
                        base_by_group[g] = unit.get_template_object()
                    else:
                        new_template = base_by_group[g].generate_similar_template(
                            self.settings_dict
                        )
                        unit.set_template_object(template=new_template)
            else:
                # Generate independent templates
                for unit in tqdm(units, desc="条件細胞の生成", total=len(units)):
                    if not self._is_valid_template(unit):
                        unit.set_template_object(settings=self.settings_dict)
        elif spike_type == "template":
            logging.warning("template spike type is not fully implemented")
            # Load from file - implement as needed
        else:
            raise ValueError(f"Invalid spike type: {spike_type}")
        
        # Validate all templates
        for i, unit in enumerate(units):
            if not self._is_valid_template(unit):
                logging.error(f"ユニット{i} (ID: {unit.id})のテンプレートが無効です")
                raise ValueError(f"ユニット{i}のテンプレートが無効です")
        
        logging.info(f"全{len(units)}ユニットのテンプレートを確認 - 正常")
    
    def _is_valid_template(self, unit: Unit) -> bool:
        """Check if unit has valid template.
        
        Args:
            unit: Unit object
            
        Returns:
            True if valid
        """
        return (
            hasattr(unit, 'template_object') and
            unit.get_template_object() is not None and
            hasattr(unit.get_template_object(), 'template') and
            len(unit.get_template_object().get_template()) > 1
        )
    
    def _generate_signals(
        self,
        units: list[Unit],
        probe: ProbeObject,
        bg_units: Optional[BackgroundUnitsGenerator],
    ) -> None:
        """Generate signals for all contacts.
        
        Args:
            units: List of Unit objects
            probe: ProbeObject with contacts
            bg_units: Optional background units generator
        """
        # Generate drift and power line noise
        drift = DriftNoise.generate(self.settings_dict)
        power_line_noise = PowerLineNoise.generate(self.settings_dict)
        
        # Generate signals for each contact
        for contact in tqdm(
            probe.contacts,
            desc="チャンネル信号生成中",
            total=len(probe.contacts),
            position=2,
        ):
            # Add spikes from all units
            for unit in units:
                contact.add_spikes(unit, self.settings_dict)
            
            # Add drift and power line noise
            contact.set_signal("drift", drift.signal)
            contact.set_signal("power", power_line_noise.signal)
        logging.info("チャンネル信号の生成が完了しました")
