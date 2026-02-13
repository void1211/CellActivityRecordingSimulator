"""I/O utilities for saving and loading recording data."""

import json
import numpy as np
from pathlib import Path
import logging
from datetime import datetime
from typing import List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from ..models.unit import Unit
    from ..models.contact import Contact

from probeinterface import Probe


def save_recording_data(
    path: Path,
    units: "List[Unit]",
    contacts: "List[Contact]",
    noise_units: "Optional[List[Unit]]" = None,
    fs: Optional[float] = None,
    probe: Optional[Probe] = None,
) -> None:
    """Save recording data to files.
    
    Args:
        path: Directory path for saving
        units: List of ground truth units
        contacts: List of recording contacts
        noise_units: Optional list of background noise units
        fs: Sampling frequency
        probe: Optional probe object
    """
    logging.info(f"データ保存開始: {path}")

    # Create directory if it doesn't exist
    if not path.exists():
        logging.warning(f"保存先ディレクトリが存在しません: {path}")
        path.mkdir(parents=True, exist_ok=True)
        logging.info(f"保存先ディレクトリを作成しました: {path}")

    # Extract signals
    signal_raw = np.array([contact.get_signal("raw") for contact in contacts])
    signal_noise = np.array([contact.get_signal("noise") for contact in contacts])
    signal_filtered = np.array([contact.get_signal("filtered", fs=fs) for contact in contacts])
    signal_power_noise = np.array([contact.get_signal("power") for contact in contacts])
    signal_drift = np.array([contact.get_signal("drift") for contact in contacts])
    signal_bg_noise = np.array([contact.get_signal("background") for contact in contacts])
    signal_spike = np.array([contact.get_signal("spike") for contact in contacts])

    # Group information
    group = np.array([unit.group for unit in units], dtype=object)

    # Convert to int16
    signal_raw_int16 = signal_raw.astype(np.int16)
    signal_noise_int16 = signal_noise.astype(np.int16)
    signal_filtered_int16 = signal_filtered.astype(np.int16)
    signal_power_noise_int16 = signal_power_noise.astype(np.int16)
    signal_drift_int16 = signal_drift.astype(np.int16)
    signal_bg_noise_int16 = signal_bg_noise.astype(np.int16)
    signal_spike_int16 = signal_spike.astype(np.int16)

    # Save as .npy files
    np.save(path / "signalRaw.npy", signal_raw_int16)
    np.save(path / "signalNoise.npy", signal_noise_int16)
    np.save(path / "signalFiltered.npy", signal_filtered_int16)
    np.save(path / "signalPowerNoise.npy", signal_power_noise_int16)
    np.save(path / "signalDrift.npy", signal_drift_int16)
    np.save(path / "signalBGNoise.npy", signal_bg_noise_int16)
    np.save(path / "signalSpike.npy", signal_spike_int16)
    np.save(path / "group.npy", group)

    # Save as binary files
    try:
        with open(str(path / "signalRaw.bin"), "wb") as f:
            signal_raw_int16.reshape((1, -1), order="F").tofile(f)
        with open(str(path / "signalNoise.bin"), "wb") as f:
            signal_noise_int16.reshape((1, -1), order="F").tofile(f)
        with open(str(path / "signalFiltered.bin"), "wb") as f:
            signal_filtered_int16.reshape((1, -1), order="F").tofile(f)
        with open(str(path / "signalPowerNoise.bin"), "wb") as f:
            signal_power_noise_int16.reshape((1, -1), order="F").tofile(f)
        with open(str(path / "signalDrift.bin"), "wb") as f:
            signal_drift_int16.reshape((1, -1), order="F").tofile(f)
        with open(str(path / "signalBGNoise.bin"), "wb") as f:
            signal_bg_noise_int16.reshape((1, -1), order="F").tofile(f)
        with open(str(path / "signalSpike.bin"), "wb") as f:
            signal_spike_int16.reshape((1, -1), order="F").tofile(f)
    except PermissionError as e:
        logging.error(f"ファイルが他のプログラムで開かれています: {e}")
        logging.error("ファイルを閉じてから再実行してください")
        raise
    except OSError as e:
        logging.error(f"ファイル保存でエラーが発生しました: {e}")
        raise

    # Extract unit data
    unit_ids = []
    unit_positions = []
    spike_times = []
    spike_amps = []
    spike_temps = []
    for unit in units:
        unit_ids.append(unit.id)
        unit_positions.append([unit.x, unit.y, unit.z])
        spike_times.append(unit.spike_time_list)
        spike_amps.append(unit.spike_amp_list)
        spike_temps.append(unit.get_template().tolist())

    unit_ids = np.array(unit_ids)
    unit_positions = np.array(unit_positions)
    spike_times = np.array(spike_times, dtype=object)
    spike_amps = np.array(spike_amps, dtype=object)
    spike_temps = np.array(spike_temps, dtype=object)

    # Extract contact data
    contact_ids = []
    contact_positions = []
    for contact in contacts:
        contact_ids.append(contact.id)
        contact_positions.append([contact.x, contact.y, contact.z])

    contact_ids = np.array(contact_ids)
    contact_positions = np.array(contact_positions)

    # Save arrays
    np.save(path / "unit_ids.npy", unit_ids)
    np.save(path / "unit_positions.npy", unit_positions)
    np.save(path / "contact_ids.npy", contact_ids)
    np.save(path / "contact_positions.npy", contact_positions)
    np.save(path / "spike_times.npy", spike_times)
    np.save(path / "spike_amplitudes.npy", spike_amps)
    np.save(path / "spike_templates.npy", spike_temps)

    # Save probe data
    save_probe_data(path, contacts)

    # Save raw traces as SpikeInterface Recording
    save_si_recording(path, signal_raw_int16, contacts, fs)

    # Save condition cells as SpikeInterface Sorting (ground truth)
    save_ground_truth_sorting(path, units, fs)

    # Save noise units if available
    if noise_units is not None:
        noise_unit_ids = []
        noise_unit_positions = []
        noise_spike_times = []
        noise_spike_amps = []
        noise_spike_temps = []
        for noise_unit in noise_units:
            noise_unit_ids.append(noise_unit.id)
            noise_unit_positions.append([noise_unit.x, noise_unit.y, noise_unit.z])
            noise_spike_times.append(noise_unit.spike_time_list)
            noise_spike_amps.append(noise_unit.spike_amp_list)
            noise_spike_temps.append(noise_unit.get_template().tolist())

        noise_unit_ids = np.array(noise_unit_ids)
        noise_unit_positions = np.array(noise_unit_positions)
        noise_spike_times = np.array(noise_spike_times, dtype=object)
        noise_spike_amps = np.array(noise_spike_amps, dtype=object)
        noise_spike_temps = np.array(noise_spike_temps, dtype=object)

        np.save(path / "noise_unit_ids.npy", noise_unit_ids)
        np.save(path / "noise_unit_positions.npy", noise_unit_positions)
        np.save(path / "noise_unit_spike_times.npy", noise_spike_times)
        np.save(path / "noise_unit_spike_amplitudes.npy", noise_spike_amps)
        np.save(path / "noise_unit_spike_templates.npy", noise_spike_temps)


def save_si_recording(
    path: Path,
    signal_raw: np.ndarray,
    contacts: "List[Contact]",
    fs: float,
    folder_name: str = "recording",
) -> None:
    """Save raw traces as SpikeInterface Recording object (binary format).
    
    Args:
        path: Directory path (e.g. cars/) where the recording folder will be created
        signal_raw: Raw signal array shape (n_channels, n_samples), dtype int16 or float
        contacts: List of Contact objects for channel_ids and probe geometry
        fs: Sampling frequency in Hz
        folder_name: Name of subfolder for the recording (default: recording)
    """
    try:
        from spikeinterface.core import NumpyRecording
    except ImportError as e:
        logging.warning(f"SpikeInterface が利用できません。Recording は保存しません: {e}")
        return
    # SpikeInterface: traces_list per segment shape (num_timepoints, num_channels)
    traces = np.asarray(signal_raw, dtype=np.float32).T  # (n_samples, n_channels)
    channel_ids = [str(int(c.id)) for c in contacts]
    recording = NumpyRecording(
        traces_list=[traces],
        sampling_frequency=float(fs),
        channel_ids=channel_ids,
    )
    probe_obj = None
    try:
        from probeinterface import Probe, ProbeGroup, write_probeinterface
        probe_obj = Probe(ndim=2, si_units="um")
        positions = np.array([[c.x, c.y] for c in contacts], dtype=np.float64)
        probe_obj.set_contacts(positions=positions, shapes="circle", shape_params={"radius": 5.0})
        probe_obj.set_contact_ids(channel_ids)
        # Recording のチャンネル順 (0,1,2,...) をデバイスチャンネル番号として対応付ける
        probe_obj.set_device_channel_indices(np.arange(len(contacts), dtype=np.int64))
        recording = recording.set_probe(probe_obj)
    except Exception as e:
        logging.debug(f"Probe の設定をスキップしました: {e}")
    save_path = path / folder_name
    try:
        recording.save(folder=save_path, format="binary", overwrite=True)
    except (PermissionError, OSError) as e:
        # Windows で既存フォルダの削除が拒否されることがあるため、別名で保存
        fallback_name = f"{folder_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        save_path = path / fallback_name
        logging.warning(
            "既存の recording フォルダを上書きできませんでした (%s)。%s に保存します: %s",
            e, save_path.name, type(e).__name__,
        )
        recording.save(folder=save_path, format="binary", overwrite=False)
    # 保存先フォルダに probe.json を明示的に書き、si.load() でプローブ付きで読めるようにする
    if probe_obj is not None:
        try:
            probegroup = ProbeGroup()
            probegroup.add_probe(probe_obj)
            write_probeinterface(str(save_path / "probe.json"), probegroup)
        except Exception as e:
            logging.debug(f"probe.json の書き出しをスキップしました: {e}")
    logging.info(f"SpikeInterface Recording を保存しました: {save_path}")


def save_ground_truth_sorting(
    path: Path,
    units: "List[Unit]",
    fs: float,
    folder_name: str = "ground_truth_sorting",
) -> None:
    """Save condition cells as SpikeInterface Sorting object (ground truth).
    
    Args:
        path: Directory path (e.g. cars/) where the .npz file will be written
        units: List of ground truth (condition) units
        fs: Sampling frequency in Hz
        folder_name: Base name for the file (default: ground_truth_sorting.npz)
    """
    try:
        import spikeinterface.extractors as se
        from ..models.ground_truth import GroundTruthUnits
    except ImportError as e:
        logging.warning(f"SpikeInterface が利用できません。ground truth Sorting は保存しません: {e}")
        return
    if not units:
        logging.info("条件細胞が 0 のため ground truth Sorting は保存しません")
        return
    gt = GroundTruthUnits(units)
    sorting = gt.to_sorting(sampling_frequency=fs)
    save_path = path / f"{folder_name}.npz"
    se.NpzSortingExtractor.write_sorting(sorting, str(save_path))
    logging.info(f"Ground truth Sorting を保存しました: {save_path}")


def convert_contacts_for_kilosort(contacts: "List[Contact]") -> dict:
    """Convert contacts to Kilosort probe format.
    
    Args:
        contacts: List of Contact objects
        
    Returns:
        Dictionary with Kilosort probe format
    """
    # Create channel map
    chan_map = [int(contact.id) for contact in contacts]
    if min(chan_map) != 0:
        chan_map = [chan_map[i] - min(chan_map) for i in range(len(chan_map))]
    
    # Extract coordinates
    xc = [float(contact.x) for contact in contacts]
    yc = [float(contact.y) for contact in contacts]

    # Set kcoords (probe groups, default all 1)
    kcoords = [0] * len(contacts)

    # Set channel count
    n_chan = int(len(contacts))

    probe = {
        'chanMap': chan_map,
        'xc': xc,
        'yc': yc,
        'kcoords': kcoords,
        'n_chan': n_chan,
    }
    return probe


def save_probe_data(path: Path, contacts: "List[Contact]") -> None:
    """Save contacts in Kilosort probe format.
    
    Args:
        path: Directory path
        contacts: List of Contact objects
    """
    probe = convert_contacts_for_kilosort(contacts)
    
    try:
        with open(str(path / "KS_probe.json"), "w", encoding="utf-8") as f:
            json.dump(probe, f, indent=2)
    except PermissionError as e:
        logging.error(f"KS_probe.jsonファイルが他のプログラムで開かれています: {e}")
        logging.error("ファイルを閉じてから再実行してください")
        raise
    except OSError as e:
        logging.error(f"KS_probe.jsonファイル保存でエラーが発生しました: {e}")
        raise


def load_recording_data(path: Path) -> dict:
    """Load recording data from files.
    
    Args:
        path: Directory path containing saved data
        
    Returns:
        Dictionary with loaded data
    """
    # This is a placeholder - implement as needed
    raise NotImplementedError("load_recording_data not yet implemented")
