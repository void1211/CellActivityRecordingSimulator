from ..models.unit import Unit
from ..models.probe import ProbeObject
from ..models.contact import Contact
from ..utils.calculation import calculate_scaled_spike_amplitude, calculate_distance_two_objects

import numpy as np
import logging
from tqdm import tqdm


def _compute_background_signal_one_contact(args):
    """1チャンネル分の背景信号を計算（マルチプロセス用・トップレベルで pickle 可能）。
    args: (contact_x, contact_y, contact_z, units_arrays, atten_time, duration_samples)
    units_arrays: list of (ux, uy, uz, template, spike_times, spike_amps)
    """
    contact_x, contact_y, contact_z, units_arrays, atten_time, duration_samples = args
    contact_signal = np.zeros(duration_samples, dtype=np.float64)
    for (ux, uy, uz, template, spike_times, spike_amps) in units_arrays:
        template = np.asarray(template, dtype=np.float64)
        if len(template) == 0:
            continue
        distance = np.sqrt((contact_x - ux) ** 2 + (contact_y - uy) ** 2 + (contact_z - uz) ** 2)
        attenuation_factor = (distance / atten_time + 1) ** 2
        scaled_amps = np.asarray(spike_amps, dtype=np.float64) / attenuation_factor
        if np.min(template) < 0 and abs(np.min(template)) > abs(np.max(template)):
            peak = int(np.argmin(template))
        else:
            peak = int(np.argmax(template))
        spike_times = np.asarray(spike_times, dtype=np.float64)
        if len(spike_times) == 0:
            continue
        starts = (spike_times - peak).astype(np.int64)
        tlen = len(template)
        valid = (starts >= 0) & (starts + tlen <= duration_samples)
        starts = starts[valid]
        scaled_amps = scaled_amps[valid]
        if len(starts) == 0:
            continue
        indices = np.add.outer(starts, np.arange(tlen)).ravel()
        values = (scaled_amps[:, None] * template).ravel()
        np.add.at(contact_signal, indices, values)
    return contact_signal


def _compute_background_signal_one_contact_cupy(args):
    """CuPy で 1 チャンネル分の背景信号を計算（GPU 用）。戻り値は CPU の ndarray。"""
    try:
        import cupy as cp
    except ImportError:
        return _compute_background_signal_one_contact(args)
    contact_x, contact_y, contact_z, units_arrays, atten_time, duration_samples = args
    contact_signal = cp.zeros(duration_samples, dtype=cp.float64)
    for (ux, uy, uz, template, spike_times, spike_amps) in units_arrays:
        template = cp.asarray(template, dtype=cp.float64)
        if len(template) == 0:
            continue
        distance = float(
            np.sqrt((contact_x - ux) ** 2 + (contact_y - uy) ** 2 + (contact_z - uz) ** 2)
        )
        attenuation_factor = (distance / atten_time + 1) ** 2
        scaled_amps = cp.asarray(spike_amps, dtype=cp.float64) / attenuation_factor
        if float(cp.min(template)) < 0 and abs(float(cp.min(template))) > abs(float(cp.max(template))):
            peak = int(cp.argmin(template))
        else:
            peak = int(cp.argmax(template))
        spike_times = cp.asarray(spike_times, dtype=cp.float64)
        if len(spike_times) == 0:
            continue
        starts = (spike_times - peak).astype(cp.int64)
        tlen = len(template)
        valid = (starts >= 0) & (starts + tlen <= duration_samples)
        starts = starts[valid]
        scaled_amps = scaled_amps[valid]
        if len(starts) == 0:
            continue
        indices_cp = (starts[:, None] + cp.arange(tlen)).ravel()
        values_cp = (scaled_amps[:, None] * template).ravel()
        cp.add.at(contact_signal, indices_cp, values_cp)
    return cp.asnumpy(contact_signal)


class BackgroundUnitsGenerator:
    """Generator for background noise units."""
    
    def __init__(self):
        self.units = []

    def __str__(self):
        return f"BackgroundUnitsGenerator - {len(self.units)} units"

    def __repr__(self):
        return self.__str__()

    @classmethod
    def generate(cls, settings, probe: ProbeObject, condition_units=None) -> "BackgroundUnitsGenerator":
        """3次元空間上に背景活動を生成する細胞を配置する。
        
        条件細胞（condition_units）が渡された場合、ノイズ細胞は条件細胞との
        細胞体重なりを避けて配置され、条件細胞周辺だけ密度が高くなることを防ぐ。
        """
        # Settingsオブジェクトの場合は辞書に変換
        if hasattr(settings, 'to_dict'):
            settings = settings.to_dict()
        
        condition_units = condition_units or []
        bg_units = cls()
        modelSettings = settings["noiseSettings"]["model"]
        contacts = probe.contacts
        margin = modelSettings.get("margin") or 0
        use_manual_range = modelSettings.get("use_manual_range", False)
        # 記録サイトの範囲を計算（手動範囲で上書きしない軸はプローブ＋マージンを使用）
        contact_x_coords = [contact.x for contact in contacts]
        contact_y_coords = [contact.y for contact in contacts]
        contact_z_coords = [contact.z for contact in contacts]
        probe_min_x, probe_max_x = min(contact_x_coords), max(contact_x_coords)
        probe_min_y, probe_max_y = min(contact_y_coords), max(contact_y_coords)
        probe_min_z, probe_max_z = min(contact_z_coords), max(contact_z_coords)
        auto_min_x = probe_min_x - margin
        auto_max_x = probe_max_x + margin
        auto_min_y = probe_min_y - margin
        auto_max_y = probe_max_y + margin
        auto_min_z = probe_min_z - margin
        auto_max_z = probe_max_z + margin
        if use_manual_range:
            min_x = modelSettings["range_x_min"] if modelSettings.get("range_x_min") is not None else auto_min_x
            max_x = modelSettings["range_x_max"] if modelSettings.get("range_x_max") is not None else auto_max_x
            min_y = modelSettings["range_y_min"] if modelSettings.get("range_y_min") is not None else auto_min_y
            max_y = modelSettings["range_y_max"] if modelSettings.get("range_y_max") is not None else auto_max_y
            min_z = modelSettings["range_z_min"] if modelSettings.get("range_z_min") is not None else auto_min_z
            max_z = modelSettings["range_z_max"] if modelSettings.get("range_z_max") is not None else auto_max_z
        else:
            min_x, max_x = auto_min_x, auto_max_x
            min_y, max_y = auto_min_y, auto_max_y
            min_z, max_z = auto_min_z, auto_max_z
        
        volume_x = max_x - min_x
        volume_y = max_y - min_y
        volume_z = max_z - min_z
        
        # 体積をmm³に変換（μm³ → mm³）
        volume_mm3 = (volume_x * volume_y * volume_z) / (1000**3)
        
        # 細胞数を計算（密度 × 体積）
        unit_count = int(modelSettings["density"] * volume_mm3)
        
        # 細胞体の半径（重なり防止: 中心間距離が 2*radius 以上になるよう制限）
        cell_settings = settings.get("cellSettings", {}) or {}
        cell_body_radius_um = float(cell_settings.get("cell_body_radius_um", 7.5))
        min_distance = 2.0 * cell_body_radius_um
        
        # 細胞をランダムに配置（既存細胞との重なりなし）
        bg_units_list = []
        attempts = 0
        max_attempts = 1000  # 無限ループ防止
        
        logging.info(
            f"=== ノイズ細胞生成 (細胞体間最小距離: {min_distance:.1f} μm, "
            f"条件細胞との重なり回避: {len(condition_units)} ユニット) ==="
        )
        for i in tqdm(range(unit_count), desc="背景活動細胞生成中", total=unit_count):
            attempts = 0
            while attempts < max_attempts:
                attempts += 1
                
                # ランダムな位置を生成（範囲は上で決定済み）
                x = np.random.uniform(min_x, max_x)
                y = np.random.uniform(min_y, max_y)
                z = np.random.uniform(min_z, max_z)
                
                # 禁止エリア外にあるかチェック（記録サイトの周囲inviolableAreaの距離内は禁止）
                is_in_violable_area = False
                for contact in contacts:
                    distance = np.sqrt((x - contact.x)**2 + (y - contact.y)**2 + (z - contact.z)**2)
                    if distance <= modelSettings["inviolableArea"]:
                        is_in_violable_area = True
                        break
                if is_in_violable_area:
                    continue
                
                # 条件細胞との細胞体重なりチェック（条件細胞周辺の密度偏りを防ぐ）
                overlap = False
                for cu in condition_units:
                    d = np.sqrt((x - cu.x)**2 + (y - cu.y)**2 + (z - cu.z)**2)
                    if d < min_distance:
                        overlap = True
                        break
                if overlap:
                    continue
                
                # 既に配置したノイズ細胞との細胞体重なりチェック（中心間距離 >= 2*radius）
                for existing in bg_units_list:
                    d = np.sqrt((x - existing.x)**2 + (y - existing.y)**2 + (z - existing.z)**2)
                    if d < min_distance:
                        overlap = True
                        break
                if not overlap:
                    break
            
            if attempts >= max_attempts:
                logging.warning(f"細胞 {i} の配置に失敗しました。最大試行回数に達しました。")
                continue
            
            # 細胞を生成
            unit = Unit.create(
                unit_id=i,
                group=0,
                x=x,
                y=y,
                z=z,
            )
            unit.set_template_object(settings=settings)
            unit.set_spike_times(settings=settings)
            unit.set_amplitudes(settings=settings)
            bg_units_list.append(unit)

        bg_units.units = bg_units_list
        return bg_units

    def get_units_arrays(self):
        """マルチプロセス用に各ユニットの (x, y, z, template, spike_times, spike_amps) を返す。"""
        out = []
        for u in self.units:
            tpl = u.get_template()
            out.append((
                float(u.x), float(u.y), float(u.z),
                np.asarray(tpl, dtype=np.float64) if len(tpl) else np.array([], dtype=np.float64),
                np.asarray(u.spike_time_list, dtype=np.float64),
                np.asarray(u.spike_amp_list, dtype=np.float64),
            ))
        return out

    def make_background_activity(self, contact: Contact, attenTime: float, settings) -> np.ndarray:
        """ノイズ細胞の活動を記録サイトの信号に追加する（内側ループは np.add.at でベクトル化）。"""
        if hasattr(settings, 'to_dict'):
            settings = settings.to_dict()
        duration_samples = int(settings["baseSettings"]["duration"] * settings["baseSettings"]["fs"])
        contact_signal = np.zeros(duration_samples, dtype=np.float64)
        template_len_max = 0

        for unit in self.units:
            distance = calculate_distance_two_objects(unit, contact)
            scaled_amps = calculate_scaled_spike_amplitude(
                unit.spike_amp_list, distance, attenTime
            )
            template = np.asarray(unit.get_template(), dtype=np.float64)
            if len(template) == 0:
                continue
            if np.min(template) < 0 and abs(np.min(template)) > abs(np.max(template)):
                peak = int(np.argmin(template))
            else:
                peak = int(np.argmax(template))
            spike_times = np.asarray(unit.spike_time_list, dtype=np.float64)
            scaled_amps_arr = np.asarray(scaled_amps, dtype=np.float64)
            if len(spike_times) == 0:
                continue
            starts = (spike_times - peak).astype(np.int64)
            tlen = len(template)
            valid = (starts >= 0) & (starts + tlen <= duration_samples)
            starts = starts[valid]
            scaled_amps_arr = scaled_amps_arr[valid]
            if len(starts) == 0:
                continue
            indices = np.add.outer(starts, np.arange(tlen)).ravel()
            values = (scaled_amps_arr[:, None] * template).ravel()
            np.add.at(contact_signal, indices, values)

        return contact_signal

    def to_dict(self):
        return {
            "units": [unit.to_dict() for unit in self.units]
        }

    @classmethod
    def from_dict(cls, data: dict):
        units = [Unit.from_dict(unit) for unit in data["units"]]
        bg_units = cls()
        bg_units.units = units
        return bg_units
