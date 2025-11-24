from .BaseObject import BaseObject
import numpy as np
from typing import List
from .Template import BaseTemplate

class Unit(BaseObject):
    def __init__(self):

        self.id = 0
        self.group = 0

        self.spikeTimeList = []
        self.spikeAmpList = []
        self.templateObject = BaseTemplate()
        
        # 各unitの活動電位信号を管理するプロパティ
        self.signal = np.array([])

    def __str__(self):
        return f"Unit{self.id}({self.group}), [{self.x},{self.y},{self.z}]"

    def __repr__(self):
        return self.__str__()

    def set_spike_time(self, spike_time: List[int]=None, settings=None):
        """スパイク時間を設定する"""
        if spike_time is not None:
            self.spikeTimeList = spike_time
        else:
            # Settingsオブジェクトの場合は辞書に変換
            if hasattr(settings, 'to_dict'):
                settings = settings.to_dict()
            self.spikeTimeList = self._make_spike_time(settings)

    @classmethod
    def _make_spike_time(cls, settings: dict) -> List[int]:
        """スパイク時間を生成する"""
        duration = settings["baseSettings"]["duration"]
        fs = settings["baseSettings"]["fs"]
        rp = settings["spikeSettings"]["refractoryPeriod"]
        rate = settings["spikeSettings"]["rate"]
        duration_samples = int(duration * fs)

        if rp > 0:
            # 不応期ありの場合
            spike_times, current_time = [], 0.0
            
            while current_time < duration_samples:
                current_time += rp * fs / 1000 + np.random.exponential(1 / rate) * fs
                if current_time < duration_samples:
                    spike_times.append(int(current_time))
            
            return spike_times
        else:
            # 不応期なしの場合
            isi = np.ceil(np.random.exponential(1 / rate, size=10000) * fs)
            spike_times = np.cumsum(isi)
            return spike_times[spike_times < duration_samples].tolist()

    def set_amplitudes(self, amplitude: List[float]=None, settings=None):
        """スパイク振幅を設定する"""
        if amplitude is not None:
            self.spikeAmpList = amplitude
        else:
            # Settingsオブジェクトの場合は辞書に変換
            if hasattr(settings, 'to_dict'):
                settings = settings.to_dict()
            self.spikeAmpList = self._make_spike_amplitudes(settings)

    @classmethod
    def _make_spike_amplitudes(cls, settings: dict) -> List[float]:
        """スパイク振幅を生成する"""
        amp_min = settings["spikeSettings"]["amplitudeMin"]
        amp_max = settings["spikeSettings"]["amplitudeMax"]
        amp_list = np.random.uniform(amp_min, amp_max, size=len(cls.spikeTimeList)).tolist()
        return amp_list

    def get_templateObject(self) -> BaseTemplate:
        """テンプレートオブジェクトを取得する"""
        return self.templateObject

    def set_templateObject(self, template: BaseTemplate=None, settings=None):
        """テンプレートオブジェクトを設定する"""
        if template is not None:
            self.templateObject = template
        else:
            self.templateObject = BaseTemplate.generate(settings)

    def get_spike_times(self) -> List[int]:
        return self.spikeTimeList

    def get_spike_amplitudes(self) -> List[float]:
        return self.spikeAmpList

    def get_template(self) -> List[float]:
        return self.templateObject.get_template()

    def set_signal(self, signal: np.ndarray):
        """活動電位信号を設定する"""
        if isinstance(signal, list):
            signal = np.array(signal)
        self.signal = signal

    def get_signal(self) -> np.ndarray:
        """活動電位信号を取得する"""
        return np.array(self.signal)

    @classmethod
    def generate(cls, id: int, group: int, x: float, y: float, z: float) -> 'Unit':
        """設定に基づいてユニットを生成する"""
        unit = cls()
        unit.id = id
        unit.group = group
        unit.x = x
        unit.y = y
        unit.z = z
        return unit

    def generate_signal(self, settings):
        """活動電位信号を生成する
        
        このunitの発火タイミングとテンプレートを使って、
        長さduration*fsの信号を生成する
        """
        # Settingsオブジェクトの場合は辞書に変換
        if hasattr(settings, 'to_dict'):
            settings = settings.to_dict()
        
        # 信号を初期化
        duration_samples = int(settings["baseSettings"]["duration"] * settings["baseSettings"]["fs"])
        signal = np.zeros(duration_samples, dtype=np.float64)
        
        # テンプレートが空または無効な場合は空の信号を返す
        spikeTemp = self.get_templateObject().get_template()
        peak = self.templateObject.get_peak()
        if len(spikeTemp) == 0:
            self.set_signal(signal)
            return signal

        spikeTimes = self.get_spike_times()
        spikeAmpList = self.get_spike_amplitudes()
        
        # 各スパイクを信号に追加
        for spikeTime, spikeAmp in zip(spikeTimes, spikeAmpList):
            start = int(spikeTime - peak)
            end = int(start + len(spikeTemp))
            if not (0 <= start and end <= len(signal)):
                continue
            signal[start:end] += spikeAmp * spikeTemp
        
        self.set_signal(signal)


    def to_dict(self):
            return {
                "id": self.id,
                "group": self.group,
                "position": [self.x, self.y, self.z],
                "spikeTime": self.spikeTimeList,
                "amplitude": self.spikeAmpList,
                "template": self.templateObject.get_template(),
                "signal": self.signal,
            }
    @classmethod
    def from_dict(cls, data: dict) -> "Unit":
        """辞書からUnitオブジェクトを作成する"""
        from .Template import GaborTemplate
        
        # 座標の取得（positionまたは個別のx,y,z）
        if "position" in data:
            pos = data["position"]
            x, y, z = pos[0], pos[1], pos[2]
        else:
            x = data.get("x", 0)
            y = data.get("y", 0)
            z = data.get("z", 0)
        
        unit = cls.generate(
            id=data.get("id", 0),
            group=data.get("group", 0),
            x=x,
            y=y,
            z=z
        )

        # スパイク情報を設定
        unit.spikeTimeList = data.get("spikeTime", [])
        unit.spikeAmpList = data.get("amplitude", [])
        
        # テンプレートを設定
        if "template" in data and len(data["template"]) > 0:
            unit.templateObject = BaseTemplate().set_template(list(data["template"]))
        else:
            unit.templateObject = BaseTemplate().set_template(np.array([0.0]))
        
        # 信号を設定
        unit.signal = data.get("signal", np.array([]))
        
        return unit
