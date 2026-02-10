from pathlib import Path
from typing import Union, Optional
from .base import BaseSettings
import random
import numpy as np
import json
import logging


def safe_get(data: Optional[dict], key: str, default: any = None) -> any:
    """Safely get value from dictionary."""
    if data is None:
        return default
    value = data.get(key, default)
    if value is None:
        return default
    return value


# Settings class moved to config.py - keeping sections only
class CellSettings(BaseSettings):
    """細胞体の設定（ランダム配置時の重なり防止に使用）。"""
    def __init__(self, data: Optional[dict]):
        super().__init__(data or {})
        self.cell_body_radius_um = safe_get(data, "cell_body_radius_um", 7.5)

    def validate(self) -> list[str]:
        errors = []
        if self.cell_body_radius_um is None or self.cell_body_radius_um <= 0:
            errors.append("cell_body_radius_um must be positive.")
        return errors

    @classmethod
    def from_dict(cls, data: dict) -> "CellSettings":
        return cls(data)

    def to_dict(self) -> dict:
        return {"cell_body_radius_um": self.cell_body_radius_um}


class RootSettings(BaseSettings):
    """noise_compute_device: "auto" | "cpu" | "gpu" — ノイズ割振の計算を CPU/GPU のどちらで行うか。"""

    def __init__(self, data: dict):
        super().__init__(data)
        self.name = safe_get(data, "name")
        self.pathSaveDir = safe_get(data, "pathSaveDir")
        self.fs = safe_get(data, "fs")
        self.duration = safe_get(data, "duration")
        self.random_seed = safe_get(data, "random_seed")
        self.noise_compute_device = safe_get(data, "noise_compute_device", "auto")

    def validate(self) -> list[str]:
        errors = []
        if self.name is None:
            errors.append("name error.")
        if self.fs is None or self.fs <= 0:
            errors.append("fs error.")
        if self.duration is None or self.duration <= 0:
            errors.append("duration error.")
        if self.random_seed is not None and not isinstance(self.random_seed, int):
            errors.append("random_seed error.")
        if self.noise_compute_device not in ("auto", "cpu", "gpu"):
            errors.append("noise_compute_device must be 'auto', 'cpu', or 'gpu'.")
        return errors

    @classmethod
    def from_dict(cls, data: dict) -> "RootSettings":
        return cls(data)
    
    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "pathSaveDir": self.pathSaveDir,
            "fs": self.fs,
            "duration": self.duration,
            "random_seed": self.random_seed,
            "noise_compute_device": self.noise_compute_device,
        }

class SpikeSettings(BaseSettings):
    def __init__(self, data: dict):
        super().__init__(data)
        self.avgSpikeRate = safe_get(data, "rate")
        self.isRefractory = safe_get(data, "isRefractory")
        self.refractoryPeriod = safe_get(data, "refractoryPeriod")
        self.absolute_refractory_ratio = safe_get(data, "absolute_refractory_ratio")
        self.spikeType = safe_get(data, "spikeType")
        self.amplitudeMax = safe_get(data, "amplitudeMax")
        self.amplitudeMin = safe_get(data, "amplitudeMin")
        self.attenTime = safe_get(data, "attenTime")
        if self.spikeType == "gabor":
            self.gabor = GaborSettings(safe_get(data, "gabor"))
        elif self.spikeType == "exponential":
            self.exponential = ExponentialSpikeSettings(safe_get(data, "exponential"))
        elif self.spikeType == "template":
            self.template = TemplateSettings(safe_get(data, "template"))
        elif self.spikeType == "truth":
            self.truth = TruthSpikeSettings(safe_get(data, "truth"))

    def validate(self) -> list[str]:
        errors = []
        if self.avgSpikeRate is None or self.avgSpikeRate <= 0:
            errors.append("avgSpikeRate error.")
        if self.isRefractory and (self.refractoryPeriod is None or self.refractoryPeriod < 0):
            errors.append("refractoryPeriod error.")
        if self.absolute_refractory_ratio is not None and (self.absolute_refractory_ratio < 0 or self.absolute_refractory_ratio > 1):
            errors.append("absolute_refractory_ratio error.")
        if self.spikeType not in ["gabor", "exponential", "template", "truth"]:
            errors.append(f"spikeType error.")
        if self.amplitudeMax is None or self.amplitudeMax <= 0 or (self.amplitudeMin is not None and self.amplitudeMax <= self.amplitudeMin):
            errors.append("amplitudeMax error.")
        if self.amplitudeMin is None or self.amplitudeMin <= 0 or (self.amplitudeMax is not None and self.amplitudeMin >= self.amplitudeMax):
            errors.append("amplitudeMin error.")
        return errors

    @classmethod
    def from_dict(cls, data: dict) -> "SpikeSettings":
        data_dict = {
            "rate": safe_get(data, "rate"),
            "isRefractory": safe_get(data, "isRefractory"),
            "refractoryPeriod": safe_get(data, "refractoryPeriod"),
            "absolute_refractory_ratio": safe_get(data, "absolute_refractory_ratio"),
            "spikeType": safe_get(data, "spikeType"),
            "amplitudeMax": safe_get(data, "amplitudeMax"),
            "amplitudeMin": safe_get(data, "amplitudeMin"),
            "attenTime": safe_get(data, "attenTime"),
        }
        if data_dict["spikeType"] == "gabor":
            data_dict["gabor"] = GaborSettings.from_dict(safe_get(data, "gabor"))
        elif data_dict["spikeType"] == "exponential":
            data_dict["exponential"] = ExponentialSpikeSettings.from_dict(safe_get(data, "exponential"))
        elif data_dict["spikeType"] == "template":
            data_dict["template"] = TemplateSettings.from_dict(safe_get(data, "template"))
        elif data_dict["spikeType"] == "truth":
            data_dict["truth"] = TruthSpikeSettings.from_dict(safe_get(data, "truth"))
        return cls(data_dict)

    def to_dict(self) -> dict:
        data_dict = {
            "rate": self.avgSpikeRate,
            "isRefractory": self.isRefractory,
            "refractoryPeriod": self.refractoryPeriod,
            "absolute_refractory_ratio": self.absolute_refractory_ratio,
            "spikeType": self.spikeType,
            "amplitudeMax": self.amplitudeMax,
            "amplitudeMin": self.amplitudeMin,
            "attenTime": self.attenTime,
        }
        if self.spikeType == "gabor":
            data_dict["gabor"] = self.gabor.to_dict()
        elif self.spikeType == "exponential":
            data_dict["exponential"] = self.exponential.to_dict()
        elif self.spikeType == "template":
            data_dict["template"] = self.template.to_dict()
        elif self.spikeType == "truth":
            data_dict["truth"] = self.truth.to_dict()
        return data_dict

class GaborSettings(BaseSettings):

    def __init__(self, data: dict):
        super().__init__(data)
        self.randType = safe_get(data, "randType")
        self.sigma = safe_get(data, "sigma")
        self.f0 = safe_get(data, "f0")
        self.theta = safe_get(data, "theta")
        self.width = safe_get(data, "width")

    def validate(self) -> list[str]:
        errors = []
        if self.randType not in ["list", "range"]:
            errors.append("randType error.")
        if self.randType == "list":
            if self.sigma is None or len(self.sigma) == 0:
                errors.append("sigma error.")
            if self.f0 is None or len(self.f0) == 0:
                errors.append("f0 error.")
            if self.theta is None or len(self.theta) == 0:
                errors.append("theta error.")
            if self.width is None or self.width <= 0:
                errors.append("width error.")
        if self.randType == "range":
            if self.sigma is None or len(self.sigma) > 2:
                errors.append("sigma error.")
            if self.f0 is None or len(self.f0) > 2:
                errors.append("f0 error.")
            if self.theta is None or len(self.theta) > 2:
                errors.append("theta error.")
            if self.width is None or self.width <= 0:
                errors.append("width error.")
        return errors

    @classmethod
    def from_dict(cls, data: dict) -> "GaborSettings":
        return cls(data)

    def to_dict(self) -> dict:
        data_dict = {
            "randType": self.randType,
            "sigma": self.sigma,
            "f0": self.f0,
            "theta": self.theta,
            "width": self.width,
        }
        return data_dict

class ExponentialSpikeSettings(BaseSettings):
    
    def __init__(self, data: dict):
        super().__init__(data)
        self.randType = safe_get(data, "randType")
        self.ms_before = safe_get(data, "ms_before")
        self.ms_after = safe_get(data, "ms_after")
        self.negative_amplitude = safe_get(data, "negative_amplitude")
        self.positive_amplitude = safe_get(data, "positive_amplitude")
        self.depolarization_ms = safe_get(data, "depolarization_ms")
        self.repolarization_ms = safe_get(data, "repolarization_ms")
        self.recovery_ms = safe_get(data, "recovery_ms")
        self.smooth_ms = safe_get(data, "smooth_ms")

    def validate(self) -> list[str]:
        errors = []
        if self.randType not in ["list", "range", "random"]:
            errors.append("randType error.")
        if self.randType == "list":
            if self.ms_before is None or len(self.ms_before) == 0:
                errors.append("ms_before error.")
            if self.ms_after is None or len(self.ms_after) == 0:
                errors.append("ms_after error.")
            if self.negative_amplitude is None or len(self.negative_amplitude) == 0:
                errors.append("negative_amplitude error.")
            if self.positive_amplitude is None or len(self.positive_amplitude) == 0:
                errors.append("positive_amplitude error.")
            if self.depolarization_ms is None or len(self.depolarization_ms) == 0:
                errors.append("depolarization_ms error.")
            if self.repolarization_ms is None or len(self.repolarization_ms) == 0:
                errors.append("repolarization_ms error.")
            if self.recovery_ms is None or len(self.recovery_ms) == 0:
                errors.append("recovery_ms error.")
            if self.smooth_ms is None or len(self.smooth_ms) == 0:
                errors.append("smooth_ms error.")
        if self.randType == "range":
            if self.ms_before is None or len(self.ms_before) > 2:
                errors.append("ms_before error.")
            if self.ms_after is None or len(self.ms_after) > 2:
                errors.append("ms_after error.")
            if self.negative_amplitude is None or len(self.negative_amplitude) > 2:
                errors.append("negative_amplitude error.")
            if self.positive_amplitude is None or len(self.positive_amplitude) > 2:
                errors.append("positive_amplitude error.")
            if self.depolarization_ms is None or len(self.depolarization_ms) > 2:
                errors.append("depolarization_ms error.")
            if self.repolarization_ms is None or len(self.repolarization_ms) > 2:
                errors.append("repolarization_ms error.")
            if self.recovery_ms is None or len(self.recovery_ms) > 2:
                errors.append("recovery_ms error.")
            if self.smooth_ms is None or len(self.smooth_ms) > 2:
                errors.append("smooth_ms error.")
        return errors

    @classmethod
    def from_dict(cls, data: dict) -> "ExponentialSpikeSettings":
        return cls(data)

    def to_dict(self) -> dict:
        data_dict = {
            "randType": self.randType,
            "ms_before": self.ms_before,
            "ms_after": self.ms_after,
            "negative_amplitude": self.negative_amplitude,
            "positive_amplitude": self.positive_amplitude,
            "depolarization_ms": self.depolarization_ms,
            "repolarization_ms": self.repolarization_ms,
            "recovery_ms": self.recovery_ms,
            "smooth_ms": self.smooth_ms,
        }
        return data_dict

class TemplateSettings(BaseSettings):
    
    def __init__(self, data: dict):
        super().__init__(data)
        self.pathSpikeList = safe_get(data, "pathSpikeList")

    def validate(self) -> list[str]:
        errors = []
        if self.pathSpikeList is None:
            errors.append("pathSpikeList error.")
        return errors

    @classmethod
    def from_dict(cls, data: dict) -> "TemplateSettings":
        return cls(data)

    def to_dict(self) -> dict:
        data_dict = {
            "pathSpikeList": self.pathSpikeList,
        }
        return data_dict

class TruthSpikeSettings(BaseSettings):
    
    def __init__(self, data: dict):
        super().__init__(data)
        self.pathSpikeList = safe_get(data, "pathSpikeList")

    def validate(self) -> list[str]:
        errors = []
        if self.pathSpikeList is None:
            errors.append("pathSpikeList error.")
        return errors
    
    @classmethod
    def from_dict(cls, data: dict) -> "TruthSpikeSettings":
        return cls(data)

    def to_dict(self) -> dict:
        data_dict = {
            "pathSpikeList": self.pathSpikeList,
        }
        return data_dict

class NoiseSettings(BaseSettings):

    def __init__(self, data: dict):
        super().__init__(data)
        self.noiseType = safe_get(data, "noiseType")
        self.model = ModelSettings(safe_get(data, "model"))
        self.normal = NormalSettings(safe_get(data, "normal"))
        self.gaussian = GaussianSettings(safe_get(data, "gaussian"))
        self.truth = TruthNoiseSettings(safe_get(data, "truth"))
    
    def validate(self) -> list[str]:
        errors = []
        if self.noiseType not in ["none", "normal", "gaussian", "truth", "model"]:
            errors.append(f"noiseType error: {self.noiseType}")
        return errors
    
    @classmethod
    def from_dict(cls, data: dict) -> "NoiseSettings":
        return cls(data)

    def to_dict(self) -> dict:
        data_dict = {
            "noiseType": self.noiseType,
            "model": self.model.to_dict(),
            "normal": self.normal.to_dict(),
            "gaussian": self.gaussian.to_dict(),
            "truth": self.truth.to_dict(),
        }
        return data_dict
class NormalSettings(BaseSettings):
    def __init__(self, data: dict):
        super().__init__(data)
        self.noiseAmp = safe_get(data, "amplitude")
    def validate(self) -> list[str]:
        errors = []
        if self.noiseAmp is None or self.noiseAmp <= 0:
            errors.append("amplitude error.")
        return errors
    @classmethod
    def from_dict(cls, data: dict) -> "NormalSettings":
        return cls(data)

    def to_dict(self) -> dict:
        data_dict = {
            "amplitude": self.noiseAmp,
        }
        return data_dict

class GaussianSettings(BaseSettings):
    def __init__(self, data: dict):
        super().__init__(data)
        self.noiseAmp = safe_get(data, "amplitude")
        self.noiseLoc = safe_get(data, "location")
        self.noiseScale = safe_get(data, "scale")
    def validate(self) -> list[str]:
        errors = []
        if self.noiseAmp is None or self.noiseAmp <= 0:
            errors.append("amplitude error.")
        if self.noiseLoc is None or self.noiseLoc < 0:
            errors.append("location error.")
        if self.noiseScale is None or self.noiseScale <= 0:
            errors.append("scale error.")
        return errors

    @classmethod
    def from_dict(cls, data: dict) -> "GaussianSettings":
        return cls(data)

    def to_dict(self) -> dict:
        data_dict = {
            "amplitude": self.noiseAmp,
            "location": self.noiseLoc,
            "scale": self.noiseScale,
        }
        return data_dict


class TruthNoiseSettings(BaseSettings):
    def __init__(self, data: dict):
        super().__init__(data)
        self.pathNoise = safe_get(data, "pathNoise")
        self.pathContacts = safe_get(data, "pathContacts")
    def validate(self) -> list[str]:
        errors = []
        if self.pathNoise is None:
            errors.append("pathNoise error.")
        if self.pathContacts is None:
            errors.append("pathContacts error.")
        return errors

    @classmethod
    def from_dict(cls, data: dict) -> "TruthNoiseSettings":
        return cls(data)

    def to_dict(self) -> dict:
        data_dict = {
            "pathNoise": self.pathNoise,
            "pathContacts": self.pathContacts,
        }
        return data_dict

class ModelSettings(BaseSettings):
    def __init__(self, data: Optional[dict]):
        super().__init__(data or {})
        self.density = safe_get(data, "density")
        self.margin = safe_get(data, "margin")
        self.inviolableArea = safe_get(data, "inviolableArea")
        self.use_manual_range = safe_get(data, "use_manual_range", False)
        self.range_x_min = safe_get(data, "range_x_min")
        self.range_x_max = safe_get(data, "range_x_max")
        self.range_y_min = safe_get(data, "range_y_min")
        self.range_y_max = safe_get(data, "range_y_max")
        self.range_z_min = safe_get(data, "range_z_min")
        self.range_z_max = safe_get(data, "range_z_max")

    def validate(self) -> list[str]:
        errors = []
        if self.density is None or self.density <= 0:
            errors.append("density error.")
        if self.margin is None or self.margin < 0:
            errors.append("margin error.")
        if self.inviolableArea is None or self.inviolableArea < 0:
            errors.append("inviolableArea error.")
        if self.use_manual_range:
            if self.range_x_min is not None and self.range_x_max is not None and self.range_x_min >= self.range_x_max:
                errors.append("range_x_min must be less than range_x_max.")
            if self.range_y_min is not None and self.range_y_max is not None and self.range_y_min >= self.range_y_max:
                errors.append("range_y_min must be less than range_y_max.")
            if self.range_z_min is not None and self.range_z_max is not None and self.range_z_min >= self.range_z_max:
                errors.append("range_z_min must be less than range_z_max.")
        return errors

    @classmethod
    def from_dict(cls, data: dict) -> "ModelSettings":
        return cls(data)

    def to_dict(self) -> dict:
        data_dict = {
            "density": self.density,
            "margin": self.margin,
            "inviolableArea": self.inviolableArea,
            "use_manual_range": self.use_manual_range,
            "range_x_min": self.range_x_min,
            "range_x_max": self.range_x_max,
            "range_y_min": self.range_y_min,
            "range_y_max": self.range_y_max,
            "range_z_min": self.range_z_min,
            "range_z_max": self.range_z_max,
        }
        return data_dict

class DriftSettings(BaseSettings):
    def __init__(self, data: dict):
        super().__init__(data)
        self.enable = safe_get(data, "enable")
        self.driftType = safe_get(data, "driftType")
        self.randomWalk = RandomWalkSettings(safe_get(data, "random_walk"))
        self.step = StepSettings(safe_get(data, "step"))
        self.oscillatory = OscillatorySettings(safe_get(data, "oscillatory"))
        self.exponential = ExponentialDriftSettings(safe_get(data, "exponential"))

    def validate(self) -> list[str]:
        errors = []
        if self.enable and self.driftType not in ["random_walk", "step", "oscillatory", "exponential"]:
            errors.append(f"driftType error: {self.driftType}")
        return errors

    @classmethod
    def from_dict(cls, data: dict) -> "DriftSettings":
        data_dict = {
            "enable": safe_get(data, "enable"),
            "driftType": safe_get(data, "driftType"),
        }
        if data_dict["driftType"] == "random_walk":
            data_dict["random_walk"] = RandomWalkSettings.from_dict(safe_get(data, "random_walk"))
        elif data_dict["driftType"] == "step":
            data_dict["step"] = StepSettings.from_dict(safe_get(data, "step"))
        elif data_dict["driftType"] == "oscillatory":
            data_dict["oscillatory"] = OscillatorySettings.from_dict(safe_get(data, "oscillatory"))
        elif data_dict["driftType"] == "exponential":
            data_dict["exponential"] = ExponentialDriftSettings.from_dict(safe_get(data, "exponential"))
        return cls(data_dict)

    def to_dict(self) -> dict:
        data_dict = {
            "enable": self.enable,
            "driftType": self.driftType,
        }
        if self.driftType == "random_walk":
            data_dict["random_walk"] = self.randomWalk.to_dict()
        elif self.driftType == "step":
            data_dict["step"] = self.step.to_dict()
        elif self.driftType == "oscillatory":
            data_dict["oscillatory"] = self.oscillatory.to_dict()
        elif self.driftType == "exponential":
            data_dict["exponential"] = self.exponential.to_dict()
        return data_dict

class RandomWalkSettings(BaseSettings):
    def __init__(self, data: dict):
        super().__init__(data)
        self.amplitude = safe_get(data, "amplitude")
        self.frequency = safe_get(data, "frequency")
    
    def validate(self) -> list[str]:
        errors = []
        if self.noiseType not in ["none", "normal", "gaussian", "truth", "model"]:
            errors.append("noiseType error.")
        return errors

    @classmethod
    def from_dict(cls, data: dict) -> "RandomWalkSettings":
        return cls(data)

    def to_dict(self) -> dict:
        data_dict = {
            "amplitude": self.amplitude,
            "frequency": self.frequency,
        }
        return data_dict

class StepSettings(BaseSettings):
    def __init__(self, data: dict):
        super().__init__(data)
        self.amplitude = safe_get(data, "amplitude")
        self.frequency = safe_get(data, "frequency")

    def validate(self) -> list[str]:
        errors = []
        if self.amplitude <= 0:
            errors.append("amplitude error.")
        if self.frequency <= 0:
            errors.append("frequency error.")
        return errors

    @classmethod
    def from_dict(cls, data: dict) -> "StepSettings":
        return cls(data)

    def to_dict(self) -> dict:
        data_dict = {
            "amplitude": self.amplitude,
            "frequency": self.frequency,
        }
        return data_dict

class OscillatorySettings(BaseSettings):
    def __init__(self, data: dict):
        super().__init__(data)
        self.amplitude = safe_get(data, "amplitude")
        self.frequency = safe_get(data, "frequency")
    def validate(self) -> list[str]:
        errors = []
        if self.amplitude <= 0:
            errors.append("amplitude error.")
        if self.frequency <= 0:
            errors.append("frequency error.")
        return errors

    @classmethod
    def from_dict(cls, data: dict) -> "OscillatorySettings":
        return cls(data)

    def to_dict(self) -> dict:
        data_dict = {
            "amplitude": self.amplitude,
            "frequency": self.frequency,
        }
        return data_dict
class ExponentialDriftSettings(BaseSettings):
    def __init__(self, data: dict):
        super().__init__(data)
        self.amplitude = safe_get(data, "amplitude")
        self.frequency = safe_get(data, "frequency")
    def validate(self) -> list[str]:
        errors = []
        if self.amplitude <= 0:
            errors.append("amplitude error.")
        if self.frequency <= 0:
            errors.append("frequency error.")
        return errors

    @classmethod
    def from_dict(cls, data: dict) -> "ExponentialDriftSettings":
        return cls(data)

    def to_dict(self) -> dict:
        data_dict = {
            "amplitude": self.amplitude,
            "frequency": self.frequency,
        }
        return data_dict

class PowerNoiseSettings(BaseSettings):
    def __init__(self, data: dict):
        super().__init__(data)
        self.enable = safe_get(data, "enable")
        self.frequency = safe_get(data, "frequency")
        self.amplitude = safe_get(data, "amplitude")
    def validate(self) -> list[str]:
        errors = []
        if self.enable and (self.frequency is None or self.frequency <= 0):
            errors.append("frequency error.")
        if self.amplitude is not None and self.amplitude <= 0:
            errors.append("amplitude error.")
        return errors

    @classmethod
    def from_dict(cls, data: dict) -> "PowerNoiseSettings":
        return cls(data)

    def to_dict(self) -> dict:
        data_dict = {
            "enable": self.enable,
            "frequency": self.frequency,
            "amplitude": self.amplitude,
        }
        return data_dict

class TemplateSimilarityControlSettings(BaseSettings):
    def __init__(self, data: dict):
        super().__init__(data)
        self.enable = safe_get(data, "enable")
        self.min_cosine_similarity = safe_get(data, "min_cosine_similarity")
        self.max_cosine_similarity = safe_get(data, "max_cosine_similarity")
        self.similarity_control_attempts = safe_get(data, "similarity_control_attempts")
    def validate(self) -> list[str]:
        errors = []
        if self.enable and self.min_cosine_similarity is not None and self.max_cosine_similarity is not None:
            if self.min_cosine_similarity >= self.max_cosine_similarity:
                errors.append("min_cosine_similarity must be less than max_cosine_similarity")
        if self.similarity_control_attempts is not None and self.similarity_control_attempts <= 0:
            errors.append("similarity_control_attempts must be positive")
        return errors

    @classmethod
    def from_dict(cls, data: dict) -> "TemplateSimilarityControlSettings":
        return cls(data)

    def to_dict(self) -> dict:
        data_dict = {
            "enable": self.enable,
            "min_cosine_similarity": self.min_cosine_similarity,
            "max_cosine_similarity": self.max_cosine_similarity,
            "similarity_control_attempts": self.similarity_control_attempts,
        }
        return data_dict

# default_settings, safe_get, and convert_legacySettings moved to config.py
