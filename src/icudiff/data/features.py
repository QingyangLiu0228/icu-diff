"""Ordered clinical feature schema."""

from dataclasses import dataclass


@dataclass(frozen=True)
class FeatureSpec:
    summaries: dict
    continuous: tuple
    binary: tuple
    limits: dict

    @classmethod
    def from_config(cls, config):
        summaries = {name: tuple(config["vital_summaries"]) for name in config["vitals"]}
        summaries.update({name: tuple(config["lab_summaries"]) for name in config["labs"]})
        continuous = (config["static"][0],) + tuple(
            f"{name}_{stat}" for name, stats in summaries.items() for stat in stats
        )
        binary = (config["static"][1],) + tuple(f"{name}_missing" for name in summaries)
        return cls(summaries, continuous, binary, config["limits"])

    @property
    def features(self):
        return self.continuous + self.binary
