from dataclasses import dataclass
import json
import os
from typing import Sequence, Mapping, Set

import numpy as np

from disarm.ontology import Disarm, Technique


incident_names = [x.replace('.json', '') for x in os.listdir('data/incidents')]


@dataclass(frozen=True)
class Paragraph:
    ix: int
    text: str


@dataclass
class TaggedIncident:
    report_name: str
    report_url: str
    report_paragraphs: Sequence[Paragraph]
    incident_name: str
    incident_description: str
    incident_paragraph_ixs: Sequence[int]
    techniques: Sequence[Technique]

    @property
    def incident_paragraphs(self) -> Sequence[Paragraph]:
        ix2para = {x.ix: x for x in self.report_paragraphs}
        return [ix2para[ix] for ix in self.incident_paragraph_ixs]

    @property
    def incident_text(self) -> str:
        return '\n\n'.join(x.text for x in self.incident_paragraphs)

    def to_dict(self) -> Mapping:
        data = self.__dict__
        data['report_paragraphs'] = [
            x.__dict__ for x in data['report_paragraphs']]
        data['techniques'] = [x.__dict__ for x in data['techniques']]
        return data

    @classmethod
    def from_dict(cls, data: Mapping) -> "TaggedIncident":
        return cls(
            report_name=data['report_name'],
            report_url=data['report_url'],
            report_paragraphs=[Paragraph(**x) for x in data['report_paragraphs']],
            incident_name=data['incident_name'],
            incident_description=data['incident_description'],
            incident_paragraph_ixs=data['incident_paragraph_ixs'],
            techniques=[Technique(**x) for x in data['techniques']])

    @staticmethod
    def file_path(incident_name: str) -> str:
        return os.path.join('data', 'incidents', f'{incident_name}.json')

    @classmethod
    def load(cls, incident_name: str) -> "TaggedIncident":
        file_path = cls.file_path(incident_name)
        with open(file_path) as f:
            data = json.load(f)
        return cls.from_dict(data)

    def save(self) -> None:
        file_path = self.file_path(self.incident_name)
        with open(file_path, 'w+') as f:
            data = self.to_dict()
            f.write(json.dumps(data))


def load_dataset() -> Sequence[TaggedIncident]:
    dataset = []
    for incident_name in incident_names:
        incident = TaggedIncident.load(incident_name)
        dataset.append(incident)
    return dataset


disarm = Disarm()
technique2ix = {
    x.disarm_id: ix for ix, x in enumerate(
        sorted(
            disarm.techniques,
            key=lambda k: k.disarm_id
        )
    )
}
ix2technique = {ix: x for x, ix in technique2ix.items()}


def vectorize(
        techniques: Sequence[Technique],
        ndim: int = 2
) -> np.ndarray:
    if ndim == 2:
        vec = np.zeros((1, len(technique2ix)))
        for technique in techniques:
            ix = technique2ix[technique.disarm_id]
            vec[0][ix] = 1
        return vec
    elif ndim == 1:
        vec = np.zeros((len(technique2ix)))
        for technique in techniques:
            ix = technique2ix[technique.disarm_id]
            vec[ix] = 1
        return vec
    else:
        raise ValueError


class Vectorize:

    def __init__(self, technique_set: Set[Technique]):
        self.technique_set = list(sorted(technique_set, key=lambda k: k.disarm_id))
        self.technique_id2ix = {x.disarm_id: ix for ix, x in enumerate(self.technique_set)}
        self.ix2technique_id = {v: k for k, v in self.technique_id2ix.items()}
        self.n = len(self.technique_set)

    def __call__(self, techniques: Set[Technique]) -> np.ndarray:
        vec = np.zeros((1, self.n))
        for technique in techniques:
            ix = self.technique_id2ix[technique.disarm_id]
            vec[0][ix] = 1
        return vec
