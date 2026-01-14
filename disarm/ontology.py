from dataclasses import dataclass
import json
import os
from typing import List, Mapping, Sequence

from bs4 import BeautifulSoup
import pandas as pd
import requests


@dataclass(frozen=True)
class Ttp:
    disarm_id: str
    name: str
    summary: str

    @classmethod
    def from_dict(cls, kv: Mapping):
        return cls(**kv)


class Phase(Ttp):
    pass


@dataclass(frozen=True)
class Tactic(Ttp):
    phase_id: str


@dataclass(frozen=True)
class Technique(Ttp):
    tactic_id: str


class Disarm:

    def __init__(self):
        self._phases_file_path = 'ontology/phases.json'
        self._tactics_file_path = 'ontology/tactics.json'
        self._techniques_file_path = 'ontology/techniques.json'

        if not self._ontology_exists():
            self._download_ontology()

        with open('ontology/phases.json') as f:
            self.phases = [Phase.from_dict(x) for x in json.loads(f.read())]
            self.phase_name2id = {
                x.name: x.disarm_id for x in self.phases}
            self.id2phase = {x.disarm_id: x for x in self.phases}
        with open('ontology/tactics.json') as f:
            self.tactics = [Tactic.from_dict(x) for x in json.loads(f.read())]
            self.tactic_name2id = {
                x.name: x.disarm_id for x in self.tactics}
            self.id2tactic = {x.disarm_id: x for x in self.tactics}
        with open('ontology/techniques.json') as f:
            self.techniques = [Technique.from_dict(x) for x in json.loads(f.read())]
            self.technique_name2id = {
                x.name: x.disarm_id for x in self.techniques}
            self.id2technique = {x.disarm_id: x for x in self.techniques}

    def _ontology_exists(self) -> bool:
        if not os.path.exists(self._phases_file_path):
            return False
        if not os.path.exists(self._tactics_file_path):
            return False
        if not os.path.exists(self._techniques_file_path):
            return False
        return True

    def _download_ontology(self) -> None:
        phases_url = 'https://raw.githubusercontent.com/DISARMFoundation/DISARMframeworks/refs/heads/main/generated_pages/phases_index.md'
        tactics_url = 'https://raw.githubusercontent.com/DISARMFoundation/DISARMframeworks/refs/heads/main/generated_pages/tactics_index.md'
        techniques_url = 'https://raw.githubusercontent.com/DISARMFoundation/DISARMframeworks/refs/heads/main/generated_pages/techniques_index.md'

        def extract_table_as_dicts(html_bytes: bytes):
            # Decode the bytes to string
            html = html_bytes.decode("utf-8", errors="ignore")
            soup = BeautifulSoup(html, "html.parser")

            # Find the first table
            table = soup.find("table")
            if table is None:
                raise ValueError("No table found in the input.")

            # Parse table with pandas
            df = pd.read_html(str(table))[0]

            # Convert to list of dicts
            return df.to_dict(orient="records")

        url_to_file_path = {
            phases_url: self._phases_file_path,
            tactics_url: self._tactics_file_path,
            techniques_url: self._techniques_file_path,
        }

        def save_data(url, file_path):
            response = requests.get(url)
            dicts = extract_table_as_dicts(response.content)
            with open(file_path, 'w+') as f:
                f.write(json.dumps(dicts))

        for url, file_path in url_to_file_path.items():
            save_data(url, file_path)

    def get_phase(self, name: str) -> Phase:
        try:
            phase = next(x for x in self.phases if x.name == name)
            return phase
        except StopIteration:
            raise ValueError(f"No such phase '{name}'")

    def get_tactic(self, name: str) -> Tactic:
        try:
            tactic = next(x for x in self.tactics if x.name == name)
            return tactic
        except StopIteration:
            raise ValueError(f"No such tactic '{name}'")

    def get_technique(self, name: str) -> Technique:
        try:
            technique = next(x for x in self.techniques if x.name == name)
            return technique
        except StopIteration:
            raise ValueError(f"No such technique '{name}'")

    def tactics_for(self, phase: str) -> List[Tactic]:
        if phase in self.phase_name2id:
            phase_id = self.phase_name2id[phase]
        elif phase in self.id2phase:
            phase_id = phase
        else:
            raise ValueError(f'Unknown phase: {phase}')
        return [x for x in self.tactics if x.phase_id == phase_id]

    def techniques_for(self, tactic: str) -> List[Technique]:
        if tactic in self.tactic_name2id:
            tactic_id = self.tactic_name2id[tactic]
        elif tactic in self.id2tactic:
            tactic_id = tactic
        else:
            raise ValueError(f'Unknown tactic: {tactic}')
        return [x for x in self.techniques if x.tactic_id == tactic_id]


def add_missing_parents(
        techniques: Sequence[Technique]
) -> Sequence[Technique]:
    disarm = Disarm()
    output = set([])
    for x in techniques:
        output.update([x])
        if '.' in x.disarm_id:
            parent_id = x.disarm_id.split('.')[0]
            parent = disarm.id2technique[parent_id]
            output.update([parent])
    return list(output)
