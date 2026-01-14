import json
from dataclasses import dataclass
import os
import pickle
from typing import Sequence, Mapping, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score
from tqdm.notebook import tqdm

from disarm.datasets import TaggedIncident, vectorize
from disarm.ontology import Disarm, Technique, add_missing_parents
from disarm.llm import DetectedTechnique, DetectTechniques, TokenUsage


def get_experiment_uid(
        model_name: str,
        include_guidance: bool,
        run_num: int
) -> str:
    return f'model={model_name};guidance={include_guidance};run={run_num}'


@dataclass
class ExperimentConfig:
    run_num: int
    model_provider: str
    model_name: str
    include_guidance: bool

    @property
    def uid(self) -> str:
        return get_experiment_uid(
            model_name=self.model_name,
            include_guidance=self.include_guidance,
            run_num=self.run_num)


def get_prediction_uid(
        experiment_uid: str,
        incident_name: str
) -> str:
    return f'experiment=[{experiment_uid}];incident={incident_name}'


def get_prediction_file_path(
        experiment_uid: str,
        incident_name: str
) -> str:
    uid = get_prediction_uid(experiment_uid, incident_name)
    return os.path.join('results', f'{uid}.json')


@dataclass
class Metrics:
    micro_f1: float
    micro_precision: float
    micro_recall: float
    macro_f1: float
    macro_precision: float
    macro_recall: float


@dataclass
class Prediction:
    config: ExperimentConfig
    incident: TaggedIncident
    detected: Sequence[DetectedTechnique]
    token_usage: Optional[TokenUsage]

    @property
    def uid(self) -> str:
        return get_prediction_uid(self.config.uid, self.incident.incident_name)

    @property
    def file_path(self) -> str:
        return get_prediction_file_path(self.config.uid, self.incident.incident_name)

    def to_dict(self) -> Mapping:
        data = self.__dict__
        data['uid'] = self.uid
        data['file_path'] = self.file_path
        data['config'] = self.config.__dict__
        data['incident'] = self.incident.to_dict()
        data['detected'] = [x.__dict__ for x in self.detected]
        data['token_usage'] = self.token_usage.__dict__ if self.token_usage else None
        return data

    @classmethod
    def load(
            cls,
            model_name: str,
            include_guidance: bool,
            run_num: int,
            incident_name: str
    ) -> "Prediction":
        experiment_uid = get_experiment_uid(model_name, include_guidance, run_num)
        uid = get_prediction_uid(experiment_uid, incident_name)
        file_path = get_prediction_file_path(experiment_uid, incident_name)
        with open(file_path) as f:
            data = json.loads(f.read())
        return cls(
            config=ExperimentConfig(**data['config']),
            incident=TaggedIncident.from_dict(data['incident']),
            detected=[DetectedTechnique(**x) for x in data['detected']],
            token_usage=TokenUsage(**data['token_usage']) if data['token_usage'] else None)

    def save(self):
        with open(self.file_path, 'w+') as f:
            f.write(json.dumps(self.to_dict()))


def get_metrics(
        y: np.ndarray,
        y_hat: np.ndarray
) -> Metrics:
    micro_f1 = round(f1_score(y, y_hat, average='micro', zero_division=0), 3)
    micro_precision = round(precision_score(y, y_hat, average='micro', zero_division=0), 3)
    micro_recall = round(recall_score(y, y_hat, average='micro', zero_division=0), 3)
    
    macro_f1 = round(f1_score(y, y_hat, average='macro', zero_division=0), 3)
    macro_precision = round(precision_score(y, y_hat, average='macro', zero_division=0), 3)
    macro_recall = round(recall_score(y, y_hat, average='macro', zero_division=0), 3)
    
    return Metrics(
        micro_f1=micro_f1, 
        micro_precision=micro_precision, 
        micro_recall=micro_recall,
        macro_f1=macro_f1,
        macro_precision=macro_precision,
        macro_recall=macro_recall
    )


def get_experiment_result_file_path(
        config: ExperimentConfig
) -> str:
    return os.path.join('results', f'{config.uid}.csv')


@dataclass
class ExperimentResult:
    config: ExperimentConfig
    metrics: Metrics
    incident_metrics: Mapping[str, Metrics]
    incident_tokens: Mapping[str, TokenUsage]

    @property
    def file_path(self) -> str:
        return get_experiment_result_file_path(self.config)

    def save(self):
        df = [
            {
                'model_name': self.config.model_name,
                'guidance': self.config.include_guidance,
                'run_num': self.config.run_num,
                'incident_name': incident_name,
                **metrics.__dict__,
                'input_tokens': self.incident_tokens[incident_name].prompt if self.incident_tokens[incident_name] else 0,
                'output_tokens': self.incident_tokens[incident_name].completion if self.incident_tokens[incident_name] else 0,
            }
            for incident_name, metrics in self.incident_metrics.items()
        ]
        df.append({
            'model_name': self.config.model_name,
                'guidance': self.config.include_guidance,
                'run_num': self.config.run_num,
            'incident_name': 'all',
            **self.metrics.__dict__,
            'input_tokens': sum(x.prompt if x else 0 for x in self.incident_tokens.values()),
            'output_tokens': sum(x.completion if x else 0 for x in self.incident_tokens.values()),
        })
        df = pd.DataFrame(df)
        df.to_csv(self.file_path, index=False)


model_name2provider = {
    'gpt-5': 'openai',
    'gpt-5-mini': 'openai',
    'gpt-5-nano': 'openai',
    'gemini-2.5-pro': 'google',
    'gemini-2.5-flash': 'google',
    'gemini-2.0-flash': 'google',
}


def get_experiment_configs() -> Sequence[ExperimentConfig]:
    configs = []
    for model_name, model_provider in model_name2provider.items():
        model_provider = model_name2provider[model_name]
        for run_num in range(1, 4):
            for include_guidance in [False, True]:
                config = ExperimentConfig(
                    model_provider=model_provider,
                    model_name=model_name,
                    include_guidance=include_guidance,
                    run_num=run_num)
                configs.append(config)
    return configs


def run_all_experiments(
        dataset: Sequence[TaggedIncident]
) -> None:
    configs = get_experiment_configs()
    with tqdm(total=len(configs)) as pbar:
        for config in configs:
            run_experiment(config, dataset)
            pbar.update()


def load_test_predictions() -> Sequence[DetectedTechnique]:
    with open(
            'results/experiment=[model=o3-mini;guidance=False;run=1];incident=Watch Our Neighbourhood - Modi Chosen by God.pkl',
            'rb') as f:
        predictions = pickle.load(f)
        return predictions.detected


def run_experiment(
        config: ExperimentConfig,
        dataset: Sequence[TaggedIncident],
        overwrite: bool = False
) -> None:
    # check if the metrics file is created---if so it is already done
    result_file_path = get_experiment_result_file_path(config)
    if os.path.exists(result_file_path) and not overwrite:
        print('Already completed this experiment and overwrite not requested.')
        return

    disarm = Disarm()
    Y = []
    Y_hat = []
    fn = DetectTechniques(
        model_provider=config.model_provider,
        model_name=config.model_name,
        include_guidance=config.include_guidance)
    incident_metrics = {}
    incident_tokens = {}
    with tqdm(total=len(dataset)) as pbar:
        for incident in dataset:
            pbar.set_description(incident.incident_name)

            # check if done, don't redo
            file_path = get_prediction_file_path(
                experiment_uid=config.uid,
                incident_name=incident.incident_name)
            if os.path.exists(file_path) and not overwrite:
                pbar.update()
                continue

            # add missing parents just in case
            y = vectorize(add_missing_parents(incident.techniques))

            # get predictions
            debug = False
            if debug:
                detected_techniques = load_test_predictions()
                fn.last_usage_stats = TokenUsage(prompt=13405, completion=347)
            else:
                detected_techniques = fn({
                    'incident': incident.incident_description,
                    'report': incident.incident_text
                })

            # get y_hat
            techniques: Sequence[Technique] = [
                disarm.id2technique[x.disarm_id] for x in detected_techniques
                if x.disarm_id in disarm.id2technique
            ]
            y_hat = vectorize(add_missing_parents(techniques))

            # save metrics and token usage
            incident_metrics[incident.incident_name] = get_metrics(y, y_hat)
            incident_tokens[incident.incident_name] = fn.last_usage_stats
            Y.append(y)
            Y_hat.append(y_hat)

            # save the predictions
            prediction = Prediction(
                config=config,
                incident=incident,
                detected=detected_techniques,
                token_usage=fn.last_usage_stats)
            prediction.save()

            pbar.update()

    # collate preds and labels and get overall metrics
    Y = np.concatenate(Y, axis=0)
    Y_hat = np.concatenate(Y_hat, axis=0)
    metrics = get_metrics(Y, Y_hat)

    # save experiment result
    result = ExperimentResult(
        config=config,
        metrics=metrics,
        incident_metrics=incident_metrics,
        incident_tokens=incident_tokens)
    result.save()
