from dataclasses import dataclass
import os
import pickle
from typing import Mapping, Optional, Sequence, TypedDict

from langchain.prompts.chat import (
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
    ChatPromptTemplate
)
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables.base import Runnable
from langchain_core.callbacks import BaseCallbackHandler
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
import pandas as pd
from pydantic import BaseModel, Field

from disarm.ontology import Disarm


def load_ontology_for_prompt(
        include_guidance: bool = True
) -> str:
    disarm = Disarm()
    df = pd.read_csv('ontology/guidance.csv')
    ontology = '# DISARM Framework Ontology Specification\n\n'
    ontology += 'The ## sections are tactics and the heading syntax is `Tactic {disarm_id}: {tactic_name} ({phase_name}).'
    ontology += 'The ### sections are techniques and the heading syntax is `Technique {disarm_id}: {technique_name}, followed by the {technique_description} (the official summary from the DISARM foundation) as a paragraph. Where additional guidance is provided, it will be a following paragraph.\n\n'
    tactics = sorted(disarm.tactics, key=lambda x: x.disarm_id)
    for tactic in tactics:
        phase_name = disarm.id2phase[tactic.phase_id]
        ontology += f'## Tactic {tactic.disarm_id}: {tactic.name} (Phase={phase_name})\n\n'
        techniques = sorted(disarm.techniques_for(tactic.disarm_id), key=lambda x: x.disarm_id)
        for technique in techniques:
            row = df[df.disarm_id == technique.disarm_id].iloc[0]
            if pd.isnull(row.additional_guidance) or not include_guidance:
                ontology += f'### Technique {technique.disarm_id}: {technique.name}\n\n{technique.summary}\n\n'
            else:
                ontology += f'### Technique {technique.disarm_id}: {technique.name}\n\n{technique.summary}\n\nAdditional guidance: {row.additional_guidance}\n\n'
    return ontology


class IncidentAndReportInput(TypedDict):
    incident: str
    report: str


class DetectedTechnique(BaseModel):
    disarm_id: str = Field(description='The disarm_id for the technique')
    name: str = Field(description='The name of the technique')
    evidence: str = Field(description='Evidence from the text that you relied on when judging the presence of the technique')

    def __hash__(self):
        return hash(self.disarm_id)

    def __eq__(self, other):
        if isinstance(other, DetectedTechnique):
            return self.disarm_id == other.disarm_id
        return NotImplemented


class OutputModel(BaseModel):
    techniques: Sequence[DetectedTechnique] = Field(description='The techniques identified in the text')


@dataclass
class TokenUsage:
    prompt: int
    completion: int


class TokenUsageCallback(BaseCallbackHandler):
    """Callback to capture token usage from LLM responses."""
    
    def __init__(self):
        self.usage_stats: Optional[TokenUsage] = None
        
    def on_llm_end(self, response, **kwargs):
        """Capture token usage when LLM call ends."""
        # Try OpenAI format first
        if hasattr(response, 'llm_output') and response.llm_output:
            token_usage = response.llm_output.get('token_usage', {})
            if token_usage:
                self.usage_stats = TokenUsage(
                    prompt=token_usage.get('prompt_tokens', 0),
                    completion=token_usage.get('completion_tokens', 0))
                return

        # this isn't working, most likely because of with_structured_output
        if hasattr(response, 'generations') and response.generations:
            # Token usage is usually on the first generation in the list
            first_generation = response.generations[0][0]
            if hasattr(first_generation,
                       'generation_info') and first_generation.generation_info:
                usage_metadata = first_generation.generation_info.get(
                    'usage_metadata')
                if usage_metadata:
                    self.usage_stats = TokenUsage(
                        prompt=usage_metadata.get('prompt_token_count',
                                                  0),
                        completion=usage_metadata.get(
                            'candidates_token_count',
                            0)
                    )
                    return


class DetectTechniques:

    def __init__(
            self,
            model_provider: str,
            model_name: str,
            prompt_name: str = 'initial',
            include_guidance: bool = True
    ):
        self.model_provider = model_provider
        self.model_name = model_name
        self.prompt_name = prompt_name
        self.include_guidance = include_guidance
        self.output_model = OutputModel
        self.model = self._get_model()
        self.last_usage_stats: Optional[TokenUsage] = None

    def __call__(
            self,
            inputs: IncidentAndReportInput
    ) -> Sequence[DetectedTechnique]:
        partial_variables = {
            'ontology': load_ontology_for_prompt(
                include_guidance=self.include_guidance)
        }
        prompt_template = self._get_prompt_template(
            partial_variables=partial_variables)

        # Create callback to capture usage stats
        callback = TokenUsageCallback()

        # Build chain and invoke with callback
        chain = self._build_chain(prompt_template)

        response = chain.invoke(inputs, config={"callbacks": [callback]})
        with open('temp/last_response.pkl', 'wb') as f:
            pickle.dump(response, f)

        # Extract usage stats from callback
        self.last_usage_stats = callback.usage_stats

        # Handle the case of null response (model error, basically)
        return response.techniques if response else []

    def _build_chain(
            self,
            prompt_template: ChatPromptTemplate
    ) -> Runnable:
        return self._prepare_inputs | prompt_template \
            | self.model.with_structured_output(self.output_model)

    def _get_model(self):
        if self.model_provider == 'openai':
            return ChatOpenAI(
                model_name=self.model_name,
                max_tokens=100000,
                model_kwargs=dict(response_format=dict(type='json_object')))
        elif self.model_provider == 'google':
            return ChatGoogleGenerativeAI(
                model=self.model_name,
                temperature=0,
                max_tokens=None,
                timeout=None,
                max_retries=2)
        else:
            raise ValueError(f'Unexpected model provider: {self.model_provider}')

    def _get_prompt_template(
            self,
            partial_variables: Optional[Mapping] = None
    ) -> ChatPromptTemplate:
        prompt_text = self._load_prompt_text()
        prompt_template = PromptTemplate(
            template=prompt_text,
            input_variables=[],
            partial_variables=partial_variables or {})
        return ChatPromptTemplate.from_messages([
            SystemMessagePromptTemplate(prompt=prompt_template),
            HumanMessagePromptTemplate.from_template('{inputs}')
        ])

    def _load_prompt_text(self) -> str:
        with open(self._prompt_file_path) as f:
            return f.read()

    @property
    def _prompt_file_path(self) -> str:
        return os.path.join('prompts', f'{self.prompt_name}.txt')

    def _prepare_inputs(
            self,
            inputs: IncidentAndReportInput
    ) -> Mapping:
        text = f'# Incident\n\n%s\n\n# Report\n\n%s' % (inputs['incident'], inputs['report'])
        return {'inputs': text}
