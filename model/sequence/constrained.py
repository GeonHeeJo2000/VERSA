import os
from collections import defaultdict

import torch
import yaml


class TransitionMask:
    """State-action mask built from the VERSA transition grammar."""

    def __init__(self, yaml_path: str, actiontypes: list[str]):
        with open(yaml_path, "r") as f:
            rules = yaml.safe_load(f)

        self.states = list(rules.get("states", []))
        self.state_to_id = {state: i for i, state in enumerate(self.states)}
        self.id_to_state = {i: state for state, i in self.state_to_id.items()}
        self.actiontypes = list(actiontypes)
        self.action_to_id = {action: i for i, action in enumerate(self.actiontypes)}
        self.initial_state = rules.get("initial_state", self.states[0] if self.states else None)

        valid_by_state = defaultdict(set)
        next_state = {}
        for transition in rules.get("transitions", []):
            action = transition["trigger"]
        
            sources = transition.get("source", [])
            if isinstance(sources, str):
                sources = [sources]

            action_id = self.action_to_id[action]
            for source in sources:
                valid_by_state[source].add(action_id)
                next_state[(source, action_id)] = transition.get("dest", source)

        self.mask = torch.zeros(len(self.states), len(self.actiontypes), dtype=torch.bool)
        for state, action_ids in valid_by_state.items():
            if state not in self.state_to_id:
                continue
            self.mask[self.state_to_id[state], list(action_ids)] = True

        # If a state has no legal actions after simplification, keep decoding numerically safe.
        empty_rows = self.mask.sum(dim=1) == 0
        self.mask[empty_rows] = True
        self.next_state = next_state

    @classmethod
    def from_versa(cls, actiontypes: list[str]):
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        yaml_path = os.path.join(root, "datatools", "representation", "versa", "transitions.yaml")
        return cls(yaml_path=yaml_path, actiontypes=actiontypes)

    def state_ids(self, states):
        fallback = self.state_to_id.get(self.initial_state, 0)
        return [self.state_to_id.get(state, fallback) for state in states]

    def apply(self, logits: torch.Tensor, state_ids: torch.Tensor | None):
        if state_ids is None:
            return logits

        mask = self.mask.to(device=logits.device)
        valid = mask[state_ids.long()]
        penalty = torch.tensor(-1e4, dtype=logits.dtype, device=logits.device)
        return logits.masked_fill(~valid, penalty)

    def next_state_id(self, state: str, action_id: int):
        next_state = self.next_state.get((state, int(action_id)), state)
        return self.state_to_id.get(next_state, self.state_to_id.get(state, 0))
