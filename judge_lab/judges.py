"""Simulated LLM judges — parameterized models of documented failure modes.

NOT real LLMs. Each judge observes the conversation's latent quality through
noise, exactly the abstraction Microsoft's findings imply:

- sampling noise even at temperature 0 (repeat_noise_sd > 0), amplified near
  the pass threshold where score tokens are near-tied (their tie-breaking
  explanation);
- a "scoring personality": leniency/severity bias offset per judge;
- metric-dependent accuracy: objective metrics judged with less noise than
  nuanced ones;
- self-bias: score bump when the agent under evaluation is from the judge's
  own model family.

Parameters are chosen to be in the range Microsoft reported (inter-model
binary agreement ~80%, Likert human alignment ~59-70%) so the methodology is
exercised under realistic conditions — they are assumptions, not measurements.
"""
from dataclasses import dataclass
import numpy as np

from .dataset import OBJECTIVE, PASS_THRESHOLD


@dataclass
class SimulatedJudge:
    name: str
    family: str
    bias: float                 # leniency (+) / severity (-) offset, Likert points
    noise_sd_objective: float   # perception noise on objective metrics
    noise_sd_nuanced: float     # perception noise on nuanced metrics
    repeat_noise_sd: float      # extra per-run noise at temperature 0
    self_bias: float            # bump for own-family agents

    def _latent(self, true_score, metric, agent_family, rng, repeat=True):
        sd = self.noise_sd_objective if metric in OBJECTIVE else self.noise_sd_nuanced
        x = true_score + self.bias + rng.normal(0, sd)
        if agent_family == self.family:
            x += self.self_bias
        if repeat:
            # Tie-breaking: noise grows near the pass threshold.
            proximity = np.exp(-((x - (PASS_THRESHOLD - 0.5)) ** 2) / 0.5)
            x += rng.normal(0, self.repeat_noise_sd * (0.5 + proximity))
        return x

    def score(self, conv, metric, rng) -> int:
        """One Likert judgment (1-5) at temperature 0."""
        x = self._latent(conv.ground_truth[metric], metric, conv.agent_family, rng)
        return int(np.clip(round(x), 1, 5))

    def score_binary(self, conv, metric, rng) -> bool:
        """Binary-rubric judgment. A pass/fail rubric removes the partial-credit
        gray area Microsoft identified, modeled as 40% less perception noise."""
        sd = (self.noise_sd_objective if metric in OBJECTIVE else self.noise_sd_nuanced) * 0.6
        x = conv.ground_truth[metric] + self.bias + rng.normal(0, sd)
        if conv.agent_family == self.family:
            x += self.self_bias
        x += rng.normal(0, self.repeat_noise_sd * 0.5)
        return bool(x >= PASS_THRESHOLD - 0.5)


JUDGES = [
    SimulatedJudge("judge-a-strict", "family-a", bias=-0.30,
                   noise_sd_objective=0.35, noise_sd_nuanced=0.65,
                   repeat_noise_sd=0.35, self_bias=0.40),
    SimulatedJudge("judge-b-lenient", "family-b", bias=+0.35,
                   noise_sd_objective=0.45, noise_sd_nuanced=0.75,
                   repeat_noise_sd=0.45, self_bias=0.40),
    SimulatedJudge("judge-c-noisy", "family-c", bias=+0.05,
                   noise_sd_objective=0.55, noise_sd_nuanced=0.90,
                   repeat_noise_sd=0.60, self_bias=0.40),
]
