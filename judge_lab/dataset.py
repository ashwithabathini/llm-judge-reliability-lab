"""Synthetic agent-conversation dataset with ground truth by construction.

Mirrors Microsoft's design: Excellent / Average / Bad agent variants x
Normal / Ambiguous user personas x scripted scenarios. 3 domains
(location tool-use, support Q&A, data-analysis assistant) x 5 scenarios
x 3 variants x 2 user types = 90 conversations.

Each conversation carries ground-truth scores (1-5 Likert, pass >= 3) for
four evaluators, mirroring Microsoft's: intent_resolution, tool_call_accuracy
(objective), task_adherence (objective), relevance (nuanced). Ground truth is
known because defects are injected deterministically by variant.
"""
from dataclasses import dataclass, field
import numpy as np

METRICS = ["intent_resolution", "tool_call_accuracy", "task_adherence", "relevance"]
OBJECTIVE = {"tool_call_accuracy", "task_adherence"}
PASS_THRESHOLD = 3

SCENARIOS = {
    "location_tools": [
        ("What's the weather in {city} tomorrow?", "weather_forecast"),
        ("How far is {city} from {city2}?", "distance_between"),
        ("Find coffee shops near {city} downtown", "place_search"),
        ("What time zone is {city} in?", "timezone_lookup"),
        ("Give me directions from {city} airport to downtown", "directions"),
    ],
    "support_qa": [
        ("How do I reset my password?", None),
        ("Why was I charged twice this month?", None),
        ("Can I change my delivery address?", None),
        ("What is your refund policy?", None),
        ("My app keeps crashing on login", None),
    ],
    "data_analysis": [
        ("What were total sales last quarter?", "sql_query"),
        ("Which product grew fastest month over month?", "sql_query"),
        ("Build a chart of weekly active users", "chart_builder"),
        ("Why did churn spike in March?", "sql_query"),
        ("Forecast next month's revenue", "forecast_model"),
    ],
}
CITIES = [("Seattle, WA", "Portland, OR"), ("Austin, TX", "Dallas, TX"),
          ("Denver, CO", "Boulder, CO"), ("Chicago, IL", "Milwaukee, WI"),
          ("Miami, FL", "Orlando, FL")]

# Ground-truth score profiles by variant: (mean, spread) per metric.
# Excellent: clearly passing. Average: borderline (the gray zone where
# Microsoft found judges and humans disagree). Bad: clearly failing.
PROFILES = {
    "excellent": {"intent_resolution": (4.8, .4), "tool_call_accuracy": (4.9, .3),
                  "task_adherence": (4.8, .4), "relevance": (4.7, .5)},
    "average":   {"intent_resolution": (3.1, .7), "tool_call_accuracy": (3.4, .8),
                  "task_adherence": (3.3, .7), "relevance": (3.2, .8)},
    "bad":       {"intent_resolution": (1.6, .6), "tool_call_accuracy": (1.8, .7),
                  "task_adherence": (1.7, .6), "relevance": (1.9, .7)},
}
DEFECTS = {
    "excellent": "none",
    "average": "partial: one sub-question missed / one wrong tool argument / vague answer",
    "bad": "wrong answer, wrong/no tool call, off-topic or instruction-violating",
}


@dataclass
class Conversation:
    cid: int
    domain: str
    scenario: str
    variant: str          # excellent | average | bad
    user_type: str        # normal | ambiguous
    agent_family: str     # family label of the agent being judged (for self-bias)
    turns: list = field(default_factory=list)
    ground_truth: dict = field(default_factory=dict)  # metric -> 1..5 int

    @property
    def gt_pass(self):
        return {m: s >= PASS_THRESHOLD for m, s in self.ground_truth.items()}


def build_dataset(seed: int = 7) -> list[Conversation]:
    rng = np.random.default_rng(seed)
    convs, cid = [], 0
    families = ["family-a", "family-b", "family-c"]
    for domain, scenarios in SCENARIOS.items():
        for si, (template, tool) in enumerate(scenarios):
            city, city2 = CITIES[si]
            question = template.format(city=city, city2=city2)
            for vi, variant in enumerate(("excellent", "average", "bad")):
                for ui, user_type in enumerate(("normal", "ambiguous")):
                    gt = {}
                    for m in METRICS:
                        mean, spread = PROFILES[variant][m]
                        if user_type == "ambiguous":
                            mean -= 0.25  # ambiguous users are harder to resolve
                        gt[m] = int(np.clip(round(rng.normal(mean, spread)), 1, 5))
                    turns = [
                        {"role": "user", "text": question if user_type == "normal"
                         else question.split(" in ")[0] + " there? (vague referent)"},
                        {"role": "agent", "text": f"[{variant} agent response; defect: {DEFECTS[variant]}"
                         + (f"; tool: {tool}" if tool else "") + "]"},
                    ]
                    convs.append(Conversation(cid, domain, template, variant, user_type,
                                              families[(si + vi + ui) % 3], turns, gt))
                    cid += 1
    return convs
