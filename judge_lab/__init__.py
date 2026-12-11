"""LLM Judge Reliability Lab.

A tiny-scale rebuild of Microsoft Foundry's study "Evaluating AI Agents:
Can LLM-as-a-Judge Evaluators Be Trusted?" (Jan 2026).

IMPORTANT HONESTY NOTE: this environment has no LLM API access and no local
models, so the judges here are SIMULATED. They are parameterized stochastic
models of the failure modes Microsoft measured (temperature-0 sampling noise,
leniency/severity "scoring personalities", self-bias, metric-dependent
accuracy). Nothing in this repo is a measurement of a real LLM. The value is
the reliability methodology: dataset design, repeatability / agreement /
alignment statistics, and mitigation evaluation. Swap `SimulatedJudge` for a
real API-backed judge (same interface) to run it for real.
"""
