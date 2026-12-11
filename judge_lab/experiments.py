"""The five experiments, mirroring Microsoft's study design.

1. Repeatability (self-consistency): same conversation judged REPEATS times
   at temperature 0 -> score variance + pass/fail flip rate.
2. Inter-judge agreement: pairwise Likert/binary agreement + Cohen's kappa,
   Fleiss' kappa across all judges.
3. Ground-truth alignment ("human parity" analog): accuracy vs known labels,
   objective vs nuanced metrics.
4. Self-bias: mean score for own-family vs other-family agents, by variant.
5. Mitigations: binary rubric, 3-judge ensemble majority, median-of-5 repeats.
"""
import itertools
import numpy as np

from .dataset import METRICS, OBJECTIVE, PASS_THRESHOLD, build_dataset
from .judges import JUDGES
from .stats import agreement_rate, bootstrap_ci, cohens_kappa, fleiss_kappa, flip_rate

REPEATS = 25


def collect(seed=42):
    """Run all judgments once; every experiment reads from this tensor.
    scores[judge][metric] = (n_convs, REPEATS) Likert array."""
    rng = np.random.default_rng(seed)
    convs = build_dataset()
    scores, binary = {}, {}
    for judge in JUDGES:
        scores[judge.name], binary[judge.name] = {}, {}
        for metric in METRICS:
            scores[judge.name][metric] = np.array(
                [[judge.score(c, metric, rng) for _ in range(REPEATS)] for c in convs])
            binary[judge.name][metric] = np.array(
                [[judge.score_binary(c, metric, rng) for _ in range(REPEATS)] for c in convs])
    return convs, scores, binary


def run_all(seed=42):
    convs, scores, binary = collect(seed)
    gt = {m: np.array([c.ground_truth[m] for c in convs]) for m in METRICS}
    gt_pass = {m: gt[m] >= PASS_THRESHOLD for m in METRICS}
    out = {"n_conversations": len(convs), "repeats": REPEATS,
           "judges": [j.name for j in JUDGES], "metrics": METRICS}

    # 1. Repeatability
    rep = {}
    for j in JUDGES:
        flips, variances = [], []
        for m in METRICS:
            s = scores[j.name][m]
            flips.append(flip_rate(s >= PASS_THRESHOLD))
            variances.append(float(s.var(axis=1).mean()))
        rep[j.name] = {"flip_rate": float(np.mean(flips)),
                       "mean_score_variance": float(np.mean(variances)),
                       "flip_rate_by_metric": dict(zip(METRICS, map(float, flips)))}
    out["repeatability"] = rep

    # 2. Inter-judge agreement (first judgment per judge, like a single eval run)
    pairs = {}
    for ja, jb in itertools.combinations(JUDGES, 2):
        lik, bin_, kap = [], [], []
        for m in METRICS:
            a, b = scores[ja.name][m][:, 0], scores[jb.name][m][:, 0]
            lik.append(agreement_rate(a, b))
            bin_.append(agreement_rate(a >= PASS_THRESHOLD, b >= PASS_THRESHOLD))
            kap.append(cohens_kappa(a >= PASS_THRESHOLD, b >= PASS_THRESHOLD))
        pairs[f"{ja.name} vs {jb.name}"] = {
            "likert_agreement": float(np.mean(lik)),
            "binary_agreement": float(np.mean(bin_)),
            "cohens_kappa_binary": float(np.mean(kap))}
    fleiss = {m: fleiss_kappa(np.stack(
        [scores[j.name][m][:, 0] >= PASS_THRESHOLD for j in JUDGES], axis=1))
        for m in METRICS}
    out["inter_judge"] = {"pairs": pairs,
                          "mean_binary_agreement": float(np.mean(
                              [p["binary_agreement"] for p in pairs.values()])),
                          "mean_likert_agreement": float(np.mean(
                              [p["likert_agreement"] for p in pairs.values()])),
                          "fleiss_kappa_by_metric": {k: float(v) for k, v in fleiss.items()}}

    # 3. Ground-truth alignment
    align = {}
    for m in METRICS:
        accs = [agreement_rate(scores[j.name][m][:, 0] >= PASS_THRESHOLD, gt_pass[m])
                for j in JUDGES]
        exact = [agreement_rate(scores[j.name][m][:, 0], gt[m]) for j in JUDGES]
        align[m] = {"binary_accuracy": float(np.mean(accs)),
                    "likert_exact_accuracy": float(np.mean(exact)),
                    "objective": m in OBJECTIVE}
    # bootstrap CI on overall binary accuracy (pooled judges x metrics, item=conv)
    pooled = np.stack([np.mean([scores[j.name][m][:, 0] >= PASS_THRESHOLD
                                 for j in JUDGES], axis=0) >= 0.5 for m in METRICS])
    truth = np.stack([gt_pass[m] for m in METRICS])
    correct = (pooled == truth).mean(axis=0)
    lo, hi = bootstrap_ci(lambda idx: float(correct[idx].mean()), len(convs))
    out["alignment"] = {"by_metric": align,
                        "objective_binary_accuracy": float(np.mean(
                            [align[m]["binary_accuracy"] for m in METRICS if m in OBJECTIVE])),
                        "nuanced_binary_accuracy": float(np.mean(
                            [align[m]["binary_accuracy"] for m in METRICS if m not in OBJECTIVE])),
                        "ensemble_accuracy_ci95": [lo, hi]}

    # 4. Self-bias: mean score own-family minus other-family, within variant
    sb = {}
    for j in JUDGES:
        diffs = []
        for variant in ("excellent", "average", "bad"):
            own = [i for i, c in enumerate(convs)
                   if c.agent_family == j.family and c.variant == variant]
            other = [i for i, c in enumerate(convs)
                     if c.agent_family != j.family and c.variant == variant]
            for m in METRICS:
                diffs.append(scores[j.name][m][own].mean() - scores[j.name][m][other].mean())
        sb[j.name] = float(np.mean(diffs))
    out["self_bias_likert_points"] = sb

    # 5. Mitigations (binary accuracy vs ground truth, pooled metrics)
    def acc(pred_by_metric):
        return float(np.mean([agreement_rate(pred_by_metric[m], gt_pass[m]) for m in METRICS]))

    single = {m: scores[JUDGES[0].name][m][:, 0] >= PASS_THRESHOLD for m in METRICS}
    binary_rubric = {m: np.mean([binary[j.name][m][:, 0] for j in JUDGES], axis=0) >= 0.5
                     for m in METRICS}
    ensemble = {m: np.mean([scores[j.name][m][:, 0] >= PASS_THRESHOLD
                            for j in JUDGES], axis=0) >= 0.5 for m in METRICS}
    median5 = {m: np.median(scores[JUDGES[0].name][m][:, :5], axis=1) >= PASS_THRESHOLD
               for m in METRICS}
    combo = {m: np.mean([np.median(scores[j.name][m][:, :5], axis=1) >= PASS_THRESHOLD
                         for j in JUDGES], axis=0) >= 0.5 for m in METRICS}
    out["mitigations_binary_accuracy"] = {
        "single_judge_single_run": acc(single),
        "binary_rubric_ensemble": acc(binary_rubric),
        "likert_ensemble_majority": acc(ensemble),
        "median_of_5_repeats": acc(median5),
        "ensemble_plus_median5": acc(combo),
    }
    # flip rate under median-of-5 (stability gain), judge A
    flips_single = np.mean([flip_rate(scores[JUDGES[0].name][m] >= PASS_THRESHOLD)
                            for m in METRICS])
    rng = np.random.default_rng(1)
    med_flips = []
    for m in METRICS:
        s = scores[JUDGES[0].name][m]
        boot = np.array([[np.median(s[i, rng.integers(0, REPEATS, 5)]) >= PASS_THRESHOLD
                          for _ in range(50)] for i in range(len(convs))])
        med_flips.append(flip_rate(boot))
    out["mitigations_flip_rate"] = {"single_run": float(flips_single),
                                    "median_of_5": float(np.mean(med_flips))}
    return out, convs, scores
