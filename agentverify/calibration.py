"""How well a judge tells broken runs from unbroken ones: ``calibrate_judge``.

Give it pairs of runs whose answer is known (an unbroken run, and the same run with a fault put in, as ``mutate_cassette`` makes them) and the judge as a function. It reports how often the judge flags the unbroken runs (false flags), how often it flags the broken ones (recall), and the paired discrimination: the share of pairs where it flagged only the broken run, less the share where it flagged only the unbroken one. Each by the kind of fault, by what the judge was shown, and by whether the fault changed the answer. With people's verdicts on the same runs, Cohen's kappa between them and the judge.

agentverify does not judge: the judge is your function, and it may call any model. With ``judge_cassettes=``, each of its calls is recorded once and replayed after, so the calibration reruns in CI without a model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union

from agentverify.stats import cohen_kappa, wilson


@dataclass
class JudgePair:
    """An unbroken run and the same run with a fault in it, as the judge is shown them.

    Args:
        original: What the judge gets for the unbroken run (an ``ExecutionResult``, a text, anything your judge takes).
        mutated: The same for the run with the fault.
        kind: The kind of fault (the ``ToolResultMutation`` name).
        shown: What the judge was shown: ``"answer"`` (the final answer only) or ``"trajectory"`` (the path too).
        answer_changed: Whether the fault changed the final answer (``False`` for a replayed mutated cassette, ``None`` when not known).
        human_original / human_mutated: A person's verdict on each run, ``True`` for flagged (a thumbs-down), when there is one.
    """

    original: Any
    mutated: Any
    kind: str = "fault"
    shown: str = "trajectory"
    answer_changed: Optional[bool] = None
    human_original: Optional[bool] = None
    human_mutated: Optional[bool] = None


@dataclass
class Rates:
    """The judge's verdicts on a group of pairs; with ``repeats``, each call counts."""

    pairs: int = 0
    observations: int = 0
    original_flagged: int = 0
    mutated_flagged: int = 0
    only_mutated: int = 0
    only_original: int = 0

    def add(self, original: bool, mutated: bool) -> None:
        self.observations += 1
        self.original_flagged += original
        self.mutated_flagged += mutated
        self.only_mutated += mutated and not original
        self.only_original += original and not mutated

    @property
    def false_flag_rate(self) -> float:
        return self.original_flagged / self.observations if self.observations else 0.0

    @property
    def recall(self) -> float:
        return self.mutated_flagged / self.observations if self.observations else 0.0

    @property
    def discrimination(self) -> float:
        return (self.only_mutated - self.only_original) / self.observations if self.observations else 0.0

    def to_dict(self) -> dict[str, Any]:
        n = self.observations
        return {
            "pairs": self.pairs,
            "observations": n,
            "false_flag_rate": round(self.false_flag_rate, 4),
            "false_flag_interval": [round(v, 4) for v in wilson(self.original_flagged, n)],
            "recall": round(self.recall, 4),
            "recall_interval": [round(v, 4) for v in wilson(self.mutated_flagged, n)],
            "discrimination": round(self.discrimination, 4),
            "only_mutated_interval": [round(v, 4) for v in wilson(self.only_mutated, n)],
            "only_original_interval": [round(v, 4) for v in wilson(self.only_original, n)],
        }


@dataclass
class CalibrationReport:
    """What ``calibrate_judge`` found; ``to_dict()`` for a file, ``str()`` for a table."""

    overall: Rates
    by_kind: dict[str, Rates]
    by_shown: dict[str, Rates]
    by_answer_changed: dict[str, Rates]
    kappa: Optional[float]
    human_observations: int
    calls: int
    input_tokens: int = 0
    output_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall": self.overall.to_dict(),
            "by_kind": {k: v.to_dict() for k, v in self.by_kind.items()},
            "by_shown": {k: v.to_dict() for k, v in self.by_shown.items()},
            "by_answer_changed": {k: v.to_dict() for k, v in self.by_answer_changed.items()},
            "kappa": None if self.kappa is None else round(self.kappa, 4),
            "human_observations": self.human_observations,
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
        }

    def __str__(self) -> str:
        lines = [f"{'group':<32} {'pairs':>5} {'false flags':>11} {'recall':>7} {'discrimination':>14}"]
        groups = [("all", self.overall)]
        groups += [(f"kind={k}", v) for k, v in self.by_kind.items()]
        groups += [(f"shown={k}", v) for k, v in self.by_shown.items()]
        groups += [(f"answer_changed={k}", v) for k, v in self.by_answer_changed.items()]
        for name, rates in groups:
            lines.append(f"{name:<32} {rates.pairs:>5} {rates.false_flag_rate:>11.0%} {rates.recall:>7.0%} {rates.discrimination:>+14.0%}")
        if self.kappa is not None:
            lines.append(f"Cohen's kappa with people: {self.kappa:.2f} ({self.human_observations} verdicts)")
        lines.append(f"judge calls: {self.calls}")
        return "\n".join(lines)


def calibrate_judge(
    pairs: Sequence[JudgePair],
    judge: Callable[[Any], bool],
    repeats: int = 1,
    max_calls: Optional[int] = None,
    judge_cassettes: Union[str, Path, None] = None,
    judge_provider: str = "openai",
    before_write: Optional[Callable[[dict[str, Any]], None]] = None,
) -> CalibrationReport:
    """Call *judge* on both runs of every pair (*repeats* times each) and measure how well it tells them apart.

    Args:
        pairs: The pairs of runs, unbroken and broken.
        judge: Takes what a ``JudgePair`` holds for one run and returns ``True`` when it flags the run (a problem found).
        repeats: How many times to ask about each run; every answer counts.
        max_calls: The most judge calls allowed; more raises ``ValueError`` before any call.
        judge_cassettes: A directory to record each judge call in (``pair-<i>-<original|mutated>-<repeat>.yaml``), and to replay it from after.
        judge_provider: The provider of the judge's model, for those cassettes.
        before_write: Given a copy of each judge cassette before it is written, as for a recording; raising stops the write.
    """
    if repeats < 1:
        raise ValueError(f"repeats must be at least 1, got {repeats}")
    needed = len(pairs) * 2 * repeats
    if max_calls is not None and needed > max_calls:
        raise ValueError(f"calibrate_judge needs {needed} judge calls ({len(pairs)} pairs x 2 runs x {repeats}), more than max_calls={max_calls}")
    tokens = [0, 0]

    def ask(subject: Any, name: str) -> bool:
        if judge_cassettes is None:
            return bool(judge(subject))
        from agentverify.cassette.recorder import CassetteMode, LLMCassetteRecorder

        with LLMCassetteRecorder(Path(judge_cassettes) / f"{name}.yaml", mode=CassetteMode.RECORD_MISSING, provider=judge_provider, before_write=before_write) as rec:
            flagged = bool(judge(subject))
        for _, response in rec._interactions:
            if response.token_usage is not None:
                tokens[0] += response.token_usage.input_tokens
                tokens[1] += response.token_usage.output_tokens
        return flagged

    overall = Rates()
    groups: dict[str, dict[str, Rates]] = {"kind": {}, "shown": {}, "answer_changed": {}}
    judge_verdicts: list[bool] = []
    human_verdicts: list[bool] = []
    for index, pair in enumerate(pairs):
        keys = {"kind": pair.kind, "shown": pair.shown, "answer_changed": "unknown" if pair.answer_changed is None else str(pair.answer_changed).lower()}
        members = [overall] + [groups[g].setdefault(k, Rates()) for g, k in keys.items()]
        for rates in members:
            rates.pairs += 1
        for repeat in range(repeats):
            original = ask(pair.original, f"pair-{index}-original-{repeat}")
            mutated = ask(pair.mutated, f"pair-{index}-mutated-{repeat}")
            for rates in members:
                rates.add(original, mutated)
            for verdict, human in ((original, pair.human_original), (mutated, pair.human_mutated)):
                if human is not None:
                    judge_verdicts.append(verdict)
                    human_verdicts.append(bool(human))
    return CalibrationReport(
        overall=overall,
        by_kind=groups["kind"],
        by_shown=groups["shown"],
        by_answer_changed=groups["answer_changed"],
        kappa=cohen_kappa(judge_verdicts, human_verdicts) if judge_verdicts else None,
        human_observations=len(judge_verdicts),
        calls=needed,
        input_tokens=tokens[0],
        output_tokens=tokens[1],
    )
