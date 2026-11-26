"""Exercise each rule and fail-safe precedence."""

import random
from pathlib import Path

import pytest

from core.decision_engine import DecisionEngine
from core.errors import ErrorCode
from core.models import BBox, Defect, DefectSource, InspectorOutput, Verdict
from core.recipe import DecisionRules, Recipe, TypeRule
from core.recipe_manager import RecipeManager


def _defect(kind: str = "mark", confidence: float = 0.60, *, roi: str | None = None) -> Defect:
    return Defect(kind, confidence, BBox(0, 0, 2, 3), DefectSource.GOLDEN, roi_name=roi)


@pytest.mark.parametrize(
    ("defects", "score", "rules", "serial", "verdict", "prefix"),
    [
        ([_defect(confidence=0.24)], None, DecisionRules(), None, Verdict.PASS, None),
        ([_defect("short")], None, DecisionRules(max_defect_count=1), None, Verdict.FAIL, "CRITICAL_DEFECT"),
        (
            [_defect()],
            None,
            DecisionRules(max_defect_area_px=5, max_defect_count=1),
            None,
            Verdict.FAIL,
            "DEFECT_AREA",
        ),
        (
            [_defect()],
            None,
            DecisionRules(max_defect_area_px=6, max_defect_count=1),
            None,
            Verdict.PASS,
            None,
        ),
        ([_defect(), _defect()], None, DecisionRules(max_defect_count=1), None, Verdict.FAIL, "DEFECT_COUNT"),
        ([], 0.60, DecisionRules(), None, Verdict.FAIL, "ANOMALY_FAIL"),
        ([], 1.5, DecisionRules(), None, Verdict.FAIL, "ANOMALY_FAIL"),
        ([_defect(confidence=0.25)], None, DecisionRules(), None, Verdict.REVIEW, "LOW_CONFIDENCE"),
        ([], 0.40, DecisionRules(), None, Verdict.REVIEW, "ANOMALY_REVIEW"),
        ([], 0.399, DecisionRules(), None, Verdict.PASS, None),
        ([], None, DecisionRules(require_serial=True), " ", Verdict.REVIEW, "MISSING_SERIAL"),
        ([], None, DecisionRules(require_serial=True), "S-01", Verdict.PASS, None),
    ],
)
def test_decision_rows(
    defects: list[Defect],
    score: float | None,
    rules: DecisionRules,
    serial: str | None,
    verdict: Verdict,
    prefix: str | None,
) -> None:
    decision = DecisionEngine().decide(
        [InspectorOutput("golden", True, defects, score)], rules, serial_number=serial
    )
    assert decision.verdict == verdict
    assert decision.reasons == [] if prefix is None else decision.reasons[0].startswith(f"{prefix}:")


@pytest.mark.parametrize("policy", ["REVIEW", "FAIL"])
def test_system_error_overrides_fail_and_missing(policy: str) -> None:
    outputs = [
        InspectorOutput("golden", True, [_defect("short")]),
        InspectorOutput("camera", False, error="Lost frame"),
        InspectorOutput("detector", False, error="Missing model", error_code=ErrorCode.MODEL_NOT_FOUND),
        InspectorOutput("ocr", False, error="Timeout", error_code=ErrorCode.INTERNAL),
    ]
    decision = DecisionEngine().decide(outputs, DecisionRules(on_system_error=policy), required={"anomaly"})
    assert decision.verdict == Verdict(policy)
    assert decision.error_code == ErrorCode.MODEL_NOT_FOUND
    assert decision.reasons == [
        "SYSTEM_ERROR: camera: Lost frame",
        "SYSTEM_ERROR: detector: Missing model",
        "SYSTEM_ERROR: ocr: Timeout",
    ]


@pytest.mark.parametrize("policy", ["REVIEW", "FAIL"])
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("anomaly_score", float("nan")),
        ("anomaly_score", float("inf")),
        ("anomaly_score", -float("inf")),
        ("anomaly_score", -0.1),
        ("confidence", float("nan")),
        ("confidence", float("inf")),
        ("confidence", -float("inf")),
        ("confidence", 1.5),
        ("confidence", -0.1),
    ],
)
def test_invalid_score_uses_system_error_policy(policy: str, field: str, value: float) -> None:
    output = InspectorOutput("anomaly", ok=True)
    if field == "anomaly_score":
        output.anomaly_score = value
    else:
        output.defects = [_defect(), _defect(confidence=value)]

    decision = DecisionEngine().decide([output], DecisionRules(on_system_error=policy), required={"anomaly"})

    assert decision.verdict == Verdict(policy)
    assert decision.error_code == ErrorCode.MODEL_INFERENCE_FAILED
    assert decision.reasons[0].startswith("INVALID_SCORE: anomaly ")
    assert field in decision.reasons[0]


@pytest.mark.parametrize("ok", [True, False])
def test_invalid_score_preserves_output_error_and_overrides_missing_and_fail(ok: bool) -> None:
    outputs = [
        InspectorOutput("camera", False, error="Lost frame"),
        InspectorOutput("golden", True, [_defect("short")]),
        InspectorOutput("anomaly", ok, anomaly_score=float("nan"), error_code=ErrorCode.INTERNAL),
        InspectorOutput("ocr", False, error="Timeout", error_code=ErrorCode.SERIAL_NOT_READ),
    ]
    rules = DecisionRules(on_system_error="REVIEW", on_missing_inspector="FAIL")
    decision = DecisionEngine().decide(outputs, rules, required={"detector"})

    assert decision.verdict == Verdict.REVIEW
    assert decision.error_code == ErrorCode.INTERNAL
    assert [reason.split(":")[0] for reason in decision.reasons] == [
        "SYSTEM_ERROR",
        "INVALID_SCORE",
        "SYSTEM_ERROR",
    ]


@pytest.mark.parametrize("policy", ["REVIEW", "FAIL"])
def test_missing_required_inspector_overrides_defects(policy: str) -> None:
    decision = DecisionEngine().decide(
        [InspectorOutput("golden", True, [_defect("short")])],
        DecisionRules(on_missing_inspector=policy),
        required={"ocr", "anomaly", "golden"},
    )
    assert decision.verdict == Verdict(policy)
    assert decision.reasons == ["MISSING_INSPECTOR: anomaly", "MISSING_INSPECTOR: ocr"]


def test_fail_beats_review_and_keeps_both_reasons() -> None:
    outputs = [InspectorOutput("golden", True, [_defect(confidence=0.3), _defect("short")])]
    decision = DecisionEngine().decide(outputs, DecisionRules(require_serial=True, max_defect_count=1))
    assert decision.verdict == Verdict.FAIL
    assert [reason.split(":")[0] for reason in decision.reasons] == [
        "CRITICAL_DEFECT",
        "LOW_CONFIDENCE",
        "MISSING_SERIAL",
    ]


def test_critical_roi() -> None:
    outputs = [InspectorOutput("golden", True, [_defect(roi="U1")])]
    decision = DecisionEngine().decide(outputs, DecisionRules(max_defect_count=1), critical_rois={"U1"})
    assert decision.verdict == Verdict.FAIL
    assert decision.reasons == ["CRITICAL_DEFECT: mark conf=0.60 roi=U1"]


def test_per_type_overrides() -> None:
    rules = DecisionRules(
        max_defect_area_px=5,
        max_defect_count=10,
        per_type={
            "mark": TypeRule(min_confidence=0.55, max_area_px=6, max_count=1),
            "dust": TypeRule(min_confidence=0.10),
            "scratch": TypeRule(critical=True),
        },
    )
    outputs = [
        InspectorOutput(
            "golden",
            True,
            [
                _defect(confidence=0.4),
                _defect(),
                _defect(),
                _defect("dust", 0.15),
                _defect("scratch"),
            ],
        )
    ]
    decision = DecisionEngine().decide(outputs, rules)
    assert decision.verdict == Verdict.FAIL
    assert [reason.split(":")[0] for reason in decision.reasons] == [
        "CRITICAL_DEFECT",
        "DEFECT_AREA",
        "DEFECT_TYPE_COUNT",
        "LOW_CONFIDENCE",
    ]
    assert "dust" in decision.reasons[-1]


def test_empty_outputs_without_required_inspectors_pass() -> None:
    assert DecisionEngine().decide([], DecisionRules()).verdict is Verdict.PASS


def test_global_count_includes_types_with_their_own_limit() -> None:
    rules = DecisionRules(max_defect_count=1, per_type={"mark": TypeRule(max_count=1)})
    output = InspectorOutput("golden", True, [_defect("mark")])
    assert DecisionEngine().decide([output], rules).verdict is Verdict.PASS
    output.defects.append(_defect("dust"))
    assert DecisionEngine().decide([output], rules).reasons == [
        "DEFECT_COUNT: 2 confirmed defects exceed 1",
    ]


@pytest.mark.parametrize("source", [DefectSource.DETECTOR, DefectSource.GOLDEN])
@pytest.mark.parametrize(
    ("confidence", "verdict"),
    [(0.24, Verdict.PASS), (0.25, Verdict.REVIEW), (0.59, Verdict.REVIEW), (0.60, Verdict.FAIL)],
)
def test_legacy_recipe_keeps_global_thresholds(
    source: DefectSource, confidence: float, verdict: Verdict
) -> None:
    recipe = Recipe.model_validate({"name": "legacy", "inspectors": {"detector": True}})
    assert recipe.rules.per_source_fail_confidence == {}
    defect = Defect("open", confidence, BBox(0, 0, 2, 3), source)
    assert (
        DecisionEngine().decide([InspectorOutput(source.value, True, [defect])], recipe.rules).verdict
        == verdict
    )


@pytest.mark.parametrize("kind", ["open", "short", "mousebite", "spur", "spurious_copper", "pin_hole"])
@pytest.mark.parametrize(
    ("confidence", "verdict"), [(0.60, Verdict.REVIEW), (0.7999, Verdict.REVIEW), (0.80, Verdict.FAIL)]
)
def test_deeppcb_detector_threshold(kind: str, confidence: float, verdict: Verdict) -> None:
    recipe = RecipeManager(Path("configs/recipes")).load("deeppcb_golden_yolo")
    defect = Defect(kind, confidence, BBox(0, 0, 2, 3), DefectSource.DETECTOR)
    outputs = [InspectorOutput("golden", True), InspectorOutput("detector", True, [defect])]
    assert DecisionEngine().decide(outputs, recipe.rules, required={"golden", "detector"}).verdict == verdict


def test_detector_review_cannot_override_a_golden_fail() -> None:
    recipe = RecipeManager(Path("configs/recipes")).load("deeppcb_golden_yolo")
    # Use the same class and confidence to isolate the source override.
    golden = _defect("short", 0.60)
    detected = Defect("short", 0.60, golden.bbox, DefectSource.DETECTOR)
    outputs = [InspectorOutput("golden", True, [golden]), InspectorOutput("detector", True, [detected])]
    decision = DecisionEngine().decide(outputs, recipe.rules, required={"golden", "detector"})
    assert decision.verdict == Verdict.FAIL
    assert decision.reasons == [
        "CRITICAL_DEFECT: short conf=0.60",
        "DEFECT_COUNT: 1 confirmed defects exceed 0",
        "LOW_CONFIDENCE: short conf=0.60",
    ]


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("policy", ["REVIEW", "FAIL"])
@pytest.mark.parametrize("malfunction", ["failed_output", "anomaly_score", "confidence"])
def test_any_malfunction_prevents_pass(seed: int, policy: str, malfunction: str) -> None:
    rng = random.Random(seed)
    outputs = [
        InspectorOutput(str(i), True, [_defect(confidence=rng.random())], rng.random())
        for i in range(rng.randrange(1, 8))
    ]
    broken = rng.choice(outputs)
    nonfinite = rng.choice([float("nan"), float("inf"), -float("inf")])
    match malfunction:
        case "failed_output":
            broken.ok = False
        case "anomaly_score":
            broken.anomaly_score = nonfinite
        case "confidence":
            broken.defects[0].confidence = nonfinite
    required = {"missing"} if rng.choice([True, False]) else set()
    decision = DecisionEngine().decide(outputs, DecisionRules(on_system_error=policy), required=required)
    assert decision.verdict == Verdict(policy)
    if malfunction != "failed_output":
        assert decision.error_code == ErrorCode.MODEL_INFERENCE_FAILED
