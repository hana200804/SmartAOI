"""Evaluate inspection outputs against the recipe's decision rules."""

from collections import Counter
from collections.abc import Set
from math import isfinite

from core.errors import ErrorCode
from core.models import Decision, Defect, InspectorOutput, Verdict
from core.recipe import DecisionRules


def defect_threshold(defect: Defect, rules: DecisionRules) -> float:
    """Return the minimum confidence for keeping a defect of this type."""
    override = rules.per_type.get(defect.defect_type)
    if override is not None and override.min_confidence is not None:
        return override.min_confidence
    return rules.ignore_below


def defect_fail_threshold(defect: Defect, rules: DecisionRules) -> float:
    """Return the confidence needed to confirm a finding from this source."""
    return rules.per_source_fail_confidence.get(defect.source, rules.fail_confidence)


def _invalid_score(output: InspectorOutput) -> str | None:
    score = output.anomaly_score
    if score is not None and (not isfinite(score) or score < 0):
        return f"anomaly_score={score}"
    for defect in output.defects:
        if not (0 <= defect.confidence <= 1):
            return f"{defect.defect_type} confidence={defect.confidence}"
    return None


class DecisionEngine:
    def decide(
        self,
        outputs: list[InspectorOutput],
        rules: DecisionRules,
        *,
        required: Set[str] = frozenset(),
        critical_rois: Set[str] = frozenset(),
        serial_number: str | None = None,
    ) -> Decision:
        errors: list[tuple[str, int]] = []
        for output in outputs:
            invalid = _invalid_score(output)
            if invalid is not None:
                errors.append(
                    (
                        f"INVALID_SCORE: {output.inspector} {invalid}",
                        output.error_code or ErrorCode.MODEL_INFERENCE_FAILED,
                    )
                )
            elif not output.ok:
                errors.append(
                    (
                        f"SYSTEM_ERROR: {output.inspector}: {output.error or 'unknown error'}",
                        output.error_code,
                    )
                )
        if errors:
            return Decision(
                Verdict.FAIL if rules.on_system_error == "FAIL" else Verdict.REVIEW,
                [reason for reason, _ in errors],
                next((code for _, code in errors if code), 0),
            )

        missing = required - {output.inspector for output in outputs}
        if missing:
            return Decision(
                Verdict(rules.on_missing_inspector),
                [f"MISSING_INSPECTOR: {name}" for name in sorted(missing)],
            )

        fail: list[str] = []
        review: list[str] = []
        confirmed: Counter[str] = Counter()
        for output in outputs:
            for defect in output.defects:
                if defect.confidence < defect_threshold(defect, rules):
                    continue
                kind = defect.defect_type
                description = f"{kind} conf={defect.confidence:.2f}"
                if defect.roi_name is not None:
                    description += f" roi={defect.roi_name}"
                if defect.confidence < defect_fail_threshold(defect, rules):
                    review.append(f"LOW_CONFIDENCE: {description}")
                    continue

                confirmed[kind] += 1
                override = rules.per_type.get(kind)
                if (
                    kind in rules.critical_defect_types
                    or (override is not None and override.critical)
                    or defect.roi_name in critical_rois
                ):
                    fail.append(f"CRITICAL_DEFECT: {description}")
                area_limit = rules.max_defect_area_px
                if override is not None and override.max_area_px is not None:
                    area_limit = override.max_area_px
                if area_limit is not None and defect.effective_area > area_limit:
                    fail.append(
                        f"DEFECT_AREA: {description} area={defect.effective_area} exceeds {area_limit}"
                    )

            score = output.anomaly_score
            if score is not None:
                if score >= rules.anomaly_fail_threshold:
                    fail.append(f"ANOMALY_FAIL: {output.inspector} score={score:.3f}")
                elif score >= rules.anomaly_review_threshold:
                    review.append(f"ANOMALY_REVIEW: {output.inspector} score={score:.3f}")

        count = confirmed.total()
        if count > rules.max_defect_count:
            fail.append(f"DEFECT_COUNT: {count} confirmed defects exceed {rules.max_defect_count}")
        for kind, count in confirmed.items():
            override = rules.per_type.get(kind)
            if override is not None and override.max_count is not None and count > override.max_count:
                fail.append(f"DEFECT_TYPE_COUNT: {kind} count={count} exceeds {override.max_count}")

        if rules.require_serial and not (serial_number and serial_number.strip()):
            review.append("MISSING_SERIAL: No serial number was read")

        if fail:
            return Decision(Verdict.FAIL, fail + review)
        if review:
            return Decision(Verdict.REVIEW, review)
        return Decision(Verdict.PASS, [])
