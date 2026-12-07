"""Configurable privacy masking, redaction, and deterministic document-scoped pseudonyms."""

from backend.schemas.privacy import (
    MaskingRule,
    MaskingStrategy,
    PrivacyDetection,
    PrivacyReviewStatus,
)


class PrivacyMasker:
    """Applies masking strategies over resolved non-overlapping spans while keeping offsets valid."""

    def mask_block_text(
        self,
        *,
        text: str,
        detections: list[PrivacyDetection],
        masking_rules: dict[str, MaskingRule],
        pseudonym_lookup: dict[str, str],
        entity_counters: dict[str, int],
        include_pending: bool = True,
        strategy_overrides: dict[str, MaskingStrategy] | None = None,
    ) -> tuple[str, int, dict[str, str]]:
        """Mask approved (and optionally pending) detections right-to-left to preserve offsets."""
        masked_text, count, used_strategies, _ = self.mask_block_text_with_mappings(
            text=text,
            detections=detections,
            masking_rules=masking_rules,
            pseudonym_lookup=pseudonym_lookup,
            entity_counters=entity_counters,
            include_pending=include_pending,
            strategy_overrides=strategy_overrides,
        )
        return masked_text, count, used_strategies

    def mask_block_text_with_mappings(
        self,
        *,
        text: str,
        detections: list[PrivacyDetection],
        masking_rules: dict[str, MaskingRule],
        pseudonym_lookup: dict[str, str],
        entity_counters: dict[str, int],
        include_pending: bool = True,
        strategy_overrides: dict[str, MaskingStrategy] | None = None,
    ) -> tuple[str, int, dict[str, str], list[dict[str, str]]]:
        """Mask selected spans and return reversible placeholder->original mapping entries."""
        if not text or not detections:
            return text, 0, {}, []

        overrides = strategy_overrides or {}
        applicable: list[tuple[PrivacyDetection, MaskingStrategy, str | None]] = []

        for det in detections:
            if det.review_status == PrivacyReviewStatus.REJECTED:
                continue
            if det.review_status == PrivacyReviewStatus.PENDING and not include_pending:
                continue
            if det.start_offset < 0 or det.end_offset > len(text) or det.end_offset <= det.start_offset:
                continue

            rule = masking_rules.get(det.entity_type)
            if rule is not None and not rule.enabled and det.entity_type not in overrides:
                continue

            strategy = overrides.get(
                det.entity_type,
                rule.strategy if rule is not None else MaskingStrategy.PLACEHOLDER,
            )
            if strategy == MaskingStrategy.RETAIN:
                continue
            if rule is not None and det.confidence_score < rule.min_confidence and det.review_status != PrivacyReviewStatus.APPROVED:
                continue

            custom_label = rule.custom_label if rule is not None else None
            applicable.append((det, strategy, custom_label))

        if not applicable:
            return text, 0, {}, []

        # Deduplicate/filter overlaps defensively sorted left-to-right first, then apply right-to-left
        applicable.sort(key=lambda item: (item[0].start_offset, -item[0].end_offset))
        non_overlapping: list[tuple[PrivacyDetection, MaskingStrategy, str | None]] = []
        last_end = -1
        for item in applicable:
            if item[0].start_offset >= last_end:
                non_overlapping.append(item)
                last_end = item[0].end_offset

        # Assign deterministic placeholders in reading order and record reversible mappings
        replacements: list[tuple[int, int, str]] = []
        mapping_entries: list[dict[str, str]] = []
        used_strategies: dict[str, str] = {}
        for det, strategy, custom_label in non_overlapping:
            label = (custom_label or det.entity_type).upper()
            if strategy == MaskingStrategy.REDACT:
                token = "[REDACTED]"
            elif strategy == MaskingStrategy.PSEUDONYM:
                cache_key = f"{label}::{det.value_hash}"
                if cache_key not in pseudonym_lookup:
                    next_idx = entity_counters.get(label, 0) + 1
                    entity_counters[label] = next_idx
                    pseudonym_lookup[cache_key] = f"[{label}_{next_idx}]"
                token = pseudonym_lookup[cache_key]
            else:
                token = f"[{label}]"

            used_strategies[det.entity_type] = strategy.value
            replacements.append((det.start_offset, det.end_offset, token))
            if strategy != MaskingStrategy.REDACT:
                mapping_entries.append(
                    {
                        "token": token,
                        "original": text[det.start_offset : det.end_offset],
                        "entity_type": det.entity_type,
                        "detection_id": det.detection_id,
                    }
                )

        # Apply replacements from end to start so earlier offsets remain exact
        result = text
        for start, end, token in reversed(replacements):
            result = result[:start] + token + result[end:]

        return result, len(replacements), used_strategies, mapping_entries

    @staticmethod
    def restore_text(
        text: str,
        mapping_entries: list[dict[str, str]],
    ) -> tuple[str, int]:
        """Restore anonymized placeholder tokens back to original text without touching unrelated text."""
        if not text or not mapping_entries:
            return text, 0

        originals_by_token: dict[str, set[str]] = {}
        for entry in mapping_entries:
            originals_by_token.setdefault(entry["token"], set()).add(entry["original"])

        restored = text
        restored_count = 0
        handled_unique_tokens: set[str] = set()
        for entry in mapping_entries:
            token = entry["token"]
            original = entry["original"]
            if token not in restored:
                continue
            if len(originals_by_token[token]) == 1:
                if token in handled_unique_tokens:
                    continue
                occurrences = restored.count(token)
                restored = restored.replace(token, original)
                restored_count += occurrences
                handled_unique_tokens.add(token)
            else:
                restored = restored.replace(token, original, 1)
                restored_count += 1

        return restored, restored_count
