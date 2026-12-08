"""Versioned reward eligibility for persisted Discovery evidence."""

POLICY = "discovery-model-acceptance-v1"
MIN_DETECTOR_CONFIDENCE = 0.85
MIN_FUSION_CONFIDENCE = 0.9581167520016993
MIN_WHOLE_CONFIDENCE = 0.9604942471653967

# New versions get a new policy ID. Previously opened submissions keep their policy.
CREATE_CANDIDATE_VIEW = f"""CREATE VIEW observation_automatic_candidates AS
    SELECT a.request_id, s.user_id, s.automatic_policy AS policy
    FROM identification_animals AS a
    JOIN identification_sessions AS s ON s.id = a.submission_id
    WHERE s.scope = 'v2-discovery:real' AND s.automatic_policy = '{POLICY}'
      AND s.accepted_detections = 1 AND json_array_length(s.detection_errors) = 0
      AND s.whole_error IS NULL AND a.classification_error IS NULL
      AND s.retention_resolved = 1 AND s.image_ref IS NOT NULL AND a.event IS NOT NULL
      AND a.detector_confidence >= {MIN_DETECTOR_CONFIDENCE}
      AND json_extract(a.localized_evidence, '$.scope') = 'localized'
      AND json_extract(a.localized_evidence, '$.source') = 'fusion'
      AND json_type(a.localized_evidence, '$.disagreement') = 'false'
      AND json_type(a.localized_evidence, '$.review_reasons') = 'array'
      AND json_array_length(a.localized_evidence, '$.review_reasons') = 0
      AND json_type(a.localized_evidence, '$.classification.primary.confidence') IN ('real', 'integer')
      AND json_extract(a.localized_evidence, '$.classification.primary.confidence') >= {MIN_FUSION_CONFIDENCE}
      AND json_extract(s.whole_evidence, '$.source') = 'full_image'
      AND json_type(s.whole_evidence, '$.classification.primary.confidence') IN ('real', 'integer')
      AND json_extract(s.whole_evidence, '$.classification.primary.confidence') >= {MIN_WHOLE_CONFIDENCE}
      AND json_extract(s.whole_evidence, '$.classification.primary.class_id') =
          json_extract(a.localized_evidence, '$.classification.primary.class_id')"""
