"""Separate reply validity from untrained follow-up novelty; no API/model imports."""


def classify(row, gate):
    transport = (row.get('production_request_outcome') == 'ok'
                 and row.get('actual_live_calls') == 1
                 and row.get('sdk_delegate_invocations') == 1)
    stop = row.get('valid_stop') is True
    admission = (transport and not row.get('error_type') and not row.get('pre_http_guard_error')
        and not row.get('additional_role_requested') and row.get('terminal_admission_failure') is None
        and row.get('raw_rejections') == 0 and row.get('max_batch_obeyed') is True
        and row.get('parent_capabilities_source_bound') is True
        and (row.get('citations_bound') is True or stop))
    numeric = gate.get('status') == 'PASS' and gate.get('fresh_feedback_checked') is True
    novelty = row.get('no_pending_duplicates') is True and row.get('no_measured_duplicates') is True
    # Follow-up novelty does not invalidate a successful numeric-feedback
    # exchange. This stage never schedules any returned recipe. Require an
    # exact ordinary novelty failure; every semantic/transport guard stays on.
    novelty_known = (isinstance(row.get('no_pending_duplicates'), bool)
                     and isinstance(row.get('no_measured_duplicates'), bool))
    duplicate_only = (admission and novelty_known and not novelty and row.get('passed') is False
        and row.get('production_admission_passed') is False
        and len(row.get('accepted', [])) == 1 and not row.get('actions') and not stop)
    raw_pass = row.get('passed') is True and row.get('production_admission_passed') is True and novelty
    return {'transport_passed': transport, 'production_semantic_admission_passed': admission,
        'fresh_numeric_feedback_pre_http_gate_passed': numeric,
        'feedback_chain_confirmed': admission and numeric and (raw_pass or duplicate_only),
        'bounded_novelty_passed': novelty, 'ordinary_novelty_duplicate_only': duplicate_only,
        'pending_duplicate': row.get('no_pending_duplicates') is False,
        'measured_duplicate': row.get('no_measured_duplicates') is False,
        'valid_stop': stop, 'original_recorder_passed': row.get('passed'),
        'raw_receipt_modified': False, 'followup_recipe_trained': False,
        'causal_use_of_feedback_established': False}
