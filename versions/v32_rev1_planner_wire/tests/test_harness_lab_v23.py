"""Pure fake-clock coordinator contracts; no API, estimator or real data."""
from dataclasses import replace
import json
from pathlib import Path
import sys
import threading
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from harness_lab_v23 import HarnessLab, Limits, Proposal


class Clock:
    def __init__(self): self.now=0.
    def __call__(self): return self.now
    def advance(self,seconds): self.now+=seconds


def lab(**changes):
    clock=Clock(); h=HarnessLab(clock,Limits(deadline=100.,token_ceiling=10000,**changes))
    assert h.start_model('base_recipe')
    clock.advance(1.);h.finish_model('base',score=1.)
    return clock,h


def proposal(recipe='new_recipe',facts=('base:score',)):
    return Proposal('base','base_recipe',recipe,facts)


class HarnessLabTests(unittest.TestCase):
    def test_model_progress_overlaps_pending_http_in_simulated_intervals(self):
        clock,h=lab();ticket=h.dispatch(['base'],token_reservation=100)
        self.assertTrue(h.start_model('builtin_independent',estimated_seconds=5.))
        clock.advance(5.);h.finish_model('builtin2',score=.9)
        clock.advance(5.);h.receive(ticket,proposal(),measured_output_tokens=80)
        self.assertEqual(h.consume(ticket),'queued')
        events=h.events
        dispatched=next(e['time'] for e in events if e['kind']=='request_dispatched')
        completed=next(e['time'] for e in events if e['kind']=='model_finished' and e['trial_id']=='builtin2')
        received=next(e['time'] for e in events if e['kind']=='response_received')
        self.assertLess(dispatched,completed);self.assertLess(completed,received)
        self.assertTrue(h.queue['new_recipe']['snapshot_stale_but_revalidated'])

    def test_one_request_and_one_worker_and_only_safe_point_admission(self):
        clock,h=lab();ticket=h.dispatch(['base'],token_reservation=100)
        self.assertIsNone(h.dispatch(['base']))
        self.assertTrue(h.start_model('other'));self.assertFalse(h.start_model('third'))
        h.receive(ticket,proposal(),measured_output_tokens=10)
        with self.assertRaises(RuntimeError): h.consume(ticket)
        h.finish_model('other',score=.8)
        self.assertEqual(h.consume(ticket),'queued')

    def test_snapshot_is_detached_no_running_score_or_hidden_data(self):
        clock,h=lab();h.adverse_result('negative',['old_recipe'])
        self.assertTrue(h.start_model('running'))
        snap=h.snapshot(['base']);before=json.dumps(snap,sort_keys=True)
        snap['adverse_evidence'][0]['recipe_hashes'].append('tamper')
        self.assertNotIn('tamper',h.adverse[0]['recipe_hashes'])
        self.assertNotIn('score',snap['process'])
        self.assertEqual(set(snap['observed_facts']),{'base:score','base:status'})
        self.assertNotIn('confirmation',before);self.assertNotIn('y_valid',before)
        ticket=h.dispatch(['base'],token_reservation=100)
        original=ticket.snapshot_json
        clock.advance(1);h.finish_model('second',score=2.)
        self.assertEqual(original,ticket.snapshot_json)
        self.assertNotIn('second:score',json.loads(ticket.snapshot_json)['observed_facts'])

    def test_newly_available_fact_is_not_retroactively_visible(self):
        clock,h=lab();ticket=h.dispatch(['base'],token_reservation=100)
        h.start_model('other');h.finish_model('future',score=2.)
        h.receive(ticket,proposal(facts=('future:score',)),measured_output_tokens=10)
        self.assertEqual(h.consume(ticket),'claim_not_in_snapshot')
        self.assertFalse(h.queue)

    def test_relevant_negative_requires_refresh_unrelated_does_not(self):
        for affected in (True,False):
            with self.subTest(affected=affected):
                clock,h=lab();ticket=h.dispatch(['base'],token_reservation=100)
                h.adverse_result('measured_negative',['base_recipe' if affected else 'other_family'])
                h.receive(ticket,proposal(),measured_output_tokens=10)
                self.assertEqual(h.consume(ticket),'refresh_relevant_adverse_evidence' if affected else 'queued')

    def test_queued_recipe_rechecked_when_negative_arrives_before_fit(self):
        clock,h=lab();ticket=h.dispatch(['base'],token_reservation=100)
        h.receive(ticket,proposal(),measured_output_tokens=10);h.consume(ticket)
        h.adverse_result('negative_after_enqueue',['base_recipe'])
        self.assertFalse(h.start_model('new_recipe',from_queue=True))
        self.assertEqual(h.primary_attempts,1);self.assertFalse(h.queue)

    def test_no_duplicate_training_and_actual_request_provenance_retained(self):
        clock,h=lab();ticket=h.dispatch(['base'],token_reservation=100)
        h.receive(ticket,proposal(),measured_output_tokens=10);h.consume(ticket)
        self.assertFalse(h.start_model('new_recipe'))
        self.assertTrue(h.start_model('new_recipe',from_queue=True))
        h.finish_model('child',score=1.1)
        self.assertEqual(h.records['child']['proposal_request_id'],ticket.request_id)
        self.assertEqual(h.records['child']['parent_id'],'base')
        self.assertFalse(h.start_model('new_recipe'))
        t2=h.dispatch(['base'],token_reservation=100);h.receive(t2,proposal(),measured_output_tokens=10)
        self.assertEqual(h.consume(t2),'semantic_duplicate')

    def test_inflight_request_protects_followup_primary_slot(self):
        clock,h=lab(primary_attempts=2);ticket=h.dispatch(['base'],token_reservation=100)
        self.assertFalse(h.start_model('builtin_would_consume_last_slot'))
        h.receive(ticket,proposal(),measured_output_tokens=10);h.consume(ticket)
        self.assertTrue(h.start_model('new_recipe',from_queue=True))
        h.finish_model('child',score=2.)
        self.assertIsNone(h.dispatch(['base'],token_reservation=100))

    def test_inflight_request_protects_followup_wall_from_secondary_worker(self):
        clock,h=lab();h.dispatch(['base'],token_reservation=100)
        self.assertFalse(h.start_model('secondary',purpose='secondary',estimated_seconds=60.))
        self.assertEqual(h.secondary_attempts,0)

    def test_reserve_growth_cancels_without_claiming_provider_stopped(self):
        clock,h=lab();ticket=h.dispatch(['base'],token_reservation=100)
        clock.advance(20.);h.increase_final_reserve(80.)
        self.assertEqual(h.requests[ticket.request_id]['status'],'cancelled')
        self.assertEqual(h.held_tokens,0);self.assertEqual(h.charged_tokens,100)
        self.assertFalse(h.events[-1]['provider_cancellation_confirmed'])
        h.receive(ticket,proposal(),measured_output_tokens=150)
        h.receive(ticket,proposal(),measured_output_tokens=150)
        self.assertEqual(h.charged_tokens,150);self.assertFalse(h.queue)

    def test_review_slot_and_tokens_are_separately_reserved(self):
        clock,h=lab(api_attempts=2);ticket=h.dispatch(['base'],token_reservation=100)
        h.receive(ticket,None,measured_output_tokens=10);h.consume(ticket)
        self.assertIsNone(h.dispatch(['base'],token_reservation=100))
        h.begin_finalization();review=h.dispatch(['base'],purpose='review',token_reservation=100)
        self.assertIsNotNone(review)
        with self.assertRaises(RuntimeError):h.lock_confirmation()
        h.receive(review,measured_output_tokens=20);self.assertEqual(h.consume(review),'review_observed')
        h.lock_confirmation();self.assertEqual(h.phase,'locked')

    def test_late_response_charged_but_never_queued(self):
        clock,h=lab();ticket=h.dispatch(['base'],token_reservation=100,maximum_seconds=2.)
        clock.advance(3.)
        self.assertFalse(h.receive(ticket,proposal()))
        self.assertEqual(h.charged_tokens,100);self.assertEqual(h.consume(ticket),'not_ready')

    def test_soft_output_overshoot_is_accounted_and_prevents_more_requests(self):
        clock,h=lab();ticket=h.dispatch(['base'],token_reservation=100)
        h.receive(ticket,None,measured_output_tokens=11000);h.consume(ticket)
        self.assertEqual(h.charged_tokens,11000)
        self.assertIsNone(h.dispatch(['base'],token_reservation=100))

    def test_secondary_count_is_shared_but_receipt_not_primary_parent(self):
        clock,h=lab(secondary_attempts=1)
        self.assertTrue(h.start_model('pair_candidate',purpose='secondary'))
        h.finish_model('fold0',score=1.)
        self.assertNotIn('fold0',h.records)
        self.assertFalse(h.start_model('pair_baseline',purpose='secondary'))
        self.assertEqual(h.primary_attempts,1);self.assertEqual(h.secondary_attempts,1)

    def test_finalization_cancel_and_confirmation_are_one_shot(self):
        clock,h=lab();ticket=h.dispatch(['base'],token_reservation=100)
        h.begin_finalization();h.lock_confirmation()
        self.assertFalse(h.receive(ticket,proposal(),measured_output_tokens=70))
        self.assertFalse(h.start_model('late_model'));self.assertFalse(h.queue)
        with self.assertRaises(RuntimeError):h.begin_finalization()
        with self.assertRaises(RuntimeError):h.lock_confirmation()

    def test_offline_no_requests_and_foreign_owner_cannot_mutate(self):
        clock,h=lab();h.enabled=False
        self.assertIsNone(h.dispatch(['base'],token_reservation=100));self.assertEqual(h.api_attempts,0)
        errors=[]
        def mutation():
            try:h.start_model('foreign')
            except RuntimeError as error:errors.append(str(error))
        thread=threading.Thread(target=mutation);thread.start();thread.join()
        self.assertEqual(len(errors),1)

    def test_forged_ticket_cannot_change_usage_and_serialization_strict(self):
        clock,h=lab();ticket=h.dispatch(['base'],token_reservation=100)
        forged=replace(ticket,reserved_tokens=999)
        with self.assertRaises(ValueError):h.cancel(forged)
        with self.assertRaises(ValueError):h.receive(forged,proposal())
        self.assertEqual(h.held_tokens,100)
        with self.assertRaises(ValueError):h.start_model('bad',estimated_seconds=float('nan'))

    def test_split_identity_drift_rejects_queued_action(self):
        clock,h=lab();ticket=h.dispatch(['base'],token_reservation=100)
        h.receive(ticket,proposal(),measured_output_tokens=10)
        h.split_id='changed_split'
        self.assertEqual(h.consume(ticket),'split_identity_changed')
        self.assertFalse(h.queue)

    def test_identical_fake_schedule_replays_identical_journal(self):
        logs=[]
        for _ in range(2):
            clock,h=lab();ticket=h.dispatch(['base'],token_reservation=100)
            h.start_model('other');clock.advance(2.);h.finish_model('second',score=.8)
            h.receive(ticket,proposal(),measured_output_tokens=80);h.consume(ticket)
            h.begin_finalization();h.lock_confirmation()
            logs.append(h.events)
        self.assertEqual(logs[0],logs[1])


if __name__=='__main__':unittest.main()
