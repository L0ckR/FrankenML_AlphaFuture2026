"""Isolated scheduler contract lab, NOT a production model/API executor.

All hashes/claims passed here are already validated by a trusted owner adapter.
No dataset, credentials, estimator, transport or evaluator is imported. A fake
clock plus explicit completion events demonstrates admission and race contracts;
it does not establish speed, quality or actual cancellation of an HTTP process.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import threading
from typing import Callable


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def number(value, *, minimum=0):
    if type(value) not in (int, float) or not math.isfinite(value) or value < minimum:
        raise ValueError('Expected finite nonnegative number')
    return float(value)


def identity(value):
    if not isinstance(value, str) or not 1 <= len(value) <= 128:
        raise ValueError('Identity must be a bounded nonempty string')
    return value


@dataclass(frozen=True)
class Limits:
    deadline: float
    primary_attempts: int = 72
    secondary_attempts: int = 8
    api_attempts: int = 12
    token_ceiling: int = 64000
    review_calls: int = 1
    review_tokens: int = 1000
    refit_seconds: float = 20.
    review_seconds: float = 10.
    publication_seconds: float = 5.
    followup_seconds: float = 10.

    def __post_init__(self):
        for key in ('primary_attempts','secondary_attempts','api_attempts','token_ceiling','review_calls','review_tokens'):
            value = getattr(self, key)
            if type(value) is not int or value < 0:
                raise ValueError('Counts must be nonnegative integers')
        for key in ('deadline','refit_seconds','review_seconds','publication_seconds','followup_seconds'):
            number(getattr(self, key))


@dataclass(frozen=True)
class Ticket:
    request_id: str
    snapshot_sha256: str
    snapshot_json: str
    sequence: int
    purpose: str
    expires_at: float
    reserved_tokens: int


@dataclass(frozen=True)
class Proposal:
    """Owner-parsed proposal, NOT untrusted wire data or an executable recipe."""
    parent_id: str
    parent_recipe_hash: str
    recipe_hash: str
    cited_fact_ids: tuple[str, ...]

    def __post_init__(self):
        for value in (self.parent_id,self.parent_recipe_hash,self.recipe_hash): identity(value)
        if not isinstance(self.cited_fact_ids,tuple) or not 1<=len(self.cited_fact_ids)<=12:
            raise ValueError('One to twelve immutable fact references')
        for value in self.cited_fact_ids: identity(value)


class HarnessLab:
    def __init__(self, clock: Callable[[], float], limits: Limits, *, split_id='development', enabled=True):
        self.clock, self.limits, self.split_id, self.enabled = clock, limits, identity(split_id), bool(enabled)
        self.owner = threading.get_ident()
        self.phase, self.sequence = 'search', 0
        self.primary_attempts = self.secondary_attempts = self.api_attempts = 0
        self.charged_tokens = self.held_tokens = 0
        self.records, self.requests, self.queue, self.seen = {}, {}, {}, set()
        self.adverse, self.events = [], []
        self.active_model = None
        self.reserve = limits.refit_seconds + limits.review_seconds + limits.publication_seconds

    def _owner(self):
        if threading.get_ident() != self.owner:
            raise RuntimeError('Only the coordinator owner may mutate state')

    def _event(self, kind, **data):
        self.sequence += 1
        self.events.append({'sequence':self.sequence, 'time':self.clock(), 'kind':kind, **data})

    def snapshot(self, parent_ids):
        """Explicit metadata projection: no arbitrary caller dictionary/data rows."""
        self._owner()
        if len(parent_ids) > 4 or len(set(parent_ids)) != len(parent_ids):
            raise ValueError('At most four distinct measured parents')
        parents, facts = {}, {}
        for identifier in parent_ids:
            record = self.records[identifier]
            if record['status'] != 'ok': raise ValueError('Parent is not a completed success')
            parents[identifier] = {'recipe_hash':record['recipe_hash'],'parent_id':record['parent_id']}
            facts[identifier+':score'] = record['score']
            facts[identifier+':status'] = record['status']
        recent = self.adverse[-8:]
        return json.loads(canonical({'schema_version':1, 'scope':'development_metadata_only', 'split_id':self.split_id,
            'sequence':self.sequence, 'parents':parents, 'observed_facts':facts,
            'adverse_evidence':recent, 'omitted_adverse_count':max(0,len(self.adverse)-len(recent)),
            'adverse_history_sha256':digest(self.adverse),
            'process': None if self.active_model is None else dict(self.active_model),
            'budget':{'deadline':self.limits.deadline,'reserved_final_seconds':self.reserve,
                'primary_remaining':self.limits.primary_attempts-self.primary_attempts,
                'secondary_remaining':self.limits.secondary_attempts-self.secondary_attempts,
                'api_remaining':self.limits.api_attempts-self.api_attempts,
                'accounted_tokens':self.charged_tokens,'inflight_reserved_tokens':self.held_tokens}}))

    def dispatch(self, parent_ids, *, token_reservation=1000, maximum_seconds=30., purpose='planner'):
        self._owner()
        if purpose not in ('planner','review'): raise ValueError('Unsupported lab HTTP purpose')
        if not self.enabled: return None
        review = purpose == 'review'
        if self.phase != ('finalizing' if review else 'search'): return None
        if any(r['status'] in ('inflight','ready') for r in self.requests.values()): return None
        if type(token_reservation) is not int or token_reservation < 1: raise ValueError('Invalid token reservation')
        number(maximum_seconds,minimum=.01)
        call_limit = self.limits.api_attempts - (0 if review else self.limits.review_calls)
        token_reserve = 0 if review else self.limits.review_tokens
        if self.api_attempts >= call_limit or self.charged_tokens+self.held_tokens+token_reservation+token_reserve > self.limits.token_ceiling:
            return None
        if not review and self.primary_attempts+len(self.queue) >= self.limits.primary_attempts: return None
        protected = self.limits.refit_seconds+self.limits.publication_seconds if review else self.reserve+self.limits.followup_seconds
        expires = min(self.clock()+maximum_seconds,self.limits.deadline-protected)
        if expires <= self.clock(): return None
        payload = canonical(self.snapshot(parent_ids))
        self.api_attempts += 1; self.held_tokens += token_reservation
        ticket = Ticket(f'request_{self.api_attempts}',hashlib.sha256(payload.encode()).hexdigest(),payload,
                        self.sequence,purpose,expires,token_reservation)
        self.requests[ticket.request_id] = {'ticket':ticket,'status':'inflight','charge':None,'reply':None}
        self._event('request_dispatched',request_id=ticket.request_id,snapshot_sha256=ticket.snapshot_sha256)
        return ticket

    def start_model(self, recipe_hash, *, estimated_seconds=1., purpose='primary', from_queue=False):
        self._owner(); recipe_hash=identity(recipe_hash); number(estimated_seconds,minimum=.01)
        if self.phase != 'search' or self.active_model is not None: return False
        if purpose not in ('primary','secondary'): raise ValueError('Unsupported model purpose')
        if self.clock()+estimated_seconds > self.limits.deadline-self.reserve: return False
        outstanding = any(r['status'] in ('inflight','ready') and r['ticket'].purpose=='planner' for r in self.requests.values())
        if outstanding and self.clock()+estimated_seconds+self.limits.followup_seconds > self.limits.deadline-self.reserve: return False
        origin={}
        if purpose == 'primary':
            held_slots = len(self.queue) + int(outstanding)
            if from_queue:
                if recipe_hash not in self.queue: return False
                queued=self.queue[recipe_hash]
                proposal=queued['proposal']
                dependencies={recipe_hash,*self._dependencies(proposal.parent_id)}
                if any(e['sequence']>queued['accepted_at_sequence'] and set(e['recipe_hashes']) & dependencies for e in self.adverse):
                    self.queue.pop(recipe_hash)
                    self._event('queued_proposal_requires_refresh',request_id=queued['proposal_request_id'])
                    return False
                origin={k:queued[k] for k in ('proposal_request_id','snapshot_sha256')}
                origin.update(origin='llm',parent_id=proposal.parent_id)
                held_slots -= 1
            elif recipe_hash in self.queue:
                return False
            if self.primary_attempts+held_slots >= self.limits.primary_attempts or recipe_hash in self.seen: return False
            self.primary_attempts += 1; self.seen.add(recipe_hash)
            if from_queue: self.queue.pop(recipe_hash)
        else:
            if self.secondary_attempts >= self.limits.secondary_attempts: return False
            self.secondary_attempts += 1
        self.active_model={'recipe_hash':recipe_hash,'purpose':purpose,'started_at':self.clock(),'status':'running',**origin}
        self._event('model_started',**self.active_model)
        return True

    def finish_model(self, trial_id, *, score, status='ok', parent_id=None):
        self._owner(); identity(trial_id)
        if self.active_model is None or trial_id in self.records: raise ValueError('No active or duplicate model receipt')
        if status not in ('ok','failed','timeout'): raise ValueError('Unknown terminal status')
        if status=='ok':
            if type(score) not in (float,int) or not math.isfinite(score): raise ValueError('Finite observed score required')
        elif score is not None: raise ValueError('Failure cannot invent a measured score')
        model=self.active_model
        if model.get('origin')=='llm':
            if parent_id is not None and parent_id!=model['parent_id']: raise ValueError('Queued parent changed')
            parent_id=model['parent_id']
        record={'trial_id':trial_id,'recipe_hash':model['recipe_hash'],'status':status,
                'score':score,'parent_id':parent_id,'purpose':model['purpose'],'split_id':self.split_id,
                **{k:model[k] for k in ('origin','proposal_request_id','snapshot_sha256') if k in model}}
        # Secondary receipts never become primary parents or ensemble members.
        if model['purpose']=='primary': self.records[trial_id]=record
        self.active_model=None; self._event('model_finished',**record)

    def adverse_result(self, evidence_id, recipe_hashes):
        self._owner(); identity(evidence_id)
        if self.phase!='search': raise RuntimeError('Development evidence closed')
        if not 1<=len(recipe_hashes)<=8: raise ValueError('Bounded exact-recipe evidence references required')
        keys=tuple(identity(k) for k in recipe_hashes)
        self._event('adverse_evidence',evidence_id=evidence_id)
        self.adverse.append({'evidence_id':evidence_id,'sequence':self.sequence,'recipe_hashes':keys})

    def _dependencies(self, parent):
        result=set();visited=set()
        while parent:
            if parent in visited or parent not in self.records: raise ValueError('Unknown or cyclic parent')
            visited.add(parent);row=self.records[parent];result.add(row['recipe_hash']);parent=row['parent_id']
        return result

    def receive(self, ticket, proposal=None, *, measured_output_tokens=None, status='ok'):
        """Owner consumes a transport envelope; called without sharing its state."""
        self._owner(); row=self.requests[ticket.request_id]
        if row['ticket'] != ticket: raise ValueError('Request identity changed')
        if measured_output_tokens is not None and (type(measured_output_tokens) is not int or measured_output_tokens<0):
            raise ValueError('Invalid measured usage')
        if row['status'] in ('cancelled','expired'):
            # Late usage is observable; do not double-charge the same reserve.
            if measured_output_tokens is not None:
                extra=max(0,measured_output_tokens-row['charge'])
                self.charged_tokens+=extra; row['charge']+=extra
            self._event('late_response_ignored',request_id=ticket.request_id)
            return False
        if row['status']!='inflight': raise RuntimeError('Response already received')
        self.held_tokens-=ticket.reserved_tokens
        row['charge']=ticket.reserved_tokens if measured_output_tokens is None else measured_output_tokens
        self.charged_tokens+=row['charge'];row['reply']=proposal
        row['status']='ready' if status=='ok' and self.clock()<=ticket.expires_at and self.phase in ('search','finalizing') else 'expired'
        self._event('response_received',request_id=ticket.request_id,status=row['status'],
                    measured_output_tokens=measured_output_tokens,accounted_tokens=row['charge'])
        return row['status']=='ready'

    def consume(self, ticket):
        self._owner(); row=self.requests[ticket.request_id]
        if row['ticket']!=ticket: raise ValueError('Request identity changed')
        if self.active_model is not None: raise RuntimeError('Consume only at a model safe point')
        if row['status']!='ready': return 'not_ready'
        row['status']='consumed'
        if ticket.purpose=='review':
            outcome='review_observed' if self.phase=='finalizing' else 'closed'
        elif self.phase!='search' or self.clock()>ticket.expires_at:
            outcome='closed_or_late'
        else:
            snap=json.loads(ticket.snapshot_json); proposal=row['reply']
            if snap['split_id']!=self.split_id: outcome='split_identity_changed'
            elif not isinstance(proposal,Proposal): outcome='no_proposal'
            elif proposal.parent_id not in snap['parents']: outcome='parent_not_in_snapshot'
            elif any(f not in snap['observed_facts'] for f in proposal.cited_fact_ids): outcome='claim_not_in_snapshot'
            elif (snap['parents'][proposal.parent_id]['recipe_hash']!=proposal.parent_recipe_hash
                  or self.records.get(proposal.parent_id,{}).get('recipe_hash')!=proposal.parent_recipe_hash): outcome='parent_identity_changed'
            elif proposal.recipe_hash in self.seen or proposal.recipe_hash in self.queue: outcome='semantic_duplicate'
            elif any(e['sequence']>ticket.sequence and set(e['recipe_hashes']) & {proposal.recipe_hash,*self._dependencies(proposal.parent_id)} for e in self.adverse):
                outcome='refresh_relevant_adverse_evidence'
            elif (len(self.queue)>=2 or self.primary_attempts+len(self.queue)>=self.limits.primary_attempts
                  or self.clock()+self.limits.followup_seconds>self.limits.deadline-self.reserve): outcome='followup_budget_unavailable'
            else:
                identity(proposal.recipe_hash)
                self.queue[proposal.recipe_hash]={'proposal':proposal,'proposal_request_id':ticket.request_id,
                    'snapshot_sha256':ticket.snapshot_sha256,'accepted_at_sequence':self.sequence,
                    'snapshot_stale_but_revalidated':self.sequence>ticket.sequence}
                outcome='queued'
        self._event('proposal_admission',request_id=ticket.request_id,outcome=outcome)
        return outcome

    def cancel(self, ticket, *, reason='deadline_or_finalization'):
        self._owner(); row=self.requests[ticket.request_id]
        if row['ticket']!=ticket: raise ValueError('Request identity changed')
        if row['status']=='inflight':
            self.held_tokens-=ticket.reserved_tokens; self.charged_tokens+=ticket.reserved_tokens
            row.update(status='cancelled',charge=ticket.reserved_tokens)
            self._event('cancellation_requested',request_id=ticket.request_id,reason=reason,
                        provider_cancellation_confirmed=False)
        elif row['status']=='ready': row['status']='cancelled'

    def increase_final_reserve(self, seconds):
        self._owner(); self.reserve=max(self.reserve,number(seconds))
        for row in self.requests.values():
            if row['status']=='inflight' and self.clock()+self.limits.followup_seconds>self.limits.deadline-self.reserve:
                self.cancel(row['ticket'],reason='updated_final_reserve')

    def begin_finalization(self):
        self._owner()
        if self.phase!='search': raise RuntimeError('Finalization is one-shot')
        self.phase='finalizing'
        for row in self.requests.values():
            if row['ticket'].purpose!='review': self.cancel(row['ticket'],reason='search_closed')
        for recipe,row in self.queue.items():
            self._event('queued_proposal_discarded',recipe_hash=recipe,request_id=row['proposal_request_id'],reason='search_closed')
        self.queue.clear();self._event('search_closed')

    def lock_confirmation(self):
        self._owner()
        if self.phase!='finalizing' or self.active_model is not None or any(r['status'] in ('inflight','ready') for r in self.requests.values()):
            raise RuntimeError('Drain workers and consume/cancel final review before locking')
        self.phase='locked';self._event('confirmation_locked')
        # Actual reserve access, refit and atomic publication remain delegated
        # to the existing trusted Engine, deliberately absent from this lab.
