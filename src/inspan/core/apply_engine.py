#!/usr/bin/env python3
"""Prepare, approve, apply, and recover local JSON model transactions."""
from __future__ import annotations

import argparse
import base64
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shlex
import sys
import threading
import unicodedata
import uuid

from .approval import (RULE_TYPES, approval_requirement, classify_operations, weakens_approval,
                       owner_human_questions, terminal_subject, LAST_VERIFIES_TEXT, OWNER_HUMAN_TEXT)
from .query import ModelQuery, load
from .model_store import (
    atomic_write, byte_hash, decode_json, document_hash, encode_json, pending_transactions,
    project_access, read_optional, read_snapshot, recorded_changes, refresh_transaction_index, safe_path,
    snapshot_hash, RecoveryRequiredError, StoreError, time_order, transaction_index, write_file, manifest_checksum,
)
from .proposal_compiler import (
    PREFIX, changed_patch_paths, CompileError, compute_impacts, config_patch, cycle_path, digest, edge_patch,
    json_patch, validate_entity, view_patch, artifact_patch,
)
from .validate import (check_snapshot, invalid_model_message, repair_blockers, repair_incomplete_message,
                       repair_operation_issues, repair_targets)
from .model_repair import (CONFIG_ID, CONFIG_PATH, DRAFT_FILE, DUPLICATE_PATH, NOT_MERGEABLE, NOT_REKEYABLE,
                           SCOPE as REPAIR_SCOPE, config_entry, in_scope, journal_writes, repair_target)
from .content_validation import ContentValidator
from .validation_report import build_report
from .resources import SCHEMA_VERSION, bundled_validator
from .impact_paths import ANNOTATION_PREFIX, ImpactAnalysis, check_hops, edge_ids, hop_index, sorted_hops
from .conflict_record import hides_open_conflict
from .important import broken_important, important_records, warning_text as important_warning
from .node_lifecycle import LifecycleError, revise_node, transition_node
from .view_model import referenced_nodes
from .artifact_model import artifact_policy_nodes, merge_artifacts, merge_losses
from .node_trash import reserved_node_ids, reserved_node_keys, validate_trash_operations

TX_ID = re.compile(r'^tx_[0-9a-f]{32}$')
SUPPORTED = {('node', 'create'), ('node', 'update'), ('node', 'transition'),
             ('edge', 'create'), ('edge', 'update'), ('edge', 'delete'),
             ('view', 'create'), ('view', 'update'), ('view', 'delete'), ('config', 'update'),
             ('artifact', 'create'), ('artifact', 'update'), ('artifact', 'delete')}
SUPPORTED |= {('node', 'delete'), ('node', 'restore'), ('trash', 'create'), ('trash', 'delete')}
SUPPORTED |= {('node', 'repair'), ('edge', 'repair'), ('view', 'repair'), ('artifact', 'repair'), ('trash', 'repair'),
              ('config', 'repair')}
MAX_REVISION = 2 ** 53 - 1  # an outside edit's larger revision is ignored (encode_json and GUI precision)
# Fields a rewrite (source proposal) keeps as journaled, as an update would: key, layer and type need
# the restructuring contract, origin, timestamps and former keys are Core's (repair_proposal.MANAGED derives them).
KEPT = {'node': ('schemaVersion', 'key', 'keyAliases', 'layer', 'type', 'createdAt', 'updatedAt'),
        'edge': ('schemaVersion', 'origin', 'createdAt', 'updatedAt'), 'view': ('schemaVersion',),
        'config': ('schemaVersion',)}
VALIDATION_SCOPE = {'structural': 'passed', 'semantic': 'unverified', 'implementation': 'unverified'}


class ApplyError(ValueError):
    """A refused apply step. RECOVERY_CONFLICT also names the incomplete journals (`transaction_ids`,
    `erasure_ids`), as RecoveryRequiredError does."""

    def __init__(self, code, message, *, transaction_ids=(), erasure_ids=()):
        super().__init__(message)
        self.code = code
        self.transaction_ids = list(transaction_ids)
        self.erasure_ids = list(erasure_ids)

    def as_dict(self):
        return {'code': self.code, 'message': str(self)}


def timestamp(precision='seconds', now=None):
    """An RFC 3339 UTC time; a transaction manifest's createdAt is microsecond-precise (journal order)."""
    return (now or datetime.now(timezone.utc)).isoformat(timespec=precision).replace('+00:00', 'Z')


_memo = threading.local()


@contextmanager
def validation_memo():
    """Within one prepare/apply, identical bytes against the same bundled schema, and the same
    snapshot against the model rules, are checked once. Nothing is kept across calls, so a later
    call still sees a changed document.
    """
    if getattr(_memo, 'passed', None) is not None:
        yield
        return
    _memo.passed, _memo.models = set(), {}
    try:
        yield
    finally:
        _memo.passed, _memo.models = None, None


def validate_contract(value, name):
    passed = getattr(_memo, 'passed', None)
    key = None
    if passed is not None:
        try:
            key = (name, document_hash(value))
        except (TypeError, ValueError):
            key = None
        if key in passed:
            return
    errors = list(bundled_validator(name).iter_errors(value))
    if errors:
        raise ApplyError('INVALID_CONTRACT', name + ': ' + '; '.join(e.message for e in errors))
    if key is not None:
        passed.add(key)


def check_documents(snapshot, checked=None):
    """Structural validity of one snapshot without the cycle rule.

    The current model is not rejected for a confirmed cycle: a Proposal that removes
    the cycle must be able to prepare and apply (the Compiler also checks only the
    final graph). Within one prepare/apply the same bytes are checked once. A read-only
    caller that already ran check_snapshot on these exact bytes may pass it as `checked`;
    Apply never does.
    """
    models = getattr(_memo, 'models', None)
    key = snapshot_hash(snapshot) if models is not None else None
    if key is not None and key in models:
        query, warnings = models[key]
        return query, list(warnings)
    if checked is None:
        checked = check_snapshot(snapshot)
    errors, warnings = checked.errors, checked.warnings
    if errors:
        raise ApplyError('INVALID_MODEL', invalid_model_message(errors, checked.broken))
    query = ModelQuery.from_snapshot(snapshot, checked)
    if key is not None:
        models[key] = (query, list(warnings))
    return query, warnings


def check_model(snapshot, checked=None):
    """check_documents plus the final-graph rule: a confirmed dependency cycle is refused."""
    query, warnings = check_documents(snapshot, checked)
    cycle = cycle_path(query.edges.values())
    if cycle:
        raise ApplyError('DEPENDENCY_CYCLE', 'confirmed dependency cycle is not supported in the final graph: '
                         + ' -> '.join(cycle))
    return query, warnings


def request_hash(prepared):
    return digest({key: value for key, value in prepared.items() if key != 'requestHash'})


def last_writer(project, path, raw):
    """The committed ChangeSet whose write left these bytes at `path`, or None (init, an outside edit, no journal)."""
    digest_ = byte_hash(raw)
    found = None
    try:
        index = transaction_index(project, write=False)
    except (OSError, ValueError, RecoveryRequiredError):
        return None
    for transaction_id, entry in sorted(index.items(), key=lambda item: time_order(item[1].get('createdAt'), item[0])):
        files = entry.get('files') or {}
        if entry.get('status') == 'committed' and path in files and files[path][1] == digest_:
            found = {'changeSetId': entry.get('changeSetId'), 'transactionId': transaction_id}
    return found


def stale_detail(project, path, raw, expected, current):
    """`; expectedRevision E, current revision C, last changed by chg_... (tx_...)` for a precondition message."""
    text = f' (expectedRevision {expected}, current revision {current}'
    writer = last_writer(project, path, raw)
    if writer and writer['changeSetId']:
        text += f', last changed by {writer["changeSetId"]} in {writer["transactionId"]}; inspan trace {writer["changeSetId"]}'
    return text + '; read it again, rebase the operation and compile again)'


def describe_stale(project, stale):
    """Add currentRevision and changedBy to STALE_REVISION entries ({opId, targetId}) from compile or validate-proposal.

    Read-only; an entry whose target is gone or unreadable is returned as it was.
    """
    with project_access(project, mode='read') as root:
        snapshot = read_snapshot(root)
        located = {}
        for kind in ('node', 'edge', 'view', 'artifact', 'trash'):
            try:
                located.update({rid: path for rid, path in entity_paths(snapshot, kind).items()})
            except (ValueError, KeyError, TypeError):
                continue
        if CONFIG_PATH in snapshot:
            located.setdefault('project', CONFIG_PATH)
        result = []
        for entry in stale:
            entry = dict(entry)
            path = located.get(entry.get('targetId'))
            if path is not None:
                try:
                    entry['currentRevision'] = decode_json(snapshot[path])['revision']
                except (ValueError, KeyError, TypeError):
                    path = None
            if path is not None:
                writer = last_writer(root, path, snapshot[path])
                if writer:
                    entry['changedBy'] = writer
            result.append(entry)
        return result


def check_new_keys(query, node_paths, after, effects):
    """A created Node's key must be free in the final model, as key and as a former key (keyAliases).

    The Compiler assigns the next free key when it compiles; a ChangeSet applied after that can take
    the same key (a rekey too). Name that as a key conflict instead of an INVALID_MODEL duplicate key.
    """
    live = [(nid, node) for nid, node in query.nodes.items() if node_paths.get(nid) in after]
    holders = {alias: nid for nid, node in live for alias in node.get('keyAliases', ())}
    holders.update({node['key']: nid for nid, node in live})
    for op, _, data in effects:
        if op['entity'] == 'node' and op['action'] == 'create':
            holder = holders.get(data['key'])
            if holder is not None and holder != op['targetId']:
                raise ApplyError('KEY_CONFLICT', f'Node key {data["key"]} of the new Node {op["targetId"]} is already '
                                 f'held by {holder}. Node keys are assigned at compile, so most likely a change applied '
                                 'after this plan was compiled took it; the model itself is fine. Compile the Proposal '
                                 'again to get a free key, then prepare and approve the new plan.')


def scope_model_warnings(lines, scope, known, change_id):
    """Keep the final model's warnings that name a record this ChangeSet writes or reviews.

    check_model reports the whole model: one line per suggested Edge, per Node without a content
    schema, per stale stored plan. A line naming another record says nothing about this request and
    changes with every concurrent ChangeSet, so those lines fold into one count (`inspan validate` lists
    them). A stored plan's line stays when it names a scoped record (this change makes it stale);
    this plan's own stored copy is replaced by its history. Lines that name no record are kept.
    """
    kept, omitted = [], 0
    for line in lines:
        head = line.split(': ', 1)[0]
        if head in known['changeset']:
            keep = head != change_id and line.rsplit(' ', 1)[-1] in scope
        else:
            keep = head not in known['record'] or head in scope
        if keep:
            kept.append(line)
        else:
            omitted += 1
    if omitted:
        kept.append(f'{omitted} model warning{"s" if omitted != 1 else ""} about records this ChangeSet neither writes '
                    'nor reviews not listed (inspan validate lists them)')
    return kept


def entity_paths(snapshot, kind, skip=()):
    """id -> path of one entity kind; `skip` leaves out files a repair names by path (they may not decode)."""
    if kind == 'config':
        return {CONFIG_ID: CONFIG_PATH} if CONFIG_PATH in snapshot and CONFIG_PATH not in skip else {}
    prefix = 'trash/nodes/' if kind == 'trash' else f'model/{kind}s/'
    return {decode_json(raw)['id']: path for path, raw in snapshot.items() if path.startswith(prefix) and path not in skip}


def _first_difference(left, right, path=''):
    """JSON Pointer of the first differing key/index between two prepared requests (values are not shown)."""
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(left.keys() | right.keys()):
            escaped = key.replace('~', '~0').replace('/', '~1')
            if key not in left or key not in right:
                return f'{path}/{escaped}'
            found = _first_difference(left[key], right[key], f'{path}/{escaped}')
            if found is not None:
                return found
        return None
    if isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
        for index, (one, other) in enumerate(zip(left, right)):
            found = _first_difference(one, other, f'{path}/{index}')
            if found is not None:
                return found
        return None
    return (path or '/') if left != right else None


def _renamed(removed, added, keeps):
    """Can every removed key take a distinct added key that `keeps` its value? (bipartite matching)"""
    if len(removed) > len(added):
        return False
    memo = {}

    def fits(gone, kept):
        if (gone, kept) not in memo:
            memo[gone, kept] = keeps(gone, kept)
        return memo[gone, kept]

    partner, free = {}, list(added)  # added key -> removed key it stands in for
    left = []
    for gone in removed:  # a bulk rename pairs here: each removed key takes the first free fit
        kept = next((key for key in free if fits(gone, key)), None)
        if kept is None:
            left.append(gone)
        else:
            partner[kept] = gone
            free.remove(kept)
    for gone in left:  # the rest move earlier pairs along an alternating path (breadth-first, no recursion)
        came_from, queue, end = {}, [gone], None
        while queue and end is None:
            current = queue.pop(0)
            for kept in added:
                if kept in came_from or not fits(current, kept):
                    continue
                came_from[kept] = current
                if kept not in partner:
                    end = kept
                    break
                queue.append(partner[kept])
        if end is None:
            return False
        while end is not None:
            current = came_from[end]
            previous = next((key for key, value in partner.items() if value == current), None)
            partner[end] = current
            end = previous
    return True


def _drops(old, new):
    """True when `new` no longer holds part of the structure of `old`.

    A key removed without a replacement, a shorter list, or a container replaced by
    another type loses structure. Changing a scalar value, adding keys/elements or
    renaming a key is an edit: every earlier value stays in the journal and a
    rollback can restore it. Like a list element replaced in place, a removed key is
    renamed when a key added at the same level keeps its value's structure; each
    added key can stand in for one removed key.
    """
    if old is None:
        return False
    if new is None:
        return True
    if isinstance(old, dict):
        if not isinstance(new, dict) or any(_drops(value, new[key]) for key, value in old.items() if key in new):
            return True
        removed = [key for key in old if key not in new]
        added = [key for key in new if key not in old]
        return not _renamed(removed, added, lambda gone, kept: not _drops(old[gone], new[kept]))
    if isinstance(old, list):
        return not isinstance(new, list) or len(new) < len(old) or any(_drops(a, b) for a, b in zip(old, new))
    return False


def migrates_content_policy(before, after):
    """A content-policy change that alters or relaxes the contract existing Nodes were checked under.

    Changing or removing an existing (layer, type) binding, relaxing unmapped content
    from error to warn, or a different validator version is a migration. Adding a
    binding for a previously unmapped type, or turning unmapped content from warn into
    error, only tightens validation: the whole final model must already pass it before
    Apply, so it is reviewed as a Config change rather than an explicit-risk migration.
    """
    old = {(b['layer'], b['type']): b for b in before['bindings']}
    new = {(b['layer'], b['type']): b for b in after['bindings']}
    if any(key not in new or new[key] != binding for key, binding in old.items()):
        return True
    strictness = {'warn': 0, 'error': 1}
    if strictness[after['unmappedContent']] < strictness[before['unmappedContent']]:
        return True
    return before['validatorVersion'] != after['validatorVersion']


def _design_keys(content):
    """`content` without its top-level `x-*` annotation keys (impact_paths.ANNOTATION_PREFIX); other values as given."""
    if not isinstance(content, dict):
        return content
    return {key: value for key, value in content.items() if not key.startswith(ANNOTATION_PREFIX)}


def _leaves(value, path=()):
    """{path: value} of every scalar (and empty container) under `value`."""
    if isinstance(value, dict) and value:
        return {leaf: item for key, child in value.items() for leaf, item in _leaves(child, path + (key,)).items()}
    if isinstance(value, list) and value:
        return {leaf: item for index, child in enumerate(value)
                for leaf, item in _leaves(child, path + (index,)).items()}
    return {path: value}


def weakens_rule(kind, before, after):
    """Does replacing `before` with `after` change a rule (the weakens_rule risk)?

    A rule is a Node of L0, or of L1 with a type in approval.RULE_TYPES, judged on the Node as it was. Deleting it,
    moving it to deprecated, or changing or removing a design value it held (a leaf of summary or of the design
    keys of content, so a content.checks entry too; `x-*` annotation keys are left out) counts. Adding a value does
    not. Core cannot tell whether a change makes a rule weaker or stricter, so any such change counts.
    """
    if kind != 'node' or not isinstance(before, dict):
        return False
    if not (before.get('layer') == 'L0' or (before.get('layer') == 'L1' and before.get('type') in RULE_TYPES)):
        return False
    if after is None:
        return True
    if after.get('lifecycle') == 'deprecated' and before.get('lifecycle') != 'deprecated':
        return True
    def design(node):
        held = {'summary': node.get('summary'), 'content': _design_keys(node.get('content'))}
        return _leaves({key: value for key, value in held.items() if value is not None})
    old, new = design(before), design(after)
    return any(leaf not in new or new[leaf] != value for leaf, value in old.items())


def removes_design_content(kind, before, after):
    """Does replacing `before` with `after` lose design content or dependency ground?

    Judged on Core-reconstructed documents, never on Patch wording, so the same
    effect gets the same answer whether it comes from an edit, a delete or a rollback.
    - Node: deleting it, or dropping structure from summary or from the design keys of content. Value
      edits are not. Top-level `x-*` annotation keys are judged apart: adding, rewriting or removing
      them is annotation_only and loses no design content, except an edit that hides an open
      `x-conflicts` entry without resolving it (conflict_record.hides_open_conflict). A design key
      moved into an annotation key is dropped from the design.
    - Edge: deleting or un-confirming a propagating relation, or rewiring its endpoints
      or type. Confirming, rejecting a suggestion, rewording the reason or changing
      watchPaths are not (the change's own impacts use the union of old and new graphs).
    - Config: weakening approval policy (content-policy changes are schema_migration).
    - Artifact: deleting the record, or dropping bindings, so that it holds fewer confirmed `verifies` bindings: the
      proof that a Node is tested goes (a test file deleted by a commit is unregistered this way).
    - View, trash and the rest of an Artifact record describe presentation and traceability, not
      design content; Balanced review and Strict approval still apply to them.
    """
    if before is None:
        return False
    if kind == 'node':
        return after is None or _drops(before.get('summary'), after.get('summary')) or \
            _drops(_design_keys(before.get('content')), _design_keys(after.get('content'))) or \
            hides_open_conflict(before, after)
    if kind == 'edge':
        propagating = before['status'] == 'confirmed' and before['type'] != 'related_to'
        if after is None:
            return propagating
        if (before['from'], before['to'], before['type']) != (after['from'], after['to'], after['type']):
            return True
        return propagating and after['status'] != 'confirmed'
    if kind == 'config':
        return after is not None and weakens_approval(before, after)
    if kind == 'artifact':
        return len(_verifies(after)) < len(_verifies(before))
    return False


def _verifies(artifact):
    """The confirmed `verifies` bindings of an Artifact record (none when it is None), by Node, unit and path."""
    return {(b.get('nodeId'), b.get('unitId'), b.get('nodePath')) for b in (artifact or {}).get('bindings') or ()
            if isinstance(b, dict) and b.get('relation') == 'verifies' and b.get('status') == 'confirmed'}


def _revision(value):
    """A record's revision when it is a usable integer (not bool, at most MAX_REVISION), else None."""
    revision = value.get('revision') if isinstance(value, dict) else None
    return revision if type(revision) is int and 1 <= revision <= MAX_REVISION else None


def _check_final(snapshot, repairing):
    """check_model, unchanged. A repair request's refusal names the broken records it leaves."""
    try:
        return check_model(snapshot)
    except ApplyError as exc:
        if not repairing or exc.code != 'INVALID_MODEL':
            raise
        checked = check_snapshot(snapshot)
        raise ApplyError('INVALID_MODEL', repair_incomplete_message(checked.broken, checked.errors)) from exc


def _repair_start(change, snapshot, repairs, journal):
    """Start check of a repair ChangeSet (architecture #9's one exception).

    Only repair operations, no rollback or restructuring. The current model may hold only
    the errors of its own target files and their cascade (repair_blockers); anything else is
    INVALID_MODEL. The final check of the result stays the full check_model.
    """
    if any(op['action'] != 'repair' for op in change['operations']):
        raise ApplyError('INVALID_OPERATION', 'a repair ChangeSet holds only repair operations')
    if change.get('reverts') or 'restructuring' in change:
        raise ApplyError('INVALID_OPERATION', 'a repair ChangeSet cannot be a rollback or a restructuring')
    checked = check_snapshot(snapshot)
    blocking, others = repair_blockers(checked, repair_targets(checked, {p: op['targetId'] for p, op in repairs.items()}))
    if blocking:
        raise ApplyError('INVALID_MODEL', repair_incomplete_message(others, blocking))
    if CONFIG_PATH in repairs and config_entry(snapshot) is not None:
        # A broken config is never the policy: the start model reads the config `init` writes, so approval and
        # content-policy migration are judged against it (docs/apply-engine.md, config 복구).
        from .project import default_config  # late: project imports validation
        return ModelQuery.from_snapshot(dict(snapshot, **{CONFIG_PATH: encode_json(default_config())}), checked), checked
    return ModelQuery.from_snapshot(snapshot, checked), checked


def repair_journal(project, *, write=True, index=None):
    """What a repair reads of the journal: the index, its per-path writes and a cache of checked history.

    The index is rebuilt from every manifest, never served from cache/: the head write it names
    decides what a restore writes, and _journal_item checks only that write. `write=False` keeps a
    reader (validate-proposal, `--draft-out`) from saving it. A display (`--check`, the GUI) passes
    the `index` it already read.
    """
    if index is None:
        index = transaction_index(project, write=write, fresh=True)
    writes, unindexed = journal_writes(index)
    journal = {'project': project, 'index': index, 'writes': writes, 'unindexed': unindexed, 'cache': {}}
    # The key clash check reads an edited holder's journaled key through checked history (model_repair.journaled_key).
    writes.reader = lambda path, transaction_id: _journal_item(journal, path, transaction_id)['after']
    return journal


def _journal_item(journal, path, transaction_id):
    """The checked manifest item of `path` in one committed write, read through history (never the bare manifest)."""
    from .history import HistoryError, HistoryQuery  # late: History reads the journal through this module
    index, cache = journal['index'], journal['cache']
    try:
        if 'history' not in journal:
            journal['history'] = HistoryQuery(journal['project'])
        if transaction_id not in cache:
            cache[transaction_id] = journal['history'].committed_snapshot(index[transaction_id]['changeSetId'])
    except HistoryError as exc:
        raise ApplyError(exc.code, f'journal of {path} cannot be read ({transaction_id}): {exc}') from exc
    evidence = cache[transaction_id]
    item = next((f for f in evidence['files'] if f.get('path') == path), None)
    if (evidence['transactionId'] != transaction_id or item is None or
            [item['beforeHash'], item['afterHash']] != index[transaction_id]['files'][path][:2]):
        raise ApplyError('INVALID_HISTORY', f'journal of {path} differs from its index ({transaction_id})')
    return item


def repair_reference(journal, path, record):
    """(checked journal items, head value) of one repair target: its last write, or every ambiguous candidate.

    The head value is None without a single last write. Committed journals the index could
    not summarize refuse every repair (INVALID_HISTORY).
    """
    if journal['unindexed']:
        raise ApplyError('INVALID_HISTORY', 'committed journals could not be summarized: '
                         + ', '.join(journal['unindexed']) + '; run inspan log to check them')
    head = record['headTransactionId']
    items = [_journal_item(journal, path, tx) for tx in ([head] if head else record.get('candidateTransactionIds', []))]
    return items, (items[0]['after'] if head else None)


def readable_document(raw):
    """(readable, document) of a file's bytes: (False, None) when absent or not JSON."""
    if raw is None:
        return False, None
    try:
        return True, decode_json(raw)
    except (ValueError, UnicodeError, RecursionError):
        return False, None


def repair_revision(items, current):
    """One above every usable revision known for the path: its journal befores and afters, and the file now."""
    known = [_revision(value) for item in items for value in (item['before'], item['after'])] + [_revision(current)]
    return max((r for r in known if r is not None), default=0) + 1


def _explained(pointer, errors):
    """Whether a changed field is one of the record's own errors (so restoring it is the repair, not a lost edit).

    An error at a field covers that field and everything under it. An error on an object
    (a missing required or an unexpected property) covers the child its message quotes.
    """
    for error in errors:
        at = error['pointer'].rstrip('/')
        if pointer == at or (at and pointer.startswith(at + '/')):
            return True
        parent, _, key = pointer.rpartition('/')
        if parent == at and repr(key.replace('~1', '/').replace('~0', '~')) in error['message']:
            return True
    return False


def dropped_edits(current, ref, errors):
    """Fields a journal restore changes beyond the record's errors: edits made outside Core that it drops.

    Compared with the journal value; the revision always changes and is left out.
    """
    from .history import field_changes  # late: History reads the journal through this module
    return [item['path'] for item in field_changes(current, ref)
            if item['path'] != '/revision' and not _explained(item['path'], errors)]


def kept_issue(kind, data, ref, current, skip=()):
    """The first KEPT field a rewrite changes against one journal value `ref`, or None.

    A field the journal value holds stays; one it lacks may only keep the broken file's value.
    `skip` names fields another check decides (a rekeyed rewrite's key and keyAliases).
    """
    for field in KEPT[kind]:
        if field in skip:
            continue
        if (data.get(field) != ref[field] if field in ref else
                field in data and not (isinstance(current, dict) and current.get(field) == data[field])):
            return field
    return None


def present_candidates(record, items):
    """[(transactionId, after)] of an ambiguous record's candidate writes that left a record (not a deletion)."""
    return [(tx, item['after']) for tx, item in zip(record.get('candidateTransactionIds', []), items)
            if isinstance(item.get('after'), dict)]


def rewrite_basis(kind, data, record, items, current):
    """(basis transaction, None, value) of an ambiguous rewrite: the first candidate in sort order whose
    managed fields (KEPT) `data` keeps; (first candidate, its first changed field, value) when none does;
    None when no candidate left a record.
    """
    present = present_candidates(record, items)
    issues = [(tx, kept_issue(kind, data, after, current), after) for tx, after in present]
    return next((issue for issue in issues if issue[1] is None), issues[0] if issues else None)


NOT_DISCARDABLE = 'only a duplicate-id file can be discarded'
REKEY_FIELDS = ('key', 'keyAliases', 'revision')  # all a rekey changes of the journaled version


def reserved_keys(journal, snapshot):
    """Every key and keyAlias of a readable Node or trash file in `snapshot`, read once per snapshot.

    Kept in the request's journal, so the rekeys of one request do not decode the store once each.
    """
    found = journal.get('reservedKeys')
    if found is None or found[0] is not snapshot:
        found = journal['reservedKeys'] = (snapshot, frozenset(reserved_node_keys(None, snapshot=snapshot)))
    return found[1]


def check_rekey(data, ref, route, snapshot, path, journal):
    """A rekey writes the journaled version with a new, free key and the old key as its last keyAlias.

    Nothing else changes (lifecycle and timestamps included); check_new_key judges the key.
    """
    if document_hash({k: v for k, v in data.items() if k not in REKEY_FIELDS}) != \
            document_hash({k: v for k, v in ref.items() if k not in REKEY_FIELDS}):
        raise ApplyError('INVALID_OPERATION', f'a rekey changes only the key of the journaled version: {path}')
    check_new_key(data, ref, route, snapshot, path, journal)


def check_new_key(data, ref, route, snapshot, path, journal):
    """The key of a rekeyed Node: a rekey, or a rewrite of a later holder of a journaled key clash.

    The journaled key moves to the end of keyAliases. The new key has the layer's prefix and is not
    reserved: no readable Node or trash file holds it as key or keyAlias (KEY_CONFLICT when one took
    it after the rekey was planned). Apply rebuilds the check under its gate; two new keys of one
    request that are equal fail the final check as a duplicate key.
    """
    old = route['key']
    if ref.get('key') != old:
        raise ApplyError('INVALID_OPERATION', f'the journaled key of {path} is not {old}; run inspan repair --check')
    aliases = [*ref.get('keyAliases', []), old]
    if data.get('keyAliases') != aliases:
        raise ApplyError('INVALID_ENTITY', f'a rekey keeps the old key {old} as the last keyAlias: {path} needs '
                         f'keyAliases {aliases}')
    if data['key'] == old or not data['key'].startswith(PREFIX[data['layer']] + '-'):
        raise ApplyError('INVALID_ENTITY', f'a rekey gives {path} a new key of layer {data["layer"]} '
                         f'({PREFIX[data["layer"]]}-…), not {data["key"]}')
    if data['key'] in reserved_keys(journal, snapshot):
        raise ApplyError('KEY_CONFLICT', f'the new key {data["key"]} of {path} is already held by a Node or trash '
                         'entry (as key or keyAlias); most likely it was taken after this rekey was planned. Prepare '
                         'the rekey again (inspan repair, or compile its Proposal again) to get a free key.')


def check_merge(data, current, route, snapshot, path, revision):
    """A merge writes the first-created Artifact of a duplicate path with the bindings and units of every other
    holder (artifact_model.merge_artifacts), one revision up, and changes nothing else."""
    others = [readable_document(snapshot.get(other))[1] for other in route['paths']]
    try:
        merged = dict(merge_artifacts(current, others), revision=revision)
    except (ValueError, KeyError, TypeError) as exc:
        raise ApplyError('INVALID_OPERATION', f'{path} cannot take the bindings of {", ".join(route["paths"])}: '
                         f'{exc}') from exc
    if document_hash(data) != document_hash(merged):
        raise ApplyError('INVALID_OPERATION', f'a merge writes {path} with the bindings and units of '
                         f'{", ".join(route["paths"])} and changes nothing else; prepare it again (inspan repair)')


def _complete_path_discard(item, summaries, snapshot, after):
    """A discard of a later-created holder of a duplicate Artifact path: the same ChangeSet must merge its
    bindings and units into the first-created Artifact. Fills keptPaths and the diff against the merged
    Artifact; returns (the JSON Pointers of what the merge does not keep of it, its file path and the merged
    Artifact's when they are spelled differently, else None)."""
    from .history import field_changes  # late: History reads the journal through this module
    merges = [s for s in summaries if s['source'] == 'merge' and item['path'] in s['mergedPaths'] and s['path'] in after]
    if not merges:
        raise ApplyError('INVALID_OPERATION', f'a discard of {item["path"]} needs the merge of its bindings in the same '
                         'ChangeSet: the first-created Artifact of its file takes them (inspan repair --check prints '
                         'the command)')
    kept = merges[0]['path']
    removed, value = readable_document(snapshot[item['path']])[1], readable_document(after[kept])[1]
    item['keptPaths'] = [kept]
    item['changes'] = field_changes(removed, value)
    start = readable_document(snapshot[kept])[1]
    others = [readable_document(snapshot[other])[1] for other in merges[0]['mergedPaths']]
    spelled = (removed['path'], value['path']) if removed['path'] != value['path'] else None
    return merge_losses(start, others).get(item['recordId'], []), spelled


def _discard_summary(op, raw, record, head):
    """The prepared summary of a discard: the removed file and the id it held (keptPaths and the diff
    against the kept holder come from complete_discards, once every operation is known)."""
    _, current = readable_document(raw)
    summary = {
        'path': op['path'], 'entity': op['entity'], 'targetId': op['targetId'], 'source': 'discard',
        'state': record['state'], 'cause': record['cause'], 'errors': record['errors'],
        'errorCount': record['errorCount'], 'byteHash': op['beforeFileHash'], 'size': len(raw), 'headTransactionId': head,
        'revision': {'from': _revision(current), 'to': None}, 'changes': None, 'journalChanges': None,
        'recordId': current['id'],
    }
    return summary


def complete_discards(summaries, partition, snapshot, after):
    """Fill each discard summary's keptPaths and its diff against the kept holder; return (warnings, differs).

    Discard removes a copy, never the record: every id a ChangeSet discards must still be held by
    a file it keeps (INVALID_OPERATION otherwise). `differs` is True when some discarded copy holds
    other content than the record kept (destructive_change); its bytes stay in the journal.
    A discarded holder of a duplicate Artifact path is another record: the same ChangeSet must merge its
    bindings and units into the Artifact that keeps the file (_complete_path_discard), and a merge without
    the discard of every other holder is refused.
    """
    from .history import field_changes  # late: History reads the journal through this module
    discarded = {item['path'] for item in summaries if item['source'] == 'discard'}
    warnings, differs = [], False
    for item in summaries:
        left = [path for path in item.get('mergedPaths', ()) if path not in discarded]
        if left:
            raise ApplyError('INVALID_OPERATION', f'a merge into {item["path"]} discards every other Artifact of its '
                             f'file in the same ChangeSet: {", ".join(left)} (inspan repair --check prints the command)')
    for item in sorted((s for s in summaries if s['source'] == 'discard'), key=lambda s: s['path']):
        kind, record_id = item['entity'], item['recordId']
        if item['cause'] == DUPLICATE_PATH:
            lost, spelled = _complete_path_discard(item, summaries, snapshot, after)
            if spelled:
                # Core reads paths that differ only in letter case or Unicode form as one file; a file system may not.
                warnings.append(f'Discard {item["path"]}: it registers the file as {spelled[0]}, the merged '
                                f'{item["keptPaths"][0]} as {spelled[1]}. Check that they are one file before approving: '
                                f'afterwards only {spelled[1]} is registered.')
            if lost:
                differs = True
                shown = ', '.join(lost[:5]) + (', …' if len(lost) > 5 else '')
                warnings.append(f'Discard {item["path"]}: the merged {item["keptPaths"][0]} does not keep its {shown}; '
                                'the discarded bytes leave the model and stay only in the journal (inspan diff).')
            continue
        holders = sorted(e['path'] for e in partition.broken
                         if e['cause'] == 'duplicate_id' and (e['entity'], e['id']) == (kind, record_id))
        kept = [path for path in holders if path not in discarded and path in after and
                isinstance(readable_document(after[path])[1], dict) and
                readable_document(after[path])[1].get('id') == record_id]
        if not kept:
            raise ApplyError('INVALID_OPERATION', f'a discard keeps one holder of the id: no file would hold {kind} '
                             f'{record_id} ({", ".join(holders)} are discarded or rewritten); keep one of them')
        removed, value = readable_document(snapshot[item['path']])[1], readable_document(after[kept[0]])[1]
        item['keptPaths'] = kept
        item['changes'] = field_changes(removed, value)
        lost = [change['path'] for change in item['changes'] if change['path'] != '/revision']
        if lost:
            differs = True
            shown = ', '.join(lost[:5]) + (', …' if len(lost) > 5 else '')
            warnings.append(f'Discard {item["path"]}: its content differs from the kept {kept[0]} at {shown}; the '
                            'discarded bytes leave the model and stay only in the journal (inspan diff).')
    return warnings, differs


def check_repair_operation(op, snapshot, partition, journal):
    """Check one repair against the file as it is now; return (data, journal value, prepared summary).

    The precondition is the file's byte hash. The target must be broken as
    `inspan repair --check` judges it, with the route the operation uses available, and the
    operation must replace the path's current last write. The revision is one above every
    usable revision known for the path; a journal repair restores that write unchanged. A rewrite of
    a record with no single last write keeps one candidate's managed fields (basisTransactionId).
    A discard (source discard) removes a duplicate-id copy, or an Artifact whose file an earlier-created Artifact
    registers too, and writes nothing: (None, None, summary).
    A rekey (source rekey) writes the journaled version with a new key, the old one appended to keyAliases.
    A merge (source merge) writes the first-created Artifact of a duplicate path, as it is now, with the other
    holders' bindings and units: (data, the Artifact now, summary).
    Compile and validate-proposal run the same check on a repair Proposal's operations.
    """
    kind, target, path = op['entity'], op['targetId'], op['path']
    raw = snapshot.get(path)
    if byte_hash(raw) != op['beforeFileHash']:
        raise ApplyError('PRECONDITION_CONFLICT', f'file changed since the repair was planned: {path}')
    record = repair_target(snapshot, partition, journal['writes'], path)
    if record is None:
        entry = next((e for e in partition.broken if e['path'] == path), None)
        if entry is not None and not in_scope(entry):
            raise ApplyError('INVALID_OPERATION', f'repair does not cover a {kind} file broken by {entry["cause"]}: {path}')
        if raw is None:
            raise ApplyError('INVALID_OPERATION', f'repair does not restore a missing {kind} file: {path}')
        raise ApplyError('INVALID_OPERATION', f'repair target is not broken: {path}; use an update')
    route = (record['routes'].get(op['source'], {'available': False, 'reason': NOT_DISCARDABLE if op['source'] == 'discard'
                                                 else NOT_MERGEABLE if op['source'] == 'merge' else NOT_REKEYABLE})
             if op['source'] in ('discard', 'rekey', 'merge') else
             record['routes']['journal' if op['source'] == 'journal' else 'proposal'])
    if not route['available']:
        reason = route['reason']
        if reason == 'the Node was permanently erased':
            raise ApplyError('PERMANENTLY_ERASED', f'{reason}: {path}')
        if reason.startswith('not broken'):
            raise ApplyError('INVALID_OPERATION', f'repair target is {reason}: {path}')
        raise ApplyError('INVALID_OPERATION', f'{op["source"]} repair is not available for {path}: {reason}')
    head = record['headTransactionId']
    if op['replacesTransactionId'] != head or (op['source'] == 'journal' and op['sourceTransactionId'] != head):
        raise ApplyError('PRECONDITION_CONFLICT', f'journal head changed: {path} (last write {head or "none"})')
    if op['source'] == 'discard':
        return None, None, _discard_summary(op, raw, record, head)
    items, ref = repair_reference(journal, path, record)
    readable, current = readable_document(raw)
    expected = repair_revision(items, current)
    data, basis = deepcopy(op['data']), None
    try:
        validate_entity(data, f'{kind}.schema.json')
    except CompileError as exc:
        raise ApplyError('INVALID_ENTITY', str(exc)) from exc
    if (target != CONFIG_ID) if kind == 'config' else (data['id'] != target):
        raise ApplyError('INVALID_ENTITY', f'repair data must keep the target id: {target}')
    if data['revision'] != expected:
        raise ApplyError('INVALID_ENTITY', f'repair revision must be {expected}: one above the journaled and current '
                         f'revisions of {path}')
    if op['source'] == 'journal':
        # Decision 2: the last approved state comes back as journaled, lifecycle included.
        if document_hash(data) != document_hash(dict(ref, revision=expected)):
            raise ApplyError('INVALID_OPERATION', f'a journal repair restores the journaled version: {path}')
    elif op['source'] == 'rekey':
        check_rekey(data, ref, route, snapshot, path, journal)
    elif op['source'] == 'merge':
        check_merge(data, current, route, snapshot, path, expected)
    else:
        # A later holder of a journaled key clash: a rewrite gets a new key as a rekey does.
        rekeyed = record['routes'].get('rekey', {'available': False})
        if rekeyed['available']:
            check_new_key(data, ref, rekeyed, snapshot, path, journal)
        if ref is not None:
            # A rewrite changes what an update could (never trust a hand-built ChangeSet): a field
            # the journal holds stays; one it lacks may only keep the broken file's value.
            field = kept_issue(kind, data, ref, current, ('key', 'keyAliases') if rekeyed['available'] else ())
            if field is not None:
                raise ApplyError('INVALID_ENTITY', f'a rewrite keeps {field} as journaled: {path}')
        elif record['state'] == 'ambiguous':
            # No single last write: the managed fields of one candidate stay (its key, layer and
            # type included), so a rewrite never invents them. Lifecycle is draft (below).
            basis = rewrite_basis(kind, data, record, items, current)
            if basis is not None and basis[1] is not None:
                raise ApplyError('INVALID_ENTITY', f'a rewrite keeps {basis[1]} as one journaled version: {path}')
        if kind == 'node':
            # A rewrite follows the update rules: changed design content of a reviewed Node is draft again.
            lifecycle = revise_node(ref, dict(data, lifecycle=ref['lifecycle']))['lifecycle'] if ref else 'draft'
            if data['lifecycle'] != lifecycle:
                raise ApplyError('INVALID_ENTITY', f'repair lifecycle must be {lifecycle}: {path}')
    from .history import field_changes  # late: History reads the journal through this module
    summary = {
        'path': path, 'entity': kind, 'targetId': target, 'source': op['source'], 'state': record['state'],
        'cause': record['cause'], 'errors': record['errors'], 'errorCount': record['errorCount'],
        'byteHash': op['beforeFileHash'], 'size': len(raw) if raw is not None else None, 'headTransactionId': head,
        'revision': {'from': _revision(current), 'to': expected},
        'changes': field_changes(current, data) if readable else None,
        'journalChanges': field_changes(ref, data) if ref is not None else None,
    }
    if basis is not None:
        summary['basisTransactionId'] = basis[0]
        summary['journalChanges'] = field_changes(basis[2], data)
    rekey = record['routes'].get('rekey', {'available': False})
    if op['source'] in ('rekey', 'proposal') and rekey['available']:
        summary['rekey'] = {'from': ref['key'], 'to': data['key'], 'keptPaths': list(rekey['keptPaths'])}
    if op['source'] in ('journal', 'rekey') and readable:
        entry = (config_entry(snapshot) if path == CONFIG_PATH else
                 next((e for e in partition.broken if e['path'] == path), None))
        dropped = dropped_edits(current, ref, entry['errors'] if entry else [])
        if dropped:
            summary['droppedEdits'] = dropped
    if op['source'] == 'merge':
        # The merged Artifact is a valid record read as it is now: that, not its journal value, is its before.
        summary['mergedPaths'] = list(route['paths'])
        return data, current, summary
    return data, ref, summary


def _check_unapplied(change):
    """Refuse a ChangeSet that is not a valid, unapplied, executable plan (before the model is read)."""
    try:  # _rebuild_operations reports duplicate IDs, patches and references with their own codes
        validate_entity(change, 'changeset.schema.json', rules=False)
    except CompileError as exc:
        raise ApplyError('INVALID_CHANGESET', str(exc)) from exc
    issues = repair_operation_issues(change)
    if issues:
        raise ApplyError('INVALID_CHANGESET', 'changeset.schema.json: ' + '; '.join(issues))
    if change['status'] not in ('planned', 'awaiting_approval', 'approved'):
        raise ApplyError('INVALID_STATE', 'only an unapplied ChangeSet may be prepared')
    if change.get('erasedNodeIds') or any(op['action'] == 'erased' for op in change['operations']):
        raise ApplyError('PERMANENTLY_ERASED', 'redacted history cannot be executed')
    if change['approval']['status'] == 'rejected':
        raise ApplyError('APPROVAL_REJECTED', 'ChangeSet approval was rejected')
    if change.get('appliedAt'):
        raise ApplyError('INVALID_STATE', 'an unapplied ChangeSet cannot have appliedAt')


def _check_not_executed(project, change, snapshot):
    """Return the stored ChangeSet paths by id; refuse a ChangeSet with an execution history."""
    recorded = recorded_changes(snapshot)
    history_paths = {change_id: path for change_id, (path, _) in recorded.items()}
    if change['id'] in recorded:
        stored = recorded[change['id']][1]
        if stored['status'] not in ('planned', 'awaiting_approval', 'approved'):
            raise ApplyError('DUPLICATE_CHANGESET', 'ChangeSet already has an execution history')
        # An unapplied status is no approval (approval_for); prepare may settle it, the plan stays the same.
        if {**stored, 'status': None} != {**change, 'status': None}:
            raise ApplyError('CHANGESET_CONFLICT', 'stored plan differs; use a new ChangeSet ID')
    for transaction_id, entry in transaction_index(project).items():
        if entry.get('partial'):
            entry = load_manifest(project, transaction_id)
        if entry['status'] == 'committed' and entry['changeSetId'] == change['id']:
            raise ApplyError('DUPLICATE_CHANGESET', f'ChangeSet is already committed: {transaction_id}')
    return history_paths


class _Effects:
    """What the operations of one ChangeSet do, rebuilt from the start snapshot by _rebuild_operations."""

    def __init__(self, snapshot):
        self.after = dict(snapshot)
        self.updates = {}
        self.touched = set()
        self.seeds = []
        self.edge_sources = set()
        self.affected = set()
        # Rollbacks are judged by their actual effects like any change; Balanced still
        # reviews every rollback and Strict still requires approval.
        self.risks = set()
        # risk -> IDs of the operations whose rebuilt before/after raised it (approval requiredBy operationIds).
        # Whole-change risks (a restructuring, a schema migration, a discard that differs) name no operation.
        self.risk_operations = {}
        self.lifecycle_changes = []
        self.operations = []  # (op, before, data) per operation: the approval classifier's effects
        self.repair_seeds, self.repair_sources, self.repair_summaries, self.repair_nodes = [], set(), [], {}
        self.analysis = ImpactAnalysis()
        # The x-important entries the change breaks (important.important_records: approvalRequirement.importantChanges).
        self.important = []
        self.questions = []
        self.human_terminal = set()

    def risk(self, name, op):
        """Record `name` as raised by operation `op` (its ID goes to requiredBy)."""
        self.risks.add(name)
        if op is not None and isinstance(op.get('id'), str):
            self.risk_operations.setdefault(name, set()).add(op['id'])

    def important_change(self, op, kind, before, after, *, restructured=False):
        """Raise the important_change risk when replacing Node `before` by `after` breaks one of its x-important
        entries (important.broken_important), and keep those entries (changed or removed) for the request."""
        if kind != 'node' or not isinstance(before, dict):
            return
        entries = broken_important(before, after, restructured=restructured)
        if not entries:
            return
        self.risk('important_change', op)
        for record in important_records(before, entries, after, restructured=restructured):
            found = next((item for item in self.important
                          if (item['nodeId'], item['path'], item['value']) == (record['nodeId'], record['path'],
                                                                               record['value'])), None)
            if found is None:
                self.important.append(record)
            elif record['change'] == 'removed':
                # A merge/split judged after the operation: the entry leaves with its Node (removed wins).
                found.clear()
                found.update(record)

    def question_change(self, op, kind, before, after, *, restructured=False):
        if kind != 'node' or not isinstance(before or after, dict):
            return
        from .inferred_record import question_changes
        for item in question_changes(before, after, node_id=(before or after)['id'], restructured=restructured):
            if item['change'] != 'owner_removed':
                self.risk('resolves_question', op)
            if item['ownerHuman'] and item['change'] not in ('resolved', 'answered_new'):
                self.human_terminal.add('x-inferred.owner')
            found = next((row for row in self.questions if (row['nodeId'], row['field'], row['id']) ==
                          (item['nodeId'], item['field'], item['id'])), None)
            if found is None:
                self.questions.append(item)
            elif restructured:
                found.update(item)


def _validated_data(op, kind):
    data = deepcopy(op['data'])
    try:
        validate_entity(data, f'{kind}.schema.json')
    except CompileError as exc:
        raise ApplyError('INVALID_ENTITY', str(exc)) from exc
    return data


def _repair_effect(op, snapshot, partition, journal, effects):
    """(path, journal value, data) of a repair; None for a discard, which is recorded here."""
    kind, target = op['entity'], op['targetId']
    # The broken bytes are never a "before" document: the journal value stands in for
    # lifecycle, risk and approval context (None without a single last write).
    data, before, summary = check_repair_operation(op, snapshot, partition, journal)
    path = op['path']
    effects.repair_summaries.append(summary)
    if op['source'] == 'discard':
        # A copy leaves; the record it duplicates stays (complete_discards), so the policy
        # context is that record, not the file stem. Nothing is seeded or touched.
        if kind == 'node':
            effects.affected.add(summary['recordId'])
        effects.operations.append((op, None, None))
        effects.updates[path] = None
        effects.after.pop(path)
        return None
    if removes_design_content(kind, before, data):
        effects.risk('destructive_change', op)
    if kind == 'node' and before is not None:
        effects.repair_nodes[target] = before
    elif kind == 'trash' and before is not None:
        # The broken entry's Node is in no trash table: the journaled entry gives its policy context.
        effects.repair_nodes[before['node']['id']] = before['node']
    # A journal repair restores the last approved state and seeds nothing; a rewrite
    # seeds like an update, judged on the final graph (the target is absent from the start).
    if kind == 'node' and op['source'] == 'proposal':
        effects.repair_seeds.append((target, effects.analysis.node_change(target, 'repair')))
    return path, before, data


def _restore_effect(project, op, before, paths, snapshot, query, effects):
    """(path, data) of a restore: whole rollback or an exact paired trash restoration was checked before."""
    kind, target = op['entity'], op['targetId']
    data = _validated_data(op, kind)
    folder = 'trash/nodes' if kind == 'trash' else f'model/{kind}s'
    path = paths[kind].get(target, f'{folder}/{target}.json')
    if before is None and (path in snapshot or read_optional(project, path) is not None):
        raise ApplyError('TARGET_EXISTS', f'restore path is occupied: {path}')
    if removes_design_content(kind, before, data):
        effects.risk('destructive_change', op)
    if weakens_rule(kind, before, data):
        effects.risk('weakens_rule', op)
    effects.important_change(op, kind, before, data)
    if kind == 'node':
        # Only a Node of the start model can reach dependents (compute_impacts skips the rest).
        seed = effects.analysis.node_change(target, 'restore') if target in query.nodes else None
        effects.seeds.append((target, seed))
    return path, data


def _folded(path):
    return unicodedata.normalize('NFC', path).casefold()


def _refuse_folded_collision(path, folded_paths):
    """A create path that differs from another model path only by letter case (or Unicode form) is one file on a
    case-insensitive file system (macOS and Windows by default): the second write would replace the first record
    while the journal records two. Refused against the start model and the other creates of the request
    (`folded_paths`: folded path -> path, extended here), on every platform, so a model made on Linux still opens
    on macOS."""
    folded = _folded(path)
    other = folded_paths.get(folded)
    if other is not None and other != path:
        raise ApplyError('TARGET_EXISTS', f'create path {path} differs from {other} only by letter case: '
                         'both name one file on a case-insensitive file system; choose another ID')
    folded_paths[folded] = path


def _create_effect(project, op, paths, reserved, snapshot):
    """(path, data) of a create: a new id at a free path, revision 1, a draft Node or a usable Edge."""
    kind, target = op['entity'], op['targetId']
    if target in paths[kind]:
        raise ApplyError('TARGET_EXISTS', f'{kind} already exists: {target}')
    if kind == 'node' and target in reserved:
        raise ApplyError('RETIRED_ID', 'Node identity has prior committed history; use a verified restoration')
    if any(field in op for field in ('patch', 'beforeHash', 'expectedRevision')):
        raise ApplyError('INVALID_OPERATION', 'create contains update preconditions')
    data = _validated_data(op, kind)
    if data['id'] != target or data['revision'] != 1:
        raise ApplyError('INVALID_ENTITY', 'create requires matching ID and revision 1')
    if kind == 'node' and data['lifecycle'] != 'draft':
        raise ApplyError('INVALID_ENTITY', 'new Nodes must start as draft')
    if kind == 'edge' and data['status'] not in ('confirmed', 'suggested'):
        raise ApplyError('INVALID_ENTITY', 'new Edges must be confirmed or suggested')
    path = f'trash/nodes/{target}.json' if kind == 'trash' else f'model/{kind}s/{target}.json'
    if path in snapshot or read_optional(project, path) is not None:
        raise ApplyError('TARGET_EXISTS', f'create path is occupied: {path}')
    return path, data


def _existing_effect(project, op, paths, snapshot, effects):
    """(path, before, data) of an update, delete or transition of a record bound by revision and beforeHash."""
    kind, action, target = op['entity'], op['action'], op['targetId']
    analysis = effects.analysis
    if target not in paths[kind]:
        raise ApplyError('MISSING_TARGET', f'{kind} does not exist: {target}')
    if 'data' in op or (action == 'delete' and 'patch' in op):
        raise ApplyError('INVALID_OPERATION', 'unexpected data or patch')
    if 'beforeHash' not in op:
        raise ApplyError('MISSING_PRECONDITION', 'update/delete/transition requires beforeHash')
    path = paths[kind][target]
    before = decode_json(snapshot[path])
    if before['revision'] != op['expectedRevision'] or digest(before) != op['beforeHash']:
        raise ApplyError('PRECONDITION_CONFLICT', f'revision or beforeHash changed: {target}'
                         + stale_detail(project, path, snapshot[path], op['expectedRevision'], before['revision']))
    if action == 'delete':
        data = None
        if removes_design_content(kind, before, None):
            effects.risk('destructive_change', op)
        if weakens_rule(kind, before, None):
            effects.risk('weakens_rule', op)
        effects.important_change(op, kind, before, None)
        if kind == 'node':
            effects.seeds.append((target, analysis.node_change(target, 'delete')))
    elif action == 'transition':
        transition = op['transition']
        if before['lifecycle'] != transition['from']:
            raise ApplyError('PRECONDITION_CONFLICT', f'lifecycle changed: {target}')
        try:
            data = transition_node(before, transition['from'], transition['to'])
        except LifecycleError as exc:
            raise ApplyError('INVALID_TRANSITION', str(exc)) from exc
        effects.seeds.append((target, analysis.node_change(target, 'lifecycle')))
        if weakens_rule(kind, before, data):
            effects.risk('weakens_rule', op)
        effects.important_change(op, kind, before, data)
    else:
        try:
            patcher = {'node': json_patch, 'edge': edge_patch, 'view': view_patch, 'artifact': artifact_patch,
                       'config': config_patch}[kind]
            data = patcher(before, op['patch'])
        except (CompileError, KeyError, ValueError, TypeError) as exc:
            raise ApplyError('INVALID_PATCH', str(exc)) from exc
        if kind == 'node':
            data = revise_node(before, data)
            changed_paths = None if data['lifecycle'] != before['lifecycle'] else changed_patch_paths(before, op['patch'])
            # An edit of /content/x-* annotation keys only seeds nothing (impact_paths.annotation_path).
            changed_paths = analysis.node_change(target, 'content' if changed_paths else 'lifecycle', changed_paths)
            if changed_paths is not False:
                effects.seeds.append((target, changed_paths))
        else:
            data['revision'] = before['revision'] + 1
            try:
                validate_entity(data, f'{kind}.schema.json')
            except CompileError as exc:
                raise ApplyError('INVALID_ENTITY', str(exc)) from exc
        # Judged after the result is schema-valid (Nodes are fully checked with
        # the final model below; only summary/content are read here).
        if removes_design_content(kind, before, data):
            effects.risk('destructive_change', op)
        if weakens_rule(kind, before, data):
            effects.risk('weakens_rule', op)
        effects.important_change(op, kind, before, data)
    return path, before, data


def _record_effect(effects, op, path, before, data):
    """Record one rebuilt operation: policy context, impact seeds, lifecycle changes and the write."""
    kind, action, target = op['entity'], op['action'], op['targetId']
    analysis = effects.analysis
    effects.operations.append((op, before, data))
    if action != 'repair':
        effects.question_change(op, kind, before, data)
    if kind == 'node':
        effects.touched.add(target)
        effects.affected.add(target)
        if before is not None and data is not None and before['lifecycle'] != data['lifecycle']:
            effects.lifecycle_changes.append({
                'nodeId': target, 'from': before['lifecycle'], 'to': data['lifecycle'],
                'fromRevision': before['revision'], 'toRevision': data['revision'],
                'reason': 'rollback_restore' if action == 'restore' else
                          'explicit_transition' if action == 'transition' else 'content_changed',
            })
    elif kind == 'edge':
        versions = [value for value in (before, data) if value is not None]
        for edge in versions:
            effects.affected.update((edge['from'], edge['to']))
        # As in the Compiler: creating, changing or removing an Edge with no propagating version
        # (suggested, rejected or related_to) changes no dependency ground, so it seeds no candidate.
        if action == 'repair':
            if op['source'] == 'proposal':
                for edge in versions:
                    effects.repair_seeds.append((edge['from'], analysis.node_change(edge['from'], 'repair')))
                    effects.repair_sources.add(edge['from'])
        else:
            change_kind = action if action in ('create', 'update', 'delete') else (
                'create' if before is None else 'delete' if data is None else 'update')
            for source in analysis.relation_change(change_kind, before, data):
                effects.seeds.append((source, None))
                effects.edge_sources.add(source)
    elif kind == 'view':
        # Presentation edits require policy review of removed/added references,
        # but do not seed design dependency propagation or touch Node revisions.
        versions = [value for value in (before, data) if value is not None]
        for view in versions:
            effects.affected.update(referenced_nodes(view))
    elif kind == 'artifact':
        # Removed and added bindings contribute policy (only the changed ones for a binding-only update);
        # no Node content edit.
        effects.affected.update(artifact_policy_nodes(before, data))
    elif kind == 'trash':
        for entry in (before, data):
            if entry is not None:
                effects.affected.add(entry['node']['id'])
    raw = encode_json(data) if data is not None else None
    effects.updates[path] = raw
    if raw is None:
        effects.after.pop(path)
    else:
        effects.after[path] = raw


def _rebuild_operations(project, change, snapshot, query, paths, reserved, repair_context, rollback, effects):
    """Rebuild each operation's result from the start snapshot into `effects`; nothing the caller sent is trusted."""
    partition, journal = repair_context
    op_ids = [op['id'] for op in change['operations']]
    if len(op_ids) != len(set(op_ids)):
        raise ApplyError('DUPLICATE_OPERATION', 'operation IDs must be unique')
    targets = set()
    folded_paths = None  # folded path -> path of the start model and this request's creates, built on the first create
    for op in change['operations']:
        kind, action, target = op['entity'], op['action'], op['targetId']
        if (kind, action) not in SUPPORTED and not (rollback and (action == 'restore' or (kind, action) == ('node', 'delete'))):
            raise ApplyError('UNSUPPORTED_OPERATION', f'unsupported operation: {kind}/{action}')
        if op.get('causedByOperationId') and op['causedByOperationId'] not in op_ids:
            raise ApplyError('INVALID_REFERENCE', 'unknown causedByOperationId')
        if (kind, target) in targets:
            raise ApplyError('DUPLICATE_OPERATION', 'only one operation per entity is supported')
        targets.add((kind, target))
        before = decode_json(snapshot[paths[kind][target]]) if target in paths[kind] else None
        if action == 'repair':
            effect = _repair_effect(op, snapshot, partition, journal, effects)
            if effect is None:
                continue
            path, before, data = effect
        elif action == 'restore':
            path, data = _restore_effect(project, op, before, paths, snapshot, query, effects)
        elif action == 'create':
            path, data = _create_effect(project, op, paths, reserved, snapshot)
            if folded_paths is None:
                folded_paths = {_folded(name): name for name in snapshot}
            _refuse_folded_collision(path, folded_paths)
        else:
            path, before, data = _existing_effect(project, op, paths, snapshot, effects)
        _record_effect(effects, op, path, before, data)


def _check_trigger(change, query, repairs):
    trigger = change['trigger']
    trigger_tables = {'node': query.nodes, 'edge': query.edges, 'view': query.views, 'artifact': query.artifacts,
                      'config': {'project': query.config}}
    # A repair target is absent from the start model, so it may still be the trigger.
    repaired_keys = {(op['entity'], op['targetId']) for op in repairs.values()}
    if (trigger['entity'] != 'external' and trigger['targetId'] not in trigger_tables[trigger['entity']] and
            (trigger['entity'], trigger['targetId']) not in repaired_keys):
        raise ApplyError('INVALID_REFERENCE', 'trigger target is missing')


def _recompute_impacts(change, query, final_query, effects):
    """Return ({nodeId: impact}, hops): the plan's impacts checked, then Core's own recomputation over them."""
    analysis = effects.analysis
    impacts = {item['nodeId']: deepcopy(item) for item in change['impacts']}
    if len(impacts) != len(change['impacts']):
        raise ApplyError('INVALID_REFERENCE', 'duplicate impact Node')
    hop_issue = check_hops(change.get('impactHops'), query.edges, final_query.edges)
    if hop_issue:
        raise ApplyError('INVALID_REFERENCE', hop_issue)
    for item in impacts.values():
        if item['nodeId'] not in final_query.nodes:
            raise ApplyError('INVALID_REFERENCE', 'impact Node is missing')
        if any(eid not in query.edges and eid not in final_query.edges for eid in item.get('viaEdgeIds', [])):
            raise ApplyError('INVALID_REFERENCE', 'impact Edge is missing')
    computed, hops = compute_impacts(query, effects.seeds, list(final_query.edges.values()), effects.touched,
                                     effects.edge_sources | analysis.direct, analysis)
    if effects.repair_seeds or effects.repair_sources:
        repaired_items, repaired_hops = compute_impacts(final_query, effects.repair_seeds,
                                                        list(final_query.edges.values()), effects.touched,
                                                        effects.repair_sources, analysis)
        computed += repaired_items
        hops |= repaired_hops
    if change.get('impactHops'):
        # A plan-only item (one Core does not recompute) keeps its route as an explicit list:
        # the request's hops are Core's own, not the plan's.
        index = hop_index(change['impactHops'])
        recomputed = {item['nodeId'] for item in computed}
        for nid, item in impacts.items():
            if nid not in recomputed and 'viaEdgeIds' not in item:
                item['viaEdgeIds'] = edge_ids(change, nid, index)
    for item in computed:
        if hops:
            item.pop('viaEdgeIds')
        impacts[item['nodeId']] = item
    return impacts, hops


def _policy_nodes(query, final_query, effects):
    """Return (before_nodes, policy_nodes) for approval; every affected Node must be in them.

    A removed Node still contributes its pre-deletion layer and lifecycle to
    approval. Referential integrity was checked against the final graph before.
    """
    before_nodes = {entry['node']['id']: entry['node'] for entry in query.trash.values()}
    before_nodes.update(query.nodes)
    before_nodes.update(effects.repair_nodes)
    policy_nodes = {**before_nodes, **final_query.nodes}
    if not effects.affected <= policy_nodes.keys():
        raise ApplyError('INVALID_REFERENCE', 'affected Node is missing')
    return before_nodes, policy_nodes


def _request_warnings(discard_warnings, restructured, rollback, repair_summaries):
    """This request's own warnings, in order; `repair_summaries` is None for a ChangeSet without repairs."""
    warnings = list(discard_warnings)
    if restructured:
        warnings.append('Declared restructuring is structurally checked; responsibility meaning and implementation remain unverified.')
    if rollback:
        warnings.append('Compensating rollback: restored Nodes are draft; semantic and implementation validation remain unverified.')
    if repair_summaries is not None:
        warnings.append('Repair: the replaced bytes stay in the journal (inspan trace, inspan diff); '
                        'a repair ChangeSet cannot be rolled back.')
        for summary in sorted(repair_summaries, key=lambda item: item['path']):
            if summary['source'] == 'merge':
                warnings.append(f'Merge {summary["path"]}: it takes the bindings and units of {", ".join(summary["mergedPaths"])}, '
                                'which are discarded. After the apply, observe its file again (inspan artifact-observation '
                                f'record {summary["targetId"]}; with --reason when its bytes did not change): the '
                                'observations of a discarded Artifact no longer count.')
                # The holders are merged as they are now: one Core did not write last (edited, unrecorded, ambiguous)
                # brings its outside edits into the merged Artifact, so the approver is told to look.
                holders = [summary] + [s for s in repair_summaries if s['source'] == 'discard' and
                                       s.get('keptPaths') == [summary['path']]]
                touched = [f'{s["path"]} ({s["state"]})' for s in sorted(holders, key=lambda s: s['path'])
                           if s['state'] != 'journaled']
                if touched:
                    warnings.append(f'Merge {summary["path"]}: {", ".join(touched)} {"is" if len(touched) == 1 else "are"} '
                                    'not as Core last wrote; the merge takes each file as it is now, edits made outside '
                                    'Core included. Compare them before approving (inspan repair --check explains each '
                                    'state).')
            if summary.get('droppedEdits'):
                shown = ', '.join(summary['droppedEdits'][:5]) + (', …' if len(summary['droppedEdits']) > 5 else '')
                draft = shlex.join(['inspan', 'repair', '--draft-out', DRAFT_FILE, summary['path']])
                warnings.append(f'Repair {summary["path"]}: restoring the journaled version drops the outside edits '
                                f'to {shown}; to keep them, rewrite it with a Proposal ({draft}).')
    return warnings


def _request_model_warnings(lines, change, affected, query, final_query, history_paths):
    """The final model's warnings scoped to the records this request writes or reviews (scope_model_warnings)."""
    scope = {op['targetId'] for op in change['operations']} | affected | {change['trigger']['targetId']}
    if any(op['entity'] == 'config' for op in change['operations']):
        scope |= final_query.nodes.keys()  # bindings and limits may have moved for every Node
    known = {'changeset': history_paths.keys(), 'record': {
        rid for table in ('nodes', 'edges', 'views', 'artifacts', 'trash')
        for model in (query, final_query) for rid in getattr(model, table)}}
    return scope_model_warnings(lines, scope, known, change['id'])


def _ordered_warnings(model_warnings, request_warnings):
    """The prepared warnings: model warnings first, this request's own warnings after.

    Apply tells them apart by the count of model warnings _prepare returns (rebuild_request compares only
    the request's own warnings), so this is the one place that orders them.
    """
    return model_warnings + request_warnings


def _authored_scopes(project, change, snapshot, query, final_query, effects):
    """{operation id: Node IDs} for every operation that carries `authoredFor`: the Nodes its confirmed bindings
    may name for Balanced to count them as additive (approval.artifact_review).

    Rebuilt here, never read from the caller: the Nodes this ChangeSet itself changes (its Node operations and
    the endpoints of its Edges, as artifact_observation.change_set_targets reads a ChangeSet) and, for a named
    `changeSetId`, the Nodes that ChangeSet changed while it is committed and not reverted (authored_scope), and
    the `nodeIds` (forNodes of a code-only fix) still live in the implementation layers (fix_scope), only while
    Core can show the file was written (artifact_observation.fix_written: a created Artifact, or bytes that differ
    from the latest observation), the proof the Compiler asked for. A scope that no longer holds is simply smaller,
    so the binding is reviewed like any confirmed binding.
    """
    marked = [op for op in change['operations'] if 'authoredFor' in op]
    if not marked:
        return {}
    from .artifact_observation import (authored_scope, change_set_targets, fix_scope,  # late: it imports this module
                                       fix_written)
    versions = [value for op, before, data in effects.operations if op['entity'] == 'edge'
                for value in (before, data) if value is not None]
    own = set(change_set_targets(final_query, change, versions)[0])
    named = {op['authoredFor']['changeSetId'] for op in marked} - {None}
    recorded = {change_id: authored_scope(project, snapshot, query, change_id)[1] for change_id in sorted(named)}
    written = {op['id']: (before, data) for op, before, data in effects.operations if op['entity'] == 'artifact'}

    def fixed(op):
        # `nodeIds` (forNodes, a code-only fix): only the Nodes still live and in implementation.layers after the
        # change, and only for a file Core sees written; a ChangeSet edited by hand gains nothing by naming them.
        node_ids = op['authoredFor'].get('nodeIds')
        if not node_ids or op['id'] not in written or not fix_written(project, *written[op['id']]):
            return set()
        return fix_scope(final_query.nodes, final_query.config, node_ids)
    return {op['id']: own | recorded.get(op['authoredFor']['changeSetId'], set()) | fixed(op) for op in marked}


def _approval_input(change, query, policy_nodes, before_nodes, impacts, effects, rollback, authored_scopes,
                    open_deferred=None, decider='person', ai_scope='standard'):
    """approval_requirement for this request. New settings take effect for subsequent transactions, never
    their own approval, so the policy is the start model's config. `open_deferred` (under config
    approval.deferReview: the deferred ChangeSets still open) lets the policy defer the person's review; `decider`
    (ai_decisions.effective_decider) adds whether an AI decision may approve it."""
    return approval_requirement(
        query.config, policy_nodes, effects.affected, effects.risks,
        operations=change['operations'], impacts=list(impacts.values()),
        before_nodes=before_nodes,
        operation_types=classify_operations(
            effects.operations, rollback=rollback,
            restructuring=change.get('restructuring', {}).get('kind'),
        ),
        effects=effects.operations, authored_scopes=authored_scopes, explain=True,
        risk_operations=effects.risk_operations, open_deferred=open_deferred, decider=decider,
        important=effects.important, questions=effects.questions, human_terminal=effects.human_terminal,
        ai_scope=ai_scope,
    )


def _prepared_request(project, change, impacts, hops, effects, requirement, warnings, content_validator):
    """The PreparedApply document without requestHash."""
    ordered = [impacts[nid] for nid in sorted(impacts)]
    prepared = {
        'schemaVersion': SCHEMA_VERSION, 'kind': 'prepared_apply', 'changeSet': change,
        'projectRoot': str(project.resolve()),
        'impacts': ordered,
        'impactAnalysis': effects.analysis.report(ordered),
        'approvalRequirement': requirement,
        'warnings': warnings,
        'contentValidation': content_validator.evidence(),
    }
    if hops:
        prepared['impactHops'] = sorted_hops(hops)
    if effects.lifecycle_changes:
        prepared['lifecycleChanges'] = sorted(effects.lifecycle_changes, key=lambda item: item['nodeId'])
    if effects.repair_summaries:
        prepared['repairs'] = sorted(effects.repair_summaries, key=lambda item: item['path'])
    return prepared


def _prepare(project, changeset, snapshot, *, settle_status=False, inverse=None):
    """Rebuild every proposed mutation; neither caller-supplied outputs nor impacts are trusted.

    `settle_status` (a new prepare, not Apply's rebuild of an approved request) records a compiled
    `awaiting_approval` plan that needs no approval as `planned`, so the request does not contradict
    its approvalRequirement. Apply rebuilds the status it was given. `inverse` is a rollback's
    operations its caller built on this snapshot (rollback.prepare_rollback); Apply rebuilds them.
    """
    change = deepcopy(changeset)
    _check_unapplied(change)
    from .ai_decisions import effective_decider, effective_ai_scope  # late: it imports this module
    decider = effective_decider(project, snapshot)
    ai_scope = effective_ai_scope(project, snapshot)
    if change.get('aiDecisions') and decider != 'ai':
        # A plan compiled under the AI decider is not applied after a person turned it off.
        raise ApplyError('AI_DECIDES_OFF', 'this ChangeSet carries aiDecisions (conflicts or questions an AI decided), '
                         'and AI decision mode is off (config approval.decider is not ai, or config.json differs from '
                         'its journal): a person decides them; compile the Proposal again without aiDecisions')
    repairs = repair_operations(change)
    for op in repairs.values():
        if op['entity'] not in REPAIR_SCOPE and op['entity'] != 'config':
            raise ApplyError('UNSUPPORTED_OPERATION', f'unsupported operation: {op["entity"]}/repair '
                             f'(source {op["source"]})')
    partition = journal = None
    if repairs:
        journal = repair_journal(project)
        query, partition = _repair_start(change, snapshot, repairs, journal)
    else:
        query, _ = check_documents(snapshot)
    history_paths = _check_not_executed(project, change, snapshot)
    rollback = bool(change.get('reverts'))
    if rollback and 'restructuring' in change:
        raise ApplyError('INVALID_RESTRUCTURING', 'rollback uses its recorded whole inverse, not a new forward assignment')
    if rollback:
        # Late import keeps History's journal reader independent of planning.
        from .rollback import validate_rollback
        validate_rollback(project, change, snapshot, inverse)
    validate_trash_operations(change, query)
    # A repair ChangeSet creates nothing, and reserved_node_ids decodes every Node file.
    reserved = set() if repairs else reserved_node_ids(project, snapshot=snapshot)
    paths = {kind: entity_paths(snapshot, kind, skip=repairs)
             for kind in ('node', 'edge', 'view', 'artifact', 'trash', 'config')}
    effects = _Effects(snapshot)
    _rebuild_operations(project, change, snapshot, query, paths, reserved, (partition, journal), rollback, effects)
    from .draft_hold import stamp_errors
    for op, before, data in effects.operations:
        if op['entity'] == 'node' and op['action'] in ('create', 'update'):
            errors = stamp_errors(change['id'], before, data)
            if errors:
                raise ApplyError('HOLD_STAMP_MISMATCH', f'{op["id"]}: ' + '; '.join(errors))
    after = effects.after
    discard_warnings, differs = (complete_discards(effects.repair_summaries, partition, snapshot, after)
                                 if repairs else ([], False))
    if differs:
        effects.risks.add('destructive_change')
    check_new_keys(query, paths['node'], after, effects.operations)
    final_query, model_warnings = _check_final(after, bool(repairs))
    from .skeleton import skeleton_change_ops
    for op in skeleton_change_ops(query.nodes, final_query.nodes, change['operations'], rollback=rollback):
        effects.risk('skeleton_change', op)
        effects.human_terminal.add('skeleton')
    before_verifies = {node_id for artifact in query.artifacts.values() for node_id, _, _ in _verifies(artifact)}
    after_verifies = {node_id for artifact in final_query.artifacts.values() for node_id, _, _ in _verifies(artifact)}
    lost = (before_verifies - after_verifies) & {
        node_id for node_id, node in final_query.nodes.items() if node.get('lifecycle') != 'deprecated'}
    for op, before, data in effects.operations:
        if op['entity'] == 'artifact' and lost & {nid for nid, _, _ in _verifies(before) - _verifies(data)}:
            effects.risk('last_verifies', op)
    content_validator = ContentValidator(final_query.config)
    if migrates_content_policy(ContentValidator(query.config).policy(), content_validator.policy()):
        effects.risks.add('schema_migration')
    if 'restructuring' in change:
        from .restructuring import validate_restructuring, RestructuringError
        try:
            effects.affected.update(validate_restructuring(change['restructuring'], query, final_query,
                                                           change['operations']))
        except RestructuringError as exc:
            raise ApplyError(exc.code, str(exc)) from exc
        effects.risks.add('destructive_change')
        # A merged or split source keeps none of its x-important entries as they were marked.
        node_ops = {op['targetId']: op for op in change['operations'] if op['entity'] == 'node'}
        for source in change['restructuring']['sources']:
            effects.important_change(node_ops.get(source['nodeId']), 'node', query.nodes.get(source['nodeId']),
                                  final_query.nodes.get(source['nodeId']), restructured=True)
            effects.question_change(node_ops.get(source['nodeId']), 'node', query.nodes.get(source['nodeId']),
                                    final_query.nodes.get(source['nodeId']), restructured=True)
    _check_trigger(change, query, repairs)
    impacts, hops = _recompute_impacts(change, query, final_query, effects)
    effects.affected.update(impacts)
    before_nodes, policy_nodes = _policy_nodes(query, final_query, effects)
    request_warnings = _request_warnings(discard_warnings, 'restructuring' in change, rollback,
                                         effects.repair_summaries if repairs else None)
    # The IMPORTANT_CHANGE trail (key, path, value before and after, the words it was marked with): the GUI pending
    # card labels it, and the committed request keeps it in the journal (inspan history).
    request_warnings += [important_warning(record) for record in effects.important]
    model_warnings = _request_model_warnings(model_warnings, change, effects.affected, query, final_query,
                                             history_paths)
    warnings = _ordered_warnings(model_warnings, request_warnings)
    open_deferred = None
    if 'deferReview' in query.config['approval']:
        from .change_review import open_deferred as count_open  # late: it reads history through this module
        open_deferred = count_open(project, snapshot)
    requirement = _approval_input(change, query, policy_nodes, before_nodes, impacts, effects, rollback,
                                  _authored_scopes(project, change, snapshot, query, final_query, effects),
                                  open_deferred, decider, ai_scope)
    if lost:
        for rule in requirement.get('requiredBy', ()):
            if rule['rule'] == 'last_verifies':
                rule['nodeIds'] = sorted(lost)
                rule['operationIds'] = sorted(effects.risk_operations['last_verifies'])
    if settle_status and change['status'] == 'awaiting_approval' and not requirement['required']:
        change['status'] = 'planned'
    history_path = history_paths.get(change['id'], f'changes/{change["id"]}.json')
    prepared = _prepared_request(project, change, impacts, hops, effects, requirement, warnings, content_validator)
    prepared['requestHash'] = request_hash(prepared)
    return prepared, after, effects.updates, history_path, len(model_warnings), final_query


def prepare_apply(project, changeset, *, inverse=None):
    """Return a JSON-serializable review/approval request; do not mutate the model.

    `inverse`: a rollback's operations, built by the caller under the same gate (see _prepare).
    """
    with project_access(project) as root, validation_memo():
        return _prepare(root, changeset, read_snapshot(root), settle_status=True, inverse=inverse)[0]


APPROVAL_KEPT = ('status', 'approvedBy', 'approvedAt', 'approvedVia', 'reason', 'evidence', 'scope')  # copied into history


def ai_approval_refusal(prepared):
    """The ApplyError an AI decision (approvedVia ai_decision) of this prepared request gets, or None when an AI may
    approve it: never an erasure (AI_NOT_DECIDABLE); the request must carry approvalRequirement.aiDecision (Core
    counted the decider as ai when it prepared it: else AI_DECIDES_OFF) and it must be decidable (AI_NOT_DECIDABLE)."""
    if prepared.get('kind') == 'prepared_erasure' and (prepared.get('approvalRequirement') or {}).get('aiDecision', {}).get('scope') != 'all':
        return ApplyError('AI_NOT_DECIDABLE', 'a permanent erasure is a person\'s decision under every decider: a '
                          'person approves it at a terminal')
    decision = (prepared.get('approvalRequirement') or {}).get('aiDecision')
    if decision is None:
        return ApplyError('AI_DECIDES_OFF', 'the request carries no approvalRequirement.aiDecision: AI decision mode is '
                          'off (config approval.decider is not ai, or config.json differs from its journal), or the '
                          'request needs no approval; a person approves it')
    if not decision['decidable']:
        return ApplyError('AI_NOT_DECIDABLE', 'an AI decision may not approve this request ('
                          + ', '.join(decision['notDecidable']) + '): a person approves it'
                          + (f'; {IMPORTANT_PERSON_PATH}' if 'important_change' in decision['notDecidable'] else ''))
    return None


PERSON_VIA = ('interactive_tty', 'non_interactive', 'gui')  # how a person's approval is captured
# How a change of a value marked important is approved: by the person, never an AI decision.
IMPORTANT_PERSON_PATH = ('a change of a value marked important is the person\'s: ask them, and only on their yes record '
                         'it with their name and words (inspan approve PREPARED --by NAME --reason WORDS '
                         '--non-interactive --out approval.json), or they approve it at their terminal or in inspan '
                         'gui')


def important_approval_refusal(prepared, approval):
    keys = ', '.join(sorted({str(item.get('key') or item.get('nodeId'))
                             for item in prepared['approvalRequirement']['importantChanges'] if isinstance(item, dict)}))
    return person_approval_refusal(prepared, approval, f'a change of a value marked important ({keys})')


def person_approval_refusal(prepared, approval, subject):
    """A person's decision keeps their identity and, when relayed, their words."""
    via, by = approval.get('approvedVia'), str(approval.get('approvedBy') or '')
    how = ('the person approves it: ask them, and only on their yes record it with their name and words (inspan '
           'approve PREPARED --by NAME --reason WORDS --non-interactive --out approval.json), or they approve it at '
           'their terminal or in inspan gui')
    if via == 'ai_decision':
        return ApplyError('AI_NOT_DECIDABLE', f'{subject} is never an AI '
                          f'decision: {how}')
    if via not in PERSON_VIA:
        return ApplyError('APPROVAL_REQUIRED', f'{subject} is approved by a person '
                          f'and the approval states no approvedVia: {how}')
    if by.strip().lower().startswith('ai:'):
        return ApplyError('APPROVAL_REQUIRED', f'{subject} is approved by the '
                          f'person, and approvedBy names an AI ({by}): {how}')
    if via == 'non_interactive' and not str(approval.get('reason') or '').strip():
        return ApplyError('APPROVAL_REQUIRED', f'{subject} approved without a '
                          f'terminal carries the person\'s words (reason): {how}')
    return None


def approval_for(prepared, approval):
    # Embedded ChangeSet status alone is not approval of this current snapshot.
    if approval is not None:
        validate_contract(approval, 'approval.schema.json')
        if approval['status'] == 'rejected':
            raise ApplyError('APPROVAL_REJECTED', 'approval was explicitly rejected')
        if approval['requestHash'] != prepared['requestHash']:
            raise ApplyError('APPROVAL_CONFLICT', 'approval does not match this prepared request')
        if approval.get('approvedVia') == 'ai_decision':
            # Read from the rebuilt request: Core judged the decider and the decidable set when it rebuilt it.
            refusal = ai_approval_refusal(prepared)
            if refusal is not None:
                raise refusal
        decision = prepared['approvalRequirement'].get('aiDecision') or {}
        delegated = approval.get('approvedVia') == 'ai_decision' and decision.get('scope') == 'all'
        if approval.get('scope') != ('all' if delegated else None):
            raise ApplyError('APPROVAL_CONFLICT', 'approval scope does not match the prepared AI delegation')
        if prepared['approvalRequirement'].get('alwaysExplicit') and approval.get('approvedVia') != 'interactive_tty' and not delegated:
            # A guard against an unattended record, not proof: a hand-written file can still claim a terminal.
            raise ApplyError('APPROVAL_REQUIRED', 'a repair is approved by a human at a terminal: run inspan approve '
                             f'in a terminal (approvedVia is {approval.get("approvedVia") or "absent"}, '
                             'not interactive_tty)')
        if prepared['approvalRequirement'].get('importantChanges') and not delegated:
            refusal = important_approval_refusal(prepared, approval)
            if refusal is not None:
                raise refusal
        subjects = []
        if owner_human_questions(prepared['approvalRequirement']):
            subjects.append(OWNER_HUMAN_TEXT)
        if 'last_verifies' in prepared['approvalRequirement'].get('riskFlags', ()):
            subjects.append(LAST_VERIFIES_TEXT)
        for subject in (() if delegated else subjects):
            refusal = person_approval_refusal(prepared, approval, subject)
            if refusal is not None:
                raise refusal
        if prepared['approvalRequirement'].get('humanTerminal') and not delegated:
            refusal = person_approval_refusal(prepared, approval, terminal_subject(prepared['approvalRequirement']['humanTerminal']))
            if refusal is not None:
                raise refusal
        if prepared['approvalRequirement'].get('humanTerminal') and approval.get('approvedVia') != 'interactive_tty' and not delegated:
            raise ApplyError('APPROVAL_REQUIRED', terminal_subject(prepared['approvalRequirement']['humanTerminal']) + ' is approved by a person at a terminal: inspan '
                'config ai-decides on, inspan config loop-mode on, inspan config migration on|off, or inspan approve in their own terminal (approvedVia '
                f'is {approval.get("approvedVia") or "absent"}, not interactive_tty)')
        if approval.get('approvedVia') != 'ai_decision' and str(approval.get('approvedBy') or '').strip().lower().startswith('ai:'):
            # An AI's actor is an AI decision whatever else the record says: without approvedVia ai_decision it would
            # skip the decidable check (approve --by refuses an ai: name for the same reason). Checked last so that a
            # person-only subject above keeps its own message.
            raise ApplyError('APPROVAL_REQUIRED', f'approvedBy names an AI ({approval["approvedBy"]}) but approvedVia is '
                             f'{approval.get("approvedVia") or "absent"}, not ai_decision: an AI approves only as an AI '
                             'decision (inspan approve PREPARED --ai NAME --reason TEXT --evidence REF DESC), a person '
                             'with their own name')
        # approvedVia (optional) records how the decision was captured; an AI decision keeps its reason and evidence.
        return {key: deepcopy(approval[key]) for key in APPROVAL_KEPT if key in approval}
    if prepared['approvalRequirement']['required']:
        raise ApplyError('APPROVAL_REQUIRED', 'explicit approval of requestHash is required' + (
            '; a repair is approved by a human at a terminal (inspan approve PREPARED --by NAME --out approval.json)'
            if prepared['approvalRequirement'].get('alwaysExplicit') else '') + (
            '; ' + terminal_subject(prepared['approvalRequirement']['humanTerminal']) + ' is approved by a person at a terminal (inspan approve PREPARED --by NAME '
            '--out approval.json in their own terminal)' if prepared['approvalRequirement'].get('humanTerminal')
            else '') + (
            '; a change of a value marked important is approved by the person: ask them, and only on their yes '
            'record it with their name and words (inspan approve PREPARED --by NAME --reason WORDS --non-interactive '
            '--out approval.json), or they approve it at their terminal or in inspan gui'
            if prepared['approvalRequirement'].get('importantChanges') else '') + (
            '; under AI decision mode an AI may decide it (inspan approve PREPARED --ai NAME --reason TEXT --evidence '
            'REF DESC --out approval.json)' if (prepared['approvalRequirement'].get('aiDecision') or {}).get('decidable')
            else ''))
    if (prepared['approvalRequirement'].get('deferral') or {}).get('status') == 'deferred':
        # Applied without a person's approval under approval.deferReview: the person reviews it afterwards
        # (change_review). No approvedVia: no decision of a person was captured.
        return {'status': 'deferred', **({'decider': 'ai'} if prepared['approvalRequirement'].get('decider') == 'ai' else {})}
    return {'status': 'not_required', **({'decider': 'ai'} if prepared['approvalRequirement'].get('decider') == 'ai' else {})}


def pack(data):
    return base64.b64encode(data).decode('ascii') if data is not None else None


def unpack(data):
    return base64.b64decode(data, validate=True) if data is not None else None


def opaque_marker(item):
    """How readers show a journal before that is not JSON (`beforeOpaque`, only under a repair operation)."""
    return {'opaque': True, 'byteHash': item['beforeHash']}


def snapshot_value(item, side):
    """Decoded snapshot of one manifest file; an opaque before is its marker, never decoded."""
    if item[side] is None:
        return None
    if side == 'before' and item.get('beforeOpaque') is True:
        return opaque_marker(item)
    return decode_json(unpack(item[side]))


def _decodes(raw):
    """Whether these bytes are a JSON document Core reads (no bytes count as readable: nothing is opaque)."""
    if raw is None:
        return True
    try:
        decode_json(raw)
    except (ValueError, UnicodeError, RecursionError):
        return False
    return True


def repair_operations(change):
    """Repair operations by the file path they write."""
    return {op['path']: op for op in change['operations'] if op['action'] == 'repair'}


def manifest_path(project, transaction_id):
    if not TX_ID.fullmatch(transaction_id):
        raise ApplyError('INVALID_TRANSACTION', 'invalid transaction ID')
    return safe_path(project, f'transactions/{transaction_id}/manifest.json')


def save_manifest(project, manifest):
    manifest['manifestHash'] = manifest_checksum(manifest)
    atomic_write(manifest_path(project, manifest['transactionId']), encode_json(manifest))


def load_manifest(project, transaction_id):
    """Checked journal header: its contract, manifestHash, identity, erased markers and paths. manifestHash covers
    the rest (requests, snapshots, hashes), so it is not checked again. Every refusal names the manifest path."""
    where = f'transactions/{transaction_id}/manifest.json'

    def invalid(message):
        return ApplyError('INVALID_TRANSACTION', f'{message} ({where})')

    path = manifest_path(project, transaction_id)
    try:
        manifest = decode_json(path.read_bytes())
    except ValueError as exc:
        raise invalid(f'unreadable manifest: {exc}') from exc
    try:
        validate_contract(manifest, 'transaction.schema.json')
        validate_contract(manifest['request'], 'prepared-apply.schema.json')
        validate_entity(manifest['request']['changeSet'], 'changeset.schema.json')
    except (ApplyError, CompileError) as exc:
        raise invalid(str(exc)) from exc
    if manifest['manifestHash'] != manifest_checksum(manifest):
        raise invalid('manifest checksum mismatch')
    if manifest['transactionId'] != transaction_id or manifest['changeSetId'] != manifest['request']['changeSet']['id']:
        raise invalid('manifest identity mismatch')
    for item in manifest['files']:
        safe_path(project, item['path'])
        if 'erased' in item and (not manifest.get('erasedNodeIds') or
                                item['erased']['nodeId'] not in manifest['erasedNodeIds'] or
                                any(item[key] is not None for key in ('before', 'after', 'beforeHash', 'afterHash'))):
            raise invalid(f'invalid erased snapshot marker: {item["path"]}')
    return manifest


def result_for(manifest, status, *, error=None, conflicts=None):
    result = {
        'schemaVersion': SCHEMA_VERSION, 'kind': 'apply_result',
        'transactionId': manifest['transactionId'], 'changeSetId': manifest['changeSetId'],
        'status': status, 'paths': [item['path'] for item in manifest['files']],
        'validation': dict(VALIDATION_SCOPE) if status == 'applied' else {
            'structural': 'unverified', 'semantic': 'unverified', 'implementation': 'unverified'},
        'warnings': manifest['request']['warnings'],
    }
    if error is not None:
        result['error'] = error
    if conflicts:
        result['conflicts'] = conflicts
    return result


def _recover(project, manifest):
    if manifest['status'] == 'committed':
        return result_for(manifest, 'applied')
    if manifest['status'] == 'rolled_back':
        return result_for(manifest, 'rolled_back')
    try:
        return _restore(project, manifest)
    finally:
        refresh_transaction_index(project)


def _restore(project, manifest):
    # Preflight every file before restoring any file. A foreign edit is never overwritten.
    current = {item['path']: read_optional(project, item['path']) for item in manifest['files']}
    conflicts = [item['path'] for item in manifest['files']
                 if current[item['path']] not in (unpack(item['before']), unpack(item['after']))]
    if conflicts:
        manifest['status'] = 'conflicted'
        manifest['conflicts'] = conflicts
        save_manifest(project, manifest)
        return result_for(manifest, 'conflicted', conflicts=conflicts)
    manifest['status'] = 'rolling_back'
    manifest.pop('conflicts', None)
    save_manifest(project, manifest)
    for item in reversed(manifest['files']):
        before = unpack(item['before'])
        if current[item['path']] != before:
            write_file(project, item['path'], before)
    manifest['status'] = 'rolled_back'
    save_manifest(project, manifest)
    return result_for(manifest, 'rolled_back')


def recover_transaction(project, transaction_id):
    """Recover an interrupted apply. A committed transaction is never undone."""
    from .erasure import recover_erasure, pending_erasures
    if transaction_id.startswith('er_'):
        return recover_erasure(project, transaction_id)
    with project_access(project, recovery=True) as root:
        erasures = pending_erasures(root)
        if erasures:
            try:
                transactions = pending_transactions(root)
            except RecoveryRequiredError:
                transactions = []
            raise ApplyError('RECOVERY_CONFLICT', 'resume permanent erasure before other recovery',
                             transaction_ids=transactions, erasure_ids=erasures)
        pending = pending_transactions(root)
        if any(tx != transaction_id for tx in pending):
            raise ApplyError('RECOVERY_CONFLICT', 'another incomplete transaction requires inspection',
                             transaction_ids=pending)
        manifest = load_manifest(root, transaction_id)
        try:
            return _recover(root, manifest)
        except OSError as exc:
            return result_for(manifest, 'recovery_required', error={'code': 'IO_ERROR', 'message': str(exc)})


def recover_pending(project):
    """`recover` without an ID: the one interrupted transaction or permanent erasure recovered as recover_transaction
    does; `{status: nothing_to_recover}` when none is pending; RECOVERY_CONFLICT naming each ID (erasures first) when
    several are, as each needs its own `inspan recover <id>`. A transaction journal that cannot be read raises
    RecoveryRequiredError (as the barrier does) unless an erasure is pending, which is resumed first."""
    from .erasure import pending_erasures
    with project_access(project, recovery=True) as root:
        erasures = pending_erasures(root)
        try:
            transactions = pending_transactions(root)
        except RecoveryRequiredError:
            if not erasures:
                raise
            transactions = []
    pending = [*erasures, *transactions]
    if not pending:
        return {'kind': 'recover_result', 'status': 'nothing_to_recover', 'transactionIds': [], 'erasureIds': []}
    if len(pending) > 1:
        raise ApplyError('RECOVERY_CONFLICT', f'{len(pending)} interrupted transactions: recover each by ID, '
                         'erasures first (inspan recover <id>)', transaction_ids=transactions, erasure_ids=erasures)
    return recover_transaction(project, pending[0])


def apply_changeset(project, prepared, approval=None):
    """Recheck a prepared request under the lock and commit all changes or recover."""
    if isinstance(prepared, dict) and prepared.get('kind') == 'prepared_erasure':
        from .erasure import apply_erasure
        return apply_erasure(project, prepared, approval)
    with validation_memo():
        return _apply_changeset(project, prepared, approval)


def rebuild_request(project, prepared, snapshot):
    """Rebuild a prepared request on `snapshot` and compare it with the stored one; the one test of whether it holds.

    Returns (request, updates, history path, final query, report warnings). Any difference, or a request that
    does not rebuild, is PRECONDITION_CONFLICT (an operation's own PRECONDITION_CONFLICT keeps its message);
    KEY_CONFLICT stays (preparing again would not help: compile again). The leading model warnings are advisory and
    follow the rest of the model, which other ChangeSets change; this request's own warnings still have to be the
    stored ones. The stored list stays the request; the report warnings say what is now. Apply and the GUI's stale
    state (gui.pending, gui.sessions) use this.
    """
    try:
        current, _, updates, history_path, model_count, final_query = _prepare(
            project, prepared['changeSet'], snapshot)
    except ApplyError as exc:
        if exc.code in ('KEY_CONFLICT', 'PRECONDITION_CONFLICT', 'AI_DECIDES_OFF'):
            raise
        raise ApplyError('PRECONDITION_CONFLICT', f'the request no longer rebuilds on the current project ({exc.code}: '
                         f'{exc}); prepare and approve again') from exc
    report_warnings = current['warnings']
    own, stored = current['warnings'][model_count:], prepared.get('warnings')
    if isinstance(stored, list) and len(stored) >= len(own) and stored[len(stored) - len(own):] == own:
        current['warnings'] = deepcopy(stored)
        current['requestHash'] = request_hash(current)
    if current != prepared:
        # The hash follows every other difference, so name it only when it is the only one.
        pointer = _first_difference({k: v for k, v in prepared.items() if k != 'requestHash'},
                                    {k: v for k, v in current.items() if k != 'requestHash'}) or '/requestHash'
        raise ApplyError('PRECONDITION_CONFLICT', 'the request rebuilt on the current project differs (first difference '
                         f'at {pointer}); prepare and approve again')
    return current, updates, history_path, final_query, report_warnings


def request_holds(project, prepared):
    """Whether a prepared request still rebuilds to itself on the project as it is (read-only; the GUI's stale)."""
    try:
        with project_access(project, mode='read') as root, validation_memo():
            rebuild_request(root, prepared, read_snapshot(root))
    except ApplyError as exc:
        if exc.code in ('PRECONDITION_CONFLICT', 'KEY_CONFLICT', 'AI_DECIDES_OFF'):
            return False
        raise
    return True


def _apply_changeset(project, prepared, approval):
    validate_contract(prepared, 'prepared-apply.schema.json')
    prepared = deepcopy(prepared)
    with project_access(project) as root:
        before = read_snapshot(root)
        current, updates, history_path, final_query, report_warnings = rebuild_request(
            root, prepared, before)
        approved = approval_for(current, approval)
        transaction_id = 'tx_' + uuid.uuid4().hex
        instant = datetime.now(timezone.utc)
        now = timestamp(now=instant)
        history = deepcopy(current['changeSet'])
        history.update(status='applied', approval=approved, appliedAt=now, impacts=current['impacts'])
        # The record keeps the request's routes: a plan without hops gains them here, one whose hops are gone loses them.
        if 'impactHops' in current:
            history['impactHops'] = current['impactHops']
        else:
            history.pop('impactHops', None)
        history['validation'] = {
            'status': 'unverified', 'checkedAt': now,
            'notes': 'Structural JSON/schema/graph checks passed. Semantic and implementation validation are unverified.'}
        # The model is the one _prepare checked (final_query); the new history record is checked on its own.
        try:
            validate_entity(history, 'changeset.schema.json')
        except CompileError as exc:
            raise ApplyError('INVALID_CHANGESET', str(exc)) from exc
        updates[history_path] = encode_json(history)
        repaired = repair_operations(current['changeSet'])
        content_validator = ContentValidator(final_query.config)
        report = build_report(
            final_query, content_validator, updates,
            config_changed=any(op['entity'] == 'config' for op in current['changeSet']['operations']),
            transaction_id=transaction_id, change_set_id=history['id'], checked_at=now, scope=VALIDATION_SCOPE,
            review_node_ids=[item['nodeId'] for item in current['impacts'] if item['decision'] != 'none'],
            warnings=report_warnings)
        updates[f'validations/{transaction_id}.json'] = encode_json(report)
        files = []
        for path, raw in updates.items():
            # The before is the snapshot read under this lock; only a path it lacks is read (as create: another
            # spelling of the name may hold a file on a case-insensitive disk).
            original = before.get(path)
            if path not in before and read_optional(root, path) is not None:
                raise ApplyError('TARGET_EXISTS', f'output path is occupied: {path}')
            files.append({'path': path, 'before': pack(original), 'after': pack(raw),
                          'beforeHash': byte_hash(original), 'afterHash': byte_hash(raw)})
            if path in repaired and not _decodes(original):
                files[-1]['beforeOpaque'] = True  # kept as bytes
        manifest = {
            'schemaVersion': SCHEMA_VERSION, 'transactionId': transaction_id, 'changeSetId': history['id'],
            'status': 'prepared', 'createdAt': timestamp('microseconds', instant), 'request': current,
            'approval': deepcopy(approval), 'files': files,
        }
        # This is the write-ahead boundary. No canonical file changes before it.
        try:
            save_manifest(root, manifest)
            manifest['status'] = 'applying'
            save_manifest(root, manifest)
            for item in files:
                write_file(root, item['path'], unpack(item['after']))
            # Only this durable marker commits the transaction, including history.
            manifest['status'] = 'committed'
            save_manifest(root, manifest)
            refresh_transaction_index(root)
            return result_for(manifest, 'applied')
        except Exception as exc:
            error = exc.as_dict() if isinstance(exc, ApplyError) else {'code': 'APPLY_FAILED', 'message': str(exc)}
            if not manifest_path(root, transaction_id).exists():
                raise ApplyError('JOURNAL_WRITE_FAILED', str(exc)) from exc
            try:
                durable = load_manifest(root, transaction_id)
                if durable['status'] == 'committed':
                    # e.g. directory fsync raised after the marker was replaced.
                    return result_for(durable, 'applied', error=error)
                durable['error'] = error
                save_manifest(root, durable)
                result = _recover(root, durable)
                result['error'] = error
                return result
            except (OSError, ValueError) as recovery_error:
                return result_for(manifest, 'recovery_required', error={
                    'code': 'RECOVERY_REQUIRED', 'message': f'{exc}; recovery: {recovery_error}'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    subs = parser.add_subparsers(dest='command', required=True)
    prepare = subs.add_parser('prepare')
    prepare.add_argument('plan', type=Path)
    apply = subs.add_parser('apply')
    apply.add_argument('prepared', type=Path)
    apply.add_argument('--approval', type=Path)
    recover = subs.add_parser('recover')
    recover.add_argument('transaction_id')
    args = parser.parse_args()
    try:
        if args.command == 'prepare':
            plan = load(args.plan)
            result = prepare_apply(args.project, plan.get('changeSet', plan))
        elif args.command == 'apply':
            result = apply_changeset(args.project, load(args.prepared),
                                     load(args.approval) if args.approval else None)
        else:
            result = recover_transaction(args.project, args.transaction_id)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        failed = ('conflicted', 'recovery_required', 'rolled_back') if args.command == 'apply' else ('conflicted', 'recovery_required')
        if result.get('status') in failed:
            raise SystemExit(2)
    except (ApplyError, StoreError, OSError, ValueError) as exc:
        error = exc.as_dict() if isinstance(exc, ApplyError) else {'code': 'STORE_ERROR', 'message': str(exc)}
        print(json.dumps({'error': error}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(2)


if __name__ == '__main__':
    main()
