"""Prepared requests left in <app>/design that nobody applied, and where a decision on a prepared file lies.

`inspan change` stops after prepare when a request needs approval (exit 4) and leaves NAME.prepared.json next to its
Proposal; `inspan prepare --out` may leave a prepared.json. The decision on one lies next to it (`decision_path`):
NAME.approval.json of NAME.prepared.json, the shared approval.json of any other prepared file. A rejection there
stops every apply of it (`rejection_of`, the rule apply, change and the GUI share).

`waiting_requests` reads, under the caller's read gate, the names in <app>/design and in each folder directly below
it (no link followed, no dot folder, at most SCAN_NAMES names), then the prepared files among them, newest first
(modification time, then path), each up to FILE_BYTES, at most READ_FILES that are not applied. A file is kept when it
is a prepared_apply request of this project, unchanged since prepare (its requestHash), whose ChangeSet is not in the
history (no changes/<id>.json) and that nobody rejected. Its state is `approval_required` (it needs approval and no
approval of its requestHash is next to it), `approved` (one is) or `not_applied` (it needs none:
approvalRequirement.required false, or its review deferred) while it still rebuilds to itself on the snapshot
(apply_engine.rebuild_request). One that no longer does (PRECONDITION_CONFLICT, KEY_CONFLICT, AI_DECIDES_OFF: apply
would only refuse it) is `stale`, with the refusal as `staleReason`: it is prepared again from its Proposal
(`proposal`, NAME.proposal.json or NAME.json next to NAME.prepared.json, when there), and the decision it waits for
(`importantChanges`) is asked again then. It is `superseded` instead when Core can tell its effect is already in the
model (`superseded`: every operation an update whose patch leaves the entity as it is now). Nothing is written.
"""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import stat

from .apply_engine import ApplyError, entity_paths, rebuild_request, validate_contract, validation_memo
from .model_store import StoreError, decode_json, document_hash

SCAN_NAMES = 4000  # names looked at in design/ and the folders directly below it
READ_FILES = 100  # prepared files not applied that are read, the newest first
FILE_BYTES = 32 * 1024 * 1024  # a prepared file larger than this is not read
DECISION_BYTES = 64 * 1024  # a decision file larger than this is not read as a decision
SUMMARY_CHARS = 200  # the Proposal's summary (the ChangeSet trigger's reason), cut
STATES = ('approval_required', 'approved', 'not_applied', 'stale', 'superseded')
STALE_CHARS = 300  # the refusal of a stale request (staleReason), cut
# The keys of a ChangeSet update operation `superseded` reads; any other key (authoredFor, ...) is not judged.
SUPERSEDED_KEYS = {'id', 'entity', 'action', 'targetId', 'expectedRevision', 'beforeHash', 'patch', 'sourceRefs', 'basis'}


# The placeholders of the line that records a person's approval said in the conversation (person_approve_argv): the
# last words of the line, unquoted when printed, so an unedited paste is a shell syntax error.
PERSON_NAME = '<name>'
PERSON_WORDS = '<their words>'


def person_approve_argv(prepared_path, approval_path):
    """`inspan approve PREPARED --non-interactive --out APPROVAL --by <name> --reason <their words>`: the line a host AI
    runs, only after the person agreed in the conversation, to record their approval of a change of a value marked
    important with their name and words (approvedVia non_interactive with reason; apply_engine.approval_for)."""
    return ['inspan', 'approve', str(prepared_path), '--non-interactive', '--out', str(approval_path),
            '--by', PERSON_NAME, '--reason', PERSON_WORDS]


def decision_path(prepared_path):
    """Where a person's decision on a prepared file lies: NAME.approval.json next to NAME.prepared.json (as
    `inspan change` and the GUI name it), approval.json next to any other prepared file (apply --approve's default)."""
    path = Path(prepared_path)
    suffix = ".prepared.json"
    if path.name.endswith(suffix) and len(path.name) > len(suffix):
        return path.with_name(path.name[:-len(suffix)] + ".approval.json")
    return path.with_name("approval.json")


def own_decision_place(prepared_path):
    """Whether the decision place belongs to this prepared file alone (NAME.approval.json of NAME.prepared.json).
    approval.json is shared by every other prepared file in its folder (prepared.json, rollback-prepared.json, ...)."""
    name = Path(prepared_path).name
    suffix = ".prepared.json"
    return name.endswith(suffix) and len(name) > len(suffix)


def decision_record(prepared_path):
    """The approval record (approval.schema.json) next to a prepared file (`decision_path`), else None: nothing
    there, a link or folder, a file over DECISION_BYTES, or one that is not such a record."""
    target = decision_path(prepared_path)
    try:
        info = os.lstat(target)
        if not stat.S_ISREG(info.st_mode) or info.st_size > DECISION_BYTES:
            return None
        with open(target, "rb") as stream:
            record = json.loads(stream.read(DECISION_BYTES + 1).decode("utf-8"))
        validate_contract(record, "approval.schema.json")
    except (OSError, ValueError, RecursionError, ApplyError):
        return None
    return record


def rejection_of(prepared_path, request_hash=None):
    """The rejection record (approval.schema.json, status rejected) that stops a prepared file, else None.

    In a place of its own (NAME.approval.json) any rejection stops it, whichever requestHash the record names: a
    request prepared again under that name is still the rejected change. In the shared approval.json only a
    rejection of this `request_hash` does, so one request's rejection never stops another prepared file there.
    Anything else in the place (nothing, an approval, a link, a file that is not a record) is not a rejection."""
    record = decision_record(prepared_path)
    if record is None or record.get("status") != "rejected":
        return None
    if not own_decision_place(prepared_path) and record.get("requestHash") != request_hash:
        return None
    return record


def _is_prepared(name):
    return name == 'prepared.json' or (name.endswith('.prepared.json') and len(name) > len('.prepared.json'))


def _scan(design):
    """[(path, stat)] of the prepared files under `design` and one folder level below it, no link followed."""
    try:
        if not stat.S_ISDIR(os.lstat(design).st_mode):
            return []
    except OSError:
        return []
    found, folders, seen = [], [design], 0
    for folder in folders:
        try:
            with os.scandir(folder) as names:
                entries = sorted(names, key=lambda item: item.name)
        except OSError:
            continue
        for entry in entries:
            seen += 1
            if seen > SCAN_NAMES:
                return found
            try:
                info = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            if stat.S_ISDIR(info.st_mode):
                if folder == design and not entry.name.startswith('.'):
                    folders.append(Path(entry.path))
            elif stat.S_ISREG(info.st_mode) and _is_prepared(entry.name) and info.st_size <= FILE_BYTES:
                found.append((Path(entry.path), info))
    return found


def _load(path):
    try:
        with open(path, 'rb') as stream:
            document = json.loads(stream.read(FILE_BYTES + 1).decode('utf-8'))
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(document, dict) or document.get('kind') != 'prepared_apply':
        return None
    if not isinstance(document.get('changeSet'), dict) or not isinstance(document.get('approvalRequirement'), dict) \
            or not isinstance(document.get('requestHash'), str):
        return None
    try:
        if document_hash({key: value for key, value in document.items() if key != 'requestHash'}) != document['requestHash']:
            return None  # changed after prepare: apply refuses it
    except (TypeError, ValueError):
        return None
    return document


def _stale(root, document, snapshot):
    """The refusal (`CODE: message`) of a request that no longer rebuilds to itself on the snapshot, else None."""
    try:
        rebuild_request(root, document, snapshot)
    except ApplyError as exc:
        if exc.code in ('PRECONDITION_CONFLICT', 'KEY_CONFLICT', 'AI_DECIDES_OFF'):
            text = f'{exc.code}: {exc}'
            return text if len(text) <= STALE_CHARS else text[:STALE_CHARS - 1] + '…'
        return None  # not judged here: apply checks it under its lock
    except (OSError, StoreError, ValueError):
        return None
    return None


def superseded(document, snapshot):
    """Whether a request that no longer rebuilds has its effect in the model already: every operation of its ChangeSet
    is an `update` (only SUPERSEDED_KEYS) of a Node, Edge, View, Artifact or the Config that exists now, and its
    patch applied to the entity as it is now changes nothing (another ChangeSet wrote the same values). A create, a
    transition, a delete, a restructuring or an array insert is never judged so: the request is stale."""
    from .proposal_compiler import CompileError, artifact_patch, config_patch, edge_patch, json_patch, view_patch
    patchers = {'node': json_patch, 'edge': edge_patch, 'view': view_patch, 'artifact': artifact_patch,
                'config': config_patch}
    change = document.get('changeSet') or {}
    operations = change.get('operations')
    if not isinstance(operations, list) or not operations or change.get('restructuring'):
        return False
    for op in operations:
        if not isinstance(op, dict) or op.get('action') != 'update' or op.get('entity') not in patchers \
                or set(op) - SUPERSEDED_KEYS or not isinstance(op.get('patch'), list) or not op['patch']:
            return False
        try:
            path = entity_paths(snapshot, op['entity']).get(op.get('targetId'))
            if path is None:
                return False
            current = decode_json(snapshot[path])
            if patchers[op['entity']](current, op['patch']) != current:
                return False
        except (CompileError, KeyError, ValueError, TypeError, AttributeError, IndexError):
            return False
    return True


def proposal_of(prepared_path):
    """The Proposal file `inspan change` prepared NAME.prepared.json from: NAME.proposal.json, else NAME.json, next to
    it (a regular file); None for any other prepared file or when neither is there."""
    path = Path(prepared_path)
    suffix = '.prepared.json'
    if not (path.name.endswith(suffix) and len(path.name) > len(suffix)):
        return None
    name = path.name[:-len(suffix)]
    for candidate in (path.with_name(f'{name}.proposal.json'), path.with_name(f'{name}.json')):
        try:
            if stat.S_ISREG(os.lstat(candidate).st_mode):
                return candidate
        except OSError:
            continue
    return None


def waiting_requests(root, snapshot):
    """[{path, changeSetId, requestHash, summary, preparedAt, state, aiDecidable[, importantChanges][, staleReason,
    proposal]}] of the prepared requests of this project (`root`, its .inspan) under <app>/design that nobody applied,
    newest first (see the module). `path` is the absolute Path of the prepared file; `aiDecidable` is the request's
    approvalRequirement.aiDecision.decidable (written under AI decision mode; apply checks it again);
    `importantChanges` its approvalRequirement.importantChanges (values marked important it changes); a `stale` one
    carries `staleReason` and `proposal` (proposal_of, or None). The caller holds the read gate on `root` and passes
    the snapshot it read under it."""
    with validation_memo():  # one snapshot for every request: identical documents are checked once
        return _waiting(root, snapshot)


def _waiting(root, snapshot):
    store = os.path.normcase(str(Path(root).resolve()))
    files = sorted(_scan(Path(root).parent / 'design'), key=lambda item: (-item[1].st_mtime_ns, str(item[0])))
    found, counted = [], 0
    for path, info in files:
        if counted >= READ_FILES:
            break
        document = _load(path)
        if document is None:
            continue
        change_set_id = document['changeSet'].get('id')
        if not isinstance(change_set_id, str) or f'changes/{change_set_id}.json' in snapshot:
            continue  # applied (or a record of the attempt): not waiting
        project = document.get('projectRoot')
        if not isinstance(project, str) or os.path.normcase(str(Path(project).resolve())) != store:
            continue
        counted += 1
        request_hash = document['requestHash']
        if rejection_of(path, request_hash) is not None:
            continue
        stale = _stale(root, document, snapshot)
        requirement = document['approvalRequirement']
        required = requirement.get('required') is not False
        decision = decision_record(path) if required else None
        approved = decision is not None and decision.get('status') == 'approved' \
            and decision.get('requestHash') == request_hash
        trigger = document['changeSet'].get('trigger') if isinstance(document['changeSet'].get('trigger'), dict) else {}
        summary = str(trigger.get('reason') or '')
        state = 'not_applied' if not required else 'approved' if approved else 'approval_required'
        if stale is not None:
            state = 'superseded' if superseded(document, snapshot) else 'stale'
        item = {'path': path, 'changeSetId': change_set_id, 'requestHash': request_hash,
                'summary': summary if len(summary) <= SUMMARY_CHARS else summary[:SUMMARY_CHARS - 1] + '…',
                'preparedAt': datetime.fromtimestamp(info.st_mtime, timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                'state': state,
                'aiDecidable': stale is None and isinstance(requirement.get('aiDecision'), dict)
                and requirement['aiDecision'].get('decidable') is True}
        important = [dict(entry) for entry in requirement.get('importantChanges') or () if isinstance(entry, dict)]
        if important:
            item['importantChanges'] = important
        if state == 'stale':
            item.update(staleReason=stale, proposal=proposal_of(path))
        found.append(item)
    return found
