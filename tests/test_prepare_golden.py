"""Golden pins of the prepared request (apply_engine._prepare) for representative ChangeSets.

Apply rebuilds the request and compares it dict-equal with the approved one, so a change in the
order of keys, warnings or values changes requestHash. Each case is deterministic: compile time,
uuid4 and Core timestamps are fixed. Only projectRoot differs per temporary copy, so the pinned
hash is request_hash of the request with projectRoot replaced by a fixed placeholder; everything
else is the full prepared output. request_hash sorts keys: nested insertion order is not pinned
(some of it follows set iteration, which varies per process); top-level key order is.
The request bodies were first pinned with the code before _prepare was split (the discard, proposal-source
repair, view and declared-split cases too, on a copy of that code); the hashes are of the current request shape. Every
ChangeSet compile_proposal makes carries proposalHash (the Proposal's document_hash), which is part of the request: the
hashes of the compiled cases were pinned again once for it (keys, warnings and updates did not change). The fixture's pending chg_0042 adds no warning:
check_snapshot does not read changes/.
"""
import _paths  # noqa: F401  (puts src/ first on sys.path)
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import itertools
from pathlib import Path
import shutil
import tempfile
import unittest
import uuid
from unittest.mock import patch

from project_support import MINIMAL, MINIMAL_PROPOSALS
from inspan.core import apply_engine as engine
from inspan.core.model_repair import check_repairs
from inspan.core.model_store import byte_hash, decode_json, encode_json, project_access, read_snapshot
from inspan.core.proposal_compiler import compile_proposal
from inspan.core.restructuring import get_restructuring_context
from inspan.core.rollback import prepare_rollback

NOW = datetime(2026, 11, 1, 9, 0, 0, tzinfo=timezone.utc)
STAMP = '2026-11-01T09:00:00Z'
APPROVED_AT = '2026-11-01T09:30:00Z'
ROOT_PLACEHOLDER = '/project/.inspan'
DOM_PATH = 'model/nodes/n_dom_002.json'
COPY = 'model/nodes/copy of n_dom_002.json'  # a duplicate-id copy with no valid id: only a discard removes it


@contextmanager
def deterministic():
    """Fixed uuid4 (a counter) and Core timestamps, so transaction and ChangeSet ids repeat."""
    counter = itertools.count(1)
    with patch('uuid.uuid4', lambda: uuid.UUID(int=next(counter))), \
            patch.object(engine, 'timestamp', return_value=STAMP), \
            patch('inspan.core.rollback.timestamp', return_value=STAMP):
        yield


def proposal(proposal_id, *operations):
    return {'schemaVersion': '0.0.1', 'kind': 'modeling_proposal', 'proposalId': proposal_id, 'status': 'ready',
            'summary': 'Golden prepare fixture', 'questions': [],
            'operations': [dict({'basis': 'user_explicit', 'reason': 'Golden prepare fixture'}, **op)
                           for op in operations]}


class GoldenCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix='inspan-prepare-golden-')
        self.addCleanup(temp.cleanup)
        self.project = Path(temp.name) / '.inspan'
        shutil.copytree(MINIMAL, self.project)
        fixed = deterministic()
        fixed.__enter__()  # unittest.enterContext needs Python 3.11; the project supports 3.10
        self.addCleanup(fixed.__exit__, None, None, None)

    def read(self, path):
        return decode_json((self.project / path).read_bytes())

    def write(self, path, data):
        (self.project / path).write_bytes(encode_json(data))

    def compile(self, value):
        return compile_proposal(value, self.project, now=NOW)[0]

    def resolved(self):
        return decode_json((MINIMAL_PROPOSALS / 'case-hold-resolved.proposal.json').read_bytes())

    def prepare(self, change):
        """_prepare as prepare_apply runs it, plus the model warning count Apply relies on."""
        with project_access(self.project) as root, engine.validation_memo():
            prepared, _, updates, history_path, model_count, _ = engine._prepare(
                root, change, read_snapshot(root), settle_status=True)
        return prepared, sorted(updates), history_path, model_count

    def apply(self, prepared):
        approval = {'status': 'approved', 'requestHash': prepared['requestHash'], 'approvedBy': 'golden',
                    'approvedAt': APPROVED_AT, 'approvedVia': 'interactive_tty'}
        result = engine.apply_changeset(self.project, prepared, approval)
        self.assertEqual(result['status'], 'applied', result)
        return result

    def repair_change(self, change_id, *operations):
        return {'schemaVersion': '0.0.1', 'id': change_id, 'status': 'planned',
                'trigger': {'entity': 'external', 'targetId': 'repair', 'reason': 'repair broken records'},
                'operations': list(operations), 'impacts': [], 'approval': {'status': 'pending'},
                'validation': {'status': 'unverified'}, 'createdAt': STAMP}

    def normalized_hash(self, prepared):
        self.assertEqual(prepared['projectRoot'], str(self.project.resolve()))
        return engine.request_hash(dict(prepared, projectRoot=ROOT_PLACEHOLDER))

    def pin(self, prepared, expected, model_count=None, updates=None):
        """Key order, warnings (in order), model warning count, written paths and the normalized hash."""
        self.assertEqual(prepared['requestHash'], engine.request_hash(prepared))
        actual = {'keys': ' '.join(prepared), 'warnings': prepared['warnings'],
                  'hash': self.normalized_hash(prepared)}
        if model_count is not None:
            actual['modelWarnings'] = model_count
        if updates is not None:
            actual['updates'] = updates
        self.assertEqual(actual, expected)


class PrepareGoldenTests(GoldenCase):
    def test_update_create_and_link(self):
        prepared, updates, history, count = self.prepare(self.compile(self.resolved()))
        self.assertEqual(history, f'changes/{prepared["changeSet"]["id"]}.json')
        self.pin(prepared, EXPECTED['resolved'], count, updates)

    def test_transition(self):
        node = self.read('model/nodes/n_feat_012.json')
        change = self.compile(proposal('prop_golden_transition', {
            'opId': 'op_transition', 'action': 'transition_node', 'nodeId': node['id'],
            'expectedRevision': node['revision'], 'fromLifecycle': 'approved', 'toLifecycle': 'review'}))
        prepared, updates, _, count = self.prepare(change)
        self.pin(prepared, EXPECTED['transition'], count, updates)

    def test_edge_update(self):
        edge = self.read('model/edges/e_001.json')
        change = self.compile(proposal('prop_golden_edge', {
            'opId': 'op_edge', 'action': 'update_edge', 'edgeId': 'e_001', 'expectedRevision': edge['revision'],
            'changes': [{'op': 'replace', 'path': '/watchPaths', 'value': ['/content/states']}]}))
        prepared, updates, _, count = self.prepare(change)
        self.pin(prepared, EXPECTED['edge'], count, updates)

    def test_config_update(self):
        config = self.read('config.json')
        change = self.compile(proposal('prop_golden_config', {
            'opId': 'op_config', 'action': 'update_config', 'expectedRevision': config['revision'],
            'changes': [{'op': 'replace', 'path': '/project/name', 'value': 'Golden'}]}))
        prepared, updates, _, count = self.prepare(change)
        self.pin(prepared, EXPECTED['config'], count, updates)

    def test_model_warnings(self):
        # A suggested Edge plus a stored plan this change makes stale: model warnings only.
        self.apply(engine.prepare_apply(self.project, self.compile(self.resolved())))
        node = self.read(DOM_PATH)
        change = self.compile(proposal('prop_golden_warnings', {
            'opId': 'op_retitle', 'action': 'update_node', 'nodeId': node['id'], 'expectedRevision': node['revision'],
            'changes': [{'op': 'replace', 'path': '/title', 'value': 'Golden title'}]}, {
            'opId': 'op_suggest', 'action': 'link_nodes', 'from': 'n_ux_005', 'to': 'n_arc_008',
            'type': 'depends_on', 'basis': 'inferred'}))
        prepared, updates, _, count = self.prepare(change)
        self.assertEqual(len(prepared['warnings']), count)
        self.pin(prepared, EXPECTED['warnings'], count, updates)

    def test_delete_node(self):
        created = self.compile(proposal('prop_golden_seed', {
            'opId': 'op_seed', 'action': 'create_node', 'tempId': 'tmp:seed',
            'node': {'layer': 'L6', 'type': 'feature_spec', 'title': 'Disposable',
                     'content': {'description': 'Disposable'}}}))
        self.apply(engine.prepare_apply(self.project, created))
        node_id = created['operations'][0]['targetId']
        change = self.compile(proposal('prop_golden_delete', {
            'opId': 'op_delete', 'action': 'delete_node', 'nodeId': node_id, 'expectedRevision': 1}))
        prepared, updates, _, count = self.prepare(change)
        self.pin(prepared, EXPECTED['delete'], count, updates)

    def test_rollback(self):
        result = self.apply(engine.prepare_apply(self.project, self.compile(self.resolved())))
        prepared = prepare_rollback(self.project, result['changeSetId'], 'Golden rollback')
        self.pin(prepared, EXPECTED['rollback'])

    def test_journal_repair(self):
        self.apply(engine.prepare_apply(self.project, self.compile(self.resolved())))
        path = self.project / DOM_PATH
        path.write_bytes(path.read_bytes().rstrip()[:-1])  # truncate: a broken record
        record = next(item for item in check_repairs(self.project)['records'] if item['path'] == DOM_PATH)
        head = record['headTransactionId']
        item = next(i for i in engine.load_manifest(self.project, head)['files'] if i['path'] == DOM_PATH)
        data = decode_json(engine.unpack(item['after']))
        data['revision'] += 1
        op = {'id': 'op_repair_001', 'entity': 'node', 'action': 'repair', 'targetId': 'n_dom_002',
              'path': DOM_PATH, 'beforeFileHash': byte_hash(path.read_bytes()), 'source': 'journal',
              'replacesTransactionId': head, 'sourceTransactionId': head, 'data': deepcopy(data)}
        change = {'schemaVersion': '0.0.1', 'id': 'chg_repair_golden', 'status': 'planned',
                  'trigger': {'entity': 'external', 'targetId': 'repair', 'reason': 'repair broken records'},
                  'operations': [op], 'impacts': [], 'approval': {'status': 'pending'},
                  'validation': {'status': 'unverified'}, 'createdAt': STAMP}
        prepared, updates, _, count = self.prepare(change)
        self.pin(prepared, EXPECTED['repair'], count, updates)

    def test_discard_repair(self):
        self.apply(engine.prepare_apply(self.project, self.compile(self.resolved())))
        self.write(COPY, self.read(DOM_PATH))
        op = {'id': 'op_discard_001', 'entity': 'node', 'action': 'repair', 'targetId': 'copy of n_dom_002',
              'path': COPY, 'beforeFileHash': byte_hash((self.project / COPY).read_bytes()), 'source': 'discard',
              'replacesTransactionId': None}
        prepared, updates, _, count = self.prepare(self.repair_change('chg_discard_golden', op))
        self.assertEqual(prepared['repairs'][0]['source'], 'discard')
        self.pin(prepared, EXPECTED['discard'], count, updates)

    def test_proposal_repair(self):
        # A replace_node rewrite (source proposal): it seeds impact candidates like an update.
        self.apply(engine.prepare_apply(self.project, self.compile(self.resolved())))
        journaled = self.read(DOM_PATH)
        edited = dict(journaled, content=dict(journaled['content'], description='edited outside Core'))
        del edited['title']
        self.write(DOM_PATH, edited)
        record = {field: deepcopy(edited[field]) for field in ('layer', 'type', 'summary', 'content') if field in edited}
        record['title'] = journaled['title']
        change = self.compile(proposal('prop_golden_replace', {
            'opId': 'op_fix_001', 'action': 'replace_node', 'path': DOM_PATH,
            'baseFileHash': byte_hash((self.project / DOM_PATH).read_bytes()), 'node': record}))
        self.assertEqual(change['operations'][0]['source'], 'proposal')
        prepared, updates, _, count = self.prepare(change)
        self.pin(prepared, EXPECTED['replace'], count, updates)

    def test_view_update(self):
        view = self.read('model/views/v_case_overview.json')
        change = self.compile(proposal('prop_golden_view', {
            'opId': 'op_view', 'action': 'update_view', 'viewId': 'v_case_overview',
            'expectedRevision': view['revision'], 'changes': [
                {'op': 'replace', 'path': '/title', 'value': 'Golden view'},
                {'op': 'remove', 'path': '/sections/1/nodeIds/1'}]}))
        prepared, updates, _, count = self.prepare(change)
        self.pin(prepared, EXPECTED['view'], count, updates)


class RestructuringGoldenTests(GoldenCase):
    """A declared split (as in test_restructuring) that also moves a view entry and an artifact binding."""

    def setUp(self):
        super().setUp()
        for index, (name, layer, content) in enumerate((
            ('alpha', 'L1', {'task': {'rule': 'Retained task responsibility'}, 'notify': {'rule': 'Old notification'}}),
            ('consumer', 'L3', {'description': 'Notification consumer'}),
            ('unrelated', 'L3', {'description': 'Independent design'}),
        ), 101):
            self.write(f'model/nodes/n_{name}.json', {
                'schemaVersion': '0.0.1', 'id': 'n_' + name, 'key': f'{"DOM" if layer == "L1" else "UX"}-{index}',
                'layer': layer, 'type': 'design_rule', 'title': name, 'revision': 1, 'lifecycle': 'draft',
                'content': content})
        for identifier, source, target, values in (
                ('e_consumer', 'n_consumer', 'n_alpha', {'watchPaths': ['/content/notify']}),
                ('e_related', 'n_alpha', 'n_unrelated', {'type': 'related_to', 'status': 'rejected'})):
            self.write(f'model/edges/{identifier}.json', dict({
                'schemaVersion': '0.0.1', 'id': identifier, 'revision': 1, 'from': source, 'to': target,
                'type': 'depends_on', 'status': 'confirmed', 'origin': 'human', 'reason': 'Synthetic reference'},
                **values))
        self.write('model/views/v_shared.json', {
            'schemaVersion': '0.0.1', 'id': 'v_shared', 'revision': 1, 'title': 'Shared document', 'sections': [
                {'title': 'First', 'nodeIds': ['n_alpha', 'n_unrelated']},
                {'title': 'Second', 'nodeIds': ['n_alpha']}]})
        (self.project / 'model' / 'artifacts').mkdir(exist_ok=True)
        self.write('model/artifacts/a_shared.json', {
            'schemaVersion': '0.0.1', 'id': 'a_shared', 'revision': 1, 'path': 'source.py', 'bindings': [
                {'nodeId': 'n_alpha', 'relation': 'implements', 'status': 'confirmed', 'reason': 'Synthetic binding'},
                {'nodeId': 'n_unrelated', 'relation': 'verifies', 'status': 'confirmed',
                 'reason': 'Synthetic binding'}]})
        (self.project.parent / 'source.py').write_text('# unrelated application source\n')

    @staticmethod
    def op(identifier, action, **values):
        return {'opId': 'op_' + identifier, 'action': action, 'basis': 'user_explicit', 'reason': 'Fixture decision',
                **values}

    def split(self):
        context = get_restructuring_context(self.project, ['n_alpha'])
        moved = {('edge', 'e_consumer', '/to'), ('view', 'v_shared', '/sections/1/nodeIds/0'),
                 ('artifact', 'a_shared', '/bindings/0/nodeId')}
        decisions = []
        for ref in context['references']:
            move = (ref['entity'], ref['targetId'], ref['path']) in moved
            after = {k: v for k, v in ref.items() if k not in ('revision', 'hash')}
            if move:
                after['nodeId'] = 'tmp:notification'
            decisions.append({'decision': 'move' if move else 'keep', 'before': [ref], 'after': [after],
                              'reason': 'Reviewed fixture reference'})
        edges = deepcopy(context['edges'])
        for edge in edges:
            if edge['edgeId'] == 'e_consumer':
                edge.update(to='tmp:notification', watchPaths=['/content/notification'])

        def responsibility(old, new):
            return {'before': [{'nodeId': n, 'path': p} for n, p in old],
                    'after': [{'nodeId': n, 'path': p} for n, p in new], 'reason': 'Reviewed fixture ownership'}
        structure = {'schemaVersion': '0.0.1', 'kind': 'split', 'retainedNodeId': 'n_alpha',
                     'sources': context['sources'], 'targetNodeIds': ['n_alpha', 'tmp:notification'],
                     'responsibilities': [
                         responsibility([('n_alpha', '/content/task')], [('n_alpha', '/content/task')]),
                         responsibility([('n_alpha', '/content/notify')],
                                        [('tmp:notification', '/content/notification')])],
                     'references': decisions, 'edges': edges}
        value = proposal('prop_golden_split')
        value['operations'] = [
            self.op('retain', 'update_node', nodeId='n_alpha', expectedRevision=1,
                    changes=[{'op': 'remove', 'path': '/content/notify'}]),
            self.op('notification', 'create_node', tempId='tmp:notification', node={
                'layer': 'L1', 'type': 'design_rule', 'title': 'Notification',
                'content': {'notification': {'rule': 'Extracted notification'}}}),
            self.op('consumer', 'update_edge', edgeId='e_consumer', expectedRevision=1, changes=[
                {'op': 'replace', 'path': '/to', 'value': 'tmp:notification'},
                {'op': 'replace', 'path': '/watchPaths', 'value': ['/content/notification']}]),
            self.op('view', 'update_view', viewId='v_shared', expectedRevision=1, changes=[
                {'op': 'replace', 'path': '/sections/1/nodeIds/0', 'value': 'tmp:notification'}]),
            self.op('artifact', 'update_artifact', artifactId='a_shared', expectedRevision=1, changes=[
                {'op': 'replace', 'path': '/bindings/0/nodeId', 'value': 'tmp:notification'}])]
        value['restructuring'] = structure
        return value

    def test_declared_split(self):
        change = self.compile(self.split())
        self.assertEqual(change['restructuring']['kind'], 'split')
        self.assertEqual({op['entity'] for op in change['operations']}, {'node', 'edge', 'view', 'artifact'})
        prepared, updates, _, count = self.prepare(change)
        self.assertIn('destructive_change', prepared['approvalRequirement']['riskFlags'])
        self.pin(prepared, EXPECTED['split'], count, updates)


EXPECTED = {
    'resolved': {
        'keys': ('schemaVersion kind changeSet projectRoot impacts impactAnalysis '
                 'approvalRequirement warnings contentValidation impactHops lifecycleChanges '
                 'requestHash'),
        'warnings': [
            'n_arc_008: content schema unavailable; semantic content unverified',
            'n_feat_012: content schema unavailable; semantic content unverified',
            'n_prd_003: content schema unavailable; semantic content unverified',
            'n_ux_005: content schema unavailable; semantic content unverified',
            ('n_b291c41c994c5bcaa5eacad1956b3b7a: content schema unavailable; semantic content '
             'unverified'),
            'e_85791951c71951a0aa2bdb45c0b054ab: suggested edge is not auto-propagation ground',
        ],
        'hash': 'd036a02c66b27971590647f359fc10cc55e0184f868fbe57213e2a34ac827b78',
        'modelWarnings': 6,
        'updates': [
            'model/edges/e_85791951c71951a0aa2bdb45c0b054ab.json',
            'model/nodes/n_b291c41c994c5bcaa5eacad1956b3b7a.json',
            'model/nodes/n_dom_002.json',
        ],
    },
    'transition': {
        'keys': ('schemaVersion kind changeSet projectRoot impacts impactAnalysis '
                 'approvalRequirement warnings contentValidation lifecycleChanges requestHash'),
        'warnings': [
            'n_feat_012: content schema unavailable; semantic content unverified',
            ('3 model warnings about records this ChangeSet neither writes nor reviews not listed '
             '(inspan validate lists them)'),
        ],
        'hash': '5b1b4ddd52aa30d516e0c623eaa7d3a2553b794ff68291229641e57b35afe38b',
        'modelWarnings': 2,
        'updates': [
            'model/nodes/n_feat_012.json',
        ],
    },
    'edge': {
        'keys': ('schemaVersion kind changeSet projectRoot impacts impactAnalysis '
                 'approvalRequirement warnings contentValidation impactHops requestHash'),
        'warnings': [
            'n_feat_012: content schema unavailable; semantic content unverified',
            'n_prd_003: content schema unavailable; semantic content unverified',
            ('2 model warnings about records this ChangeSet neither writes nor reviews not listed '
             '(inspan validate lists them)'),
        ],
        'hash': '86e35f51510248096b22a740a090e0c804ddd7fcc5b79fa5fec5a860bfcdbe5b',
        'modelWarnings': 3,
        'updates': [
            'model/edges/e_001.json',
        ],
    },
    'config': {
        'keys': ('schemaVersion kind changeSet projectRoot impacts impactAnalysis '
                 'approvalRequirement warnings contentValidation requestHash'),
        'warnings': [
            'n_arc_008: content schema unavailable; semantic content unverified',
            'n_feat_012: content schema unavailable; semantic content unverified',
            'n_prd_003: content schema unavailable; semantic content unverified',
            'n_ux_005: content schema unavailable; semantic content unverified',
        ],
        'hash': '2309ccc05b343b12a3508c4c235e8282599a17b5e84e3f07521d45103192cb2e',
        'modelWarnings': 4,
        'updates': [
            'config.json',
        ],
    },
    'warnings': {
        'keys': ('schemaVersion kind changeSet projectRoot impacts impactAnalysis '
                 'approvalRequirement warnings contentValidation requestHash'),
        'warnings': [
            'n_arc_008: content schema unavailable; semantic content unverified',
            'n_ux_005: content schema unavailable; semantic content unverified',
            'e_df2cb770c9d057cbb31092d43d908888: suggested edge is not auto-propagation ground',
            ('4 model warnings about records this ChangeSet neither writes nor reviews not listed '
             '(inspan validate lists them)'),
        ],
        'hash': '176070e61e4a01d6f8ab9f1e550dc8d8f5c8f845e7b899bf04eaef4300234863',
        'modelWarnings': 4,
        'updates': [
            'model/edges/e_df2cb770c9d057cbb31092d43d908888.json',
            'model/nodes/n_dom_002.json',
        ],
    },
    'delete': {
        'keys': ('schemaVersion kind changeSet projectRoot impacts impactAnalysis '
                 'approvalRequirement warnings contentValidation requestHash'),
        'warnings': [
            ('4 model warnings about records this ChangeSet neither writes nor reviews not listed '
             '(inspan validate lists them)'),
        ],
        'hash': '3662b9d00e2f6ab1b36bb9fd43a61cc0d0e1890dcb31e5c0a61df4ddfe426a4b',
        'modelWarnings': 1,
        'updates': [
            'model/nodes/n_1287678cec305c9a89b9d536cec32186.json',
            'trash/nodes/t_0c19f22a826453f696677227d8e08a4a.json',
        ],
    },
    'rollback': {
        'keys': ('schemaVersion kind changeSet projectRoot impacts impactAnalysis '
                 'approvalRequirement warnings contentValidation impactHops requestHash'),
        'warnings': [
            'n_arc_008: content schema unavailable; semantic content unverified',
            'n_feat_012: content schema unavailable; semantic content unverified',
            'n_prd_003: content schema unavailable; semantic content unverified',
            'n_ux_005: content schema unavailable; semantic content unverified',
            ('Compensating rollback: restored Nodes are draft; semantic and implementation '
             'validation remain unverified.'),
        ],
        # Restoring n_dom_002 (an L1 domain_rule) changes a rule: riskFlags carry weakens_rule.
        'hash': '71d530baa25b2aa7bfd211d87a9d9b0d8a2c2240bd701b55c96290ec04431166',
    },
    'repair': {
        'keys': ('schemaVersion kind changeSet projectRoot impacts impactAnalysis '
                 'approvalRequirement warnings contentValidation repairs requestHash'),
        'warnings': [
            ('6 model warnings about records this ChangeSet neither writes nor reviews not listed '
             '(inspan validate lists them)'),
            ('Repair: the replaced bytes stay in the journal (inspan trace, inspan diff); a repair '
             'ChangeSet cannot be rolled back.'),
        ],
        'hash': 'c5f8adfc6763209863db2dbffacbfe600032f23cd6993cc129c17e07c8fb00a4',
        'modelWarnings': 1,
        'updates': [
            'model/nodes/n_dom_002.json',
        ],
    },
    'discard': {
        'keys': ('schemaVersion kind changeSet projectRoot impacts impactAnalysis '
                 'approvalRequirement warnings contentValidation repairs requestHash'),
        'warnings': [
            ('6 model warnings about records this ChangeSet neither writes nor reviews not listed '
             '(inspan validate lists them)'),
            ('Repair: the replaced bytes stay in the journal (inspan trace, inspan diff); a repair '
             'ChangeSet cannot be rolled back.'),
        ],
        'hash': '95bda9fca0884be9070d94e74593cca4bc1cb996a1b3268b7bf50b03514f7ad1',
        'modelWarnings': 1,
        'updates': [
            'model/nodes/copy of n_dom_002.json',
        ],
    },
    'replace': {
        'keys': ('schemaVersion kind changeSet projectRoot impacts impactAnalysis '
                 'approvalRequirement warnings contentValidation impactHops repairs requestHash'),
        'warnings': [
            'n_arc_008: content schema unavailable; semantic content unverified',
            'n_feat_012: content schema unavailable; semantic content unverified',
            'n_prd_003: content schema unavailable; semantic content unverified',
            'n_ux_005: content schema unavailable; semantic content unverified',
            ('2 model warnings about records this ChangeSet neither writes nor reviews not listed '
             '(inspan validate lists them)'),
            ('Repair: the replaced bytes stay in the journal (inspan trace, inspan diff); a repair '
             'ChangeSet cannot be rolled back.'),
        ],
        'hash': '79eeaecf2cf5f598daf4a3f7529b069673e254143bdad5bd587b7da40b0803ad',
        'modelWarnings': 5,
        'updates': [
            'model/nodes/n_dom_002.json',
        ],
    },
    'view': {
        'keys': ('schemaVersion kind changeSet projectRoot impacts impactAnalysis '
                 'approvalRequirement warnings contentValidation requestHash'),
        'warnings': [
            'n_arc_008: content schema unavailable; semantic content unverified',
            'n_feat_012: content schema unavailable; semantic content unverified',
            'n_prd_003: content schema unavailable; semantic content unverified',
            'n_ux_005: content schema unavailable; semantic content unverified',
        ],
        'hash': '421202aef5c9dead09089d5aff10d957b1a7738b70efcfe36ea4930a47b3ba7d',
        'modelWarnings': 4,
        'updates': [
            'model/views/v_case_overview.json',
        ],
    },
    'split': {
        'keys': ('schemaVersion kind changeSet projectRoot impacts impactAnalysis '
                 'approvalRequirement warnings contentValidation impactHops requestHash'),
        'warnings': [
            'n_alpha: content schema unavailable; semantic content unverified',
            'n_consumer: content schema unavailable; semantic content unverified',
            'n_unrelated: content schema unavailable; semantic content unverified',
            'n_c9241362f3fe5f78b0428191deb735cb: content schema unavailable; semantic content unverified',
            ('4 model warnings about records this ChangeSet neither writes nor reviews not listed '
             '(inspan validate lists them)'),
            ('Declared restructuring is structurally checked; responsibility meaning and '
             'implementation remain unverified.'),
        ],
        'hash': '5892826e8539355148f11772dfc0d49b81658c88882ed0003fea4a6d1ff9e1c4',
        'modelWarnings': 5,
        'updates': [
            'model/artifacts/a_shared.json',
            'model/edges/e_consumer.json',
            'model/nodes/n_alpha.json',
            'model/nodes/n_c9241362f3fe5f78b0428191deb735cb.json',
            'model/views/v_shared.json',
        ],
    },
}


if __name__ == '__main__':
    unittest.main()
