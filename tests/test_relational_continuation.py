import pytest
import torch
from graphbind.relational_continuation import continued_budget, migrate_supervised_grammar_contract


def test_budget_reallocation_preserves_spent_time_and_total():
    original = {'limits': {'diagnostics': 4, 'warmstart': 12, 'joint': 6, 'evaluation': 2},
        'used_seconds': {'diagnostics': .7, 'warmstart': 12.001, 'joint': 0., 'evaluation': 0.},
        'maximum_total_seconds': 24, 'scope': 'Full ownership wall time'}
    revised = {'diagnostics': 1, 'warmstart': 16, 'joint': 5, 'evaluation': 2}
    result = continued_budget(original, revised)
    assert result['used_seconds'] == original['used_seconds']
    assert result['used_seconds'] is not original['used_seconds']
    assert result['maximum_total_seconds'] == 24
    with pytest.raises(ValueError, match='total GPU budget'):
        continued_budget(original, {**revised, 'warmstart': 17})
    with pytest.raises(ValueError, match='charge all spent'):
        continued_budget(original, original['limits'])
    with pytest.raises(ValueError, match='every original'):
        continued_budget(original, {'warmstart': 24})
    with pytest.raises(ValueError, match='positive integer'):
        continued_budget(original, {**revised, 'joint': 5.0})


def test_sft_contract_migration_replaces_local_symlink_without_modifying_source(tmp_path):
    original = tmp_path/'original.pt'
    linked = tmp_path/'continued.pt'
    payload = {'stage': {'component': 'pooled_parser', 'epoch': 1},
        'grammar_array_guard': 2_147_483_647, 'learned': {'weight': torch.randn(4, 8)},
        'cpu_rng': torch.get_rng_state(), 'optimizer': {'step': torch.tensor(23)}}
    torch.save(payload, original)
    before = original.read_bytes()
    linked.symlink_to(original)
    note = migrate_supervised_grammar_contract(linked)
    assert original.read_bytes() == before and not linked.is_symlink()
    restored = torch.load(linked, weights_only=True)
    torch.testing.assert_close(restored['learned']['weight'], payload['learned']['weight'], atol=0, rtol=0)
    assert torch.equal(restored['cpu_rng'], payload['cpu_rng'])
    assert restored['optimizer'] == payload['optimizer']
    assert note['tensor_optimizer_rng_changes'] is False
    with pytest.raises(ValueError, match='already declares'):
        migrate_supervised_grammar_contract(linked)
    payload['stage'] = {'stage': 'completed_bounded_joint_pass', 'epoch': 1}
    torch.save(payload, linked)
    with pytest.raises(ValueError, match='no joint state migration'):
        migrate_supervised_grammar_contract(linked)
