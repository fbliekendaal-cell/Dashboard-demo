import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analyses import _build_questionnaire_return_profile


def _participants():
    rows = []
    observation_end = pd.Timestamp('2025-01-01')
    for index in range(65):
        questionnaire_id = 1 if index < 60 else 2
        rows.append({
            'participant_id': index + 1,
            'questionnaire_id': questionnaire_id,
            'questionnaire_name': 'Leefstijl' if questionnaire_id == 1 else 'Kleine groep',
            'first_at': pd.Timestamp('2023-01-01'),
            'observation_end': observation_end,
            'returned_90': index < 20,
            'returned_180': index < 30,
            'returned_365': index < 40,
            'age': 25 if index % 2 == 0 else 35,
            'gender': 0 if index % 2 == 0 else 1,
        })
    return pd.DataFrame(rows)


def test_return_profile_compares_horizons_and_suppresses_small_groups():
    horizons, by_questionnaire, demographics, meta = _build_questionnaire_return_profile(
        _participants(),
        horizon_days=180,
        questionnaire_id=None,
        min_group_size=30,
    )

    assert horizons['Volledige follow-up (n)'].tolist() == [65, 65, 65]
    assert horizons['Tweede invulling (n)'].tolist() == [20, 30, 40]
    assert by_questionnaire['Vragenlijst-ID'].dropna().astype(int).tolist() == [1]
    assert set(demographics['Profielkenmerk']) == {'Leeftijd', 'Geslacht'}
    assert meta['eligible_participants'] == 65
    assert meta['profile_eligible_participants'] == 65
    assert meta['no_return_participants'] == 35


def test_return_profile_filters_demographics_to_selected_questionnaire():
    _, by_questionnaire, demographics, meta = _build_questionnaire_return_profile(
        _participants(),
        horizon_days=180,
        questionnaire_id=1,
        min_group_size=10,
    )

    assert set(by_questionnaire['Vragenlijst-ID'].dropna().astype(int)) == {1}
    assert set(demographics['Vragenlijst-ID']) == {1}
    assert meta['eligible_participants'] == 65
    assert meta['profile_eligible_participants'] == 60
    assert meta['profile_questionnaire_id'] == 1


def test_return_profile_loads_demo_csv_tables(monkeypatch):
    import analyses

    completions = pd.DataFrame({
        'id': [1, 2, 3, 4, 5],
        'participant_id': [10, 10, 20, 30, 20],
        'questionnaire_id': [1, 2, 1, 2, 1],
        'created_at': [
            '2023-01-01',
            '2023-03-01',
            '2023-01-01',
            '2023-01-01',
            '2023-11-01',
        ],
    })
    questionnaires = pd.DataFrame({
        'id': [1, 2],
        'internal_name': ['Leefstijl', 'Medisch profiel'],
    })
    participants = pd.DataFrame({
        'id': [10, 20, 30],
        'rec_age_current': [35, 45, 50],
        'rec_user_gender': [0, 1, 0],
    })
    monkeypatch.setattr(analyses, 'load_completions', lambda db_url: completions)
    monkeypatch.setattr(analyses, 'load_questionnaires', lambda db_url: questionnaires)
    monkeypatch.setattr(analyses, 'load_participants', lambda db_url: participants)

    horizons, by_questionnaire, demographics, meta = analyses.analyse_questionnaire_return_profile(
        db_url='',
        horizon_days=90,
        min_group_size=1,
    )

    assert horizons['Volledige follow-up (n)'].tolist() == [3, 3, 0]
    assert horizons['Tweede invulling (n)'].tolist() == [1, 1, 0]
    assert set(by_questionnaire['Vragenlijst']) == {'Leefstijl', 'Medisch profiel'}
    assert set(demographics['Profielkenmerk']) == {'Leeftijd', 'Geslacht'}
    assert meta['profile_returned_participants'] == 1


def test_return_profile_rejects_unsupported_followup_horizon():
    from analyses import analyse_questionnaire_return_profile

    with pytest.raises(ValueError, match='horizon_days'):
        analyse_questionnaire_return_profile(db_url='', horizon_days=120)
