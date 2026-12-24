"""Desk simulator: the scenario 3 pair, the other scenarios, repeatability and bad arguments."""
import math

import pytest

import run as sim


def test_future_passes_the_obstacle_and_reaches_the_goal():
    res = sim.simulate('s3', 'future')
    assert res['contact'] is None and res['clearance'] > 0
    assert res['reached'] is not None
    assert res['failures'] == 0


def test_now_hits_the_obstacle():
    res = sim.simulate('s3', 'now')
    assert res['contact'] is not None and res['reached'] is None


@pytest.mark.parametrize('scenario', ['s1a', 's2_030', 's4'])
def test_other_scenarios_run_without_contact_or_failed_solves(scenario):
    res = sim.simulate(scenario)
    assert res['failures'] == 0
    assert res['contact'] is None


def test_same_run_twice_is_identical():
    first, second = (sim.simulate('s4', seconds=4.0)['log']['pose'] for _ in range(2))
    assert first == second


def test_speed_changes_no_faster_than_the_limit():
    pose, speed = sim.move((0.0, 0.0, 0.0), 0.0, (0.22, 0.0))
    assert speed == pytest.approx(sim.ACCEL_MAX * sim.T_STEP)
    assert 0 < pose[0] < 0.22 * sim.T_STEP


def test_turning_on_the_spot():
    pose, _ = sim.move((0.0, 0.0, 0.0), 0.0, (0.0, 0.8))
    assert pose == pytest.approx((0.0, 0.0, 0.8 * sim.T_STEP))
    assert math.isfinite(pose[2])


@pytest.mark.parametrize('args, message', [
    (['--scenario', 'nope'], 'invalid choice'),
    (['--scenario', 's3', '--prediction', 'maybe'], 'invalid choice'),
    (['--scenario', 's3', '--seconds', '-1'], '--seconds must be between'),
    (['--scenario', 's3', '--seconds', 'nan'], '--seconds must be between'),
    (['--scenario', 's3', '-o', 'x.txt'], '.png or .gif'),
    (['--scenario', 's3', '-o', 'no_such_folder/x.png'], 'folder does not exist'),
])
def test_bad_arguments_give_a_message_not_a_traceback(args, message, capsys):
    with pytest.raises(SystemExit) as error:
        sim.main(args)
    assert error.value.code == 2
    assert message in capsys.readouterr().err


def test_bare_robot_is_measured_as_a_disc_without_the_plank():
    res = sim.simulate('lab2_t3', footprint='burger')
    assert res['contact'] is None
    assert res['reached'] is not None
