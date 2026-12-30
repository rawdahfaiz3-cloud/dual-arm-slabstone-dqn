import numpy as np
from slabstone.config import SimulationConfig
from slabstone.environment import SlabstoneInstallationEnv
from slabstone.physics.spring_array import SpringDamperArray
from slabstone.physics.sensor_model import DualForceTorqueSensors


def test_no_contact_before_gap():
    model=SpringDamperArray(initial_gap_m=0.04,damping_n_s_per_m=0.0)
    result=model.evaluate(0.02,0.0,0.0)
    assert np.allclose(result.total_force_n,0)
    assert np.allclose(result.total_torque_nm,0)


def test_unilateral_springs_do_not_pull():
    model=SpringDamperArray(initial_gap_m=0.04)
    result=model.evaluate(-0.02,0.0,0.0)
    assert np.all(result.penetration_m==0)
    assert np.allclose(result.total_force_n,0)


def test_sensor_vector_has_12_values_and_balances():
    model=SpringDamperArray(initial_gap_m=0.04)
    contact=model.evaluate(0.065,0,0)
    sensors=DualForceTorqueSensors(sensor_x_offset_m=0.18)
    state=sensors.measure(contact)
    assert state.shape==(12,)
    assert state[2]<0 and state[8]<0
    assert abs(state[4]+state[10])<1e-9
    assert abs(state[3])<1e-9 and abs(state[9])<1e-9


def test_nominal_press_reaches_success_condition():
    env=SlabstoneInstallationEnv(SimulationConfig())
    obs=env.reset()
    assert obs.shape==(12,)
    done=False
    for _ in range(13):
        obs,reward,done,info=env.step(1)  # +Z, toward wall
    assert done is True
    assert info['status']=='success'
    assert abs(obs[2]-(-30))<=5
    assert abs(obs[8]-(-30))<=5


def test_action_mapping_and_invalid_action():
    env=SlabstoneInstallationEnv()
    env.reset()
    env.step(3)
    assert env.rotation_x>0
    try:
        env.step(7)
    except ValueError:
        pass
    else:
        raise AssertionError('Invalid action should raise ValueError')


def test_randomized_spring_distribution_changes_per_element_gaps():
    env=SlabstoneInstallationEnv(SimulationConfig(),seed=11,randomize_springs=True)
    assert env.spring.gap.shape==(9,)
    assert np.ptp(env.spring.gap)>0
