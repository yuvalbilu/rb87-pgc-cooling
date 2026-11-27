"""Analytic convergence and output checks; run with python -m unittest test_na_force_profile_3d."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from contextlib import redirect_stdout
import io
import tempfile
import unittest
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('force3d', ROOT / 'na-force-profile-3d.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

class KnownForceOBE:
    def __init__(self, force):
        self.function = force
        self.sampled_times = []
    def set_initial_position_and_velocity(self, position, velocity):
        self.position = np.asarray(position)
        self.velocity = np.asarray(velocity)
    def set_initial_rho_from_rateeq(self): pass
    def set_initial_rho_equally(self): pass
    def set_initial_rho(self, rho): pass
    def evolve_density(self, interval, t_eval, **kwargs):
        self.sol = SimpleNamespace(t=t_eval, success=True, message='',
            r=self.position[:,None] + self.velocity[:,None]*(t_eval-interval[0]),
            rho=np.zeros((1,1,len(t_eval))))
    def force(self, r, t, rho):
        self.sampled_times.extend(t)
        return self.function(t)

class CumulativeTests(unittest.TestCase):
    def run_known(self, function, **overrides):
        settings = dict(burn_in=10., min_average_time=20., cycles_per_window=1.,
                        integration_chunk=17., sample_dt=.05,
                        max_average_time=4000., max_wall_time=20.)
        settings.update(overrides)
        model = KnownForceOBE(function)
        force, info = m.cumulative_force(model, np.zeros(3),
                                        np.array([1., np.sqrt(2), 0.]), **settings)
        return model, force, info
    def test_burn_in_excluded_and_two_doublings_required(self):
        model, force, info = self.run_known(
            lambda t: np.array([np.where(t < 10., 100., -0.03), 0*t, 0*t]))
        self.assertTrue(info['converged'])
        self.assertEqual(info['checks'], 2)
        self.assertEqual(info['averaging_time'], 80.)
        self.assertGreaterEqual(min(model.sampled_times), 10.)
        np.testing.assert_allclose(force, [-.03, 0, 0], atol=1e-14)
    def test_quasiperiodic_force_matches_analytic_integral(self):
        a, b = 1., np.sqrt(2)
        _, force, info = self.run_known(lambda t: np.array([
            -.03 + .02*np.sin(a*t), .015*np.cos(b*t), .01*np.sin((a+b)*t)]))
        self.assertTrue(info['converged'])
        start = 10.; end = start + info['averaging_time']; T=end-start
        exact = [-.03+.02*(np.cos(a*start)-np.cos(a*end))/(a*T),
                 .015*(np.sin(b*end)-np.sin(b*start))/(b*T),
                 .01*(np.cos((a+b)*start)-np.cos((a+b)*end))/((a+b)*T)]
        np.testing.assert_allclose(force, exact, atol=1e-6)
        np.testing.assert_allclose(force, [-.03,0,0], atol=5e-4)
    def test_drift_not_converged_returns_whole_accumulated_average(self):
        _, force, info = self.run_known(lambda t: np.array([.01*t, 0*t, 0*t]),
                                        max_average_time=90., force_atol=1e-6)
        self.assertFalse(info['converged'])
        self.assertEqual(info['status'], 'average_time_limit')
        self.assertEqual(info['averaging_time'], 90.)
        np.testing.assert_allclose(force, [.55,0,0], atol=1e-14)
        self.assertTrue(np.isfinite(info['last_check_force_change']).all())
    def test_final_budget_is_checked_with_exact_half_windows(self):
        def cancelling_transient(t):
            x = t-10.
            f = np.where(x < 20., .01*np.sin(np.pi*x/20.),
                         np.where(x < 22.5, -.08*np.sin(np.pi*(x-20.)/2.5), 0.))
            return np.array([f, 0*t, 0*t])
        _, force, info = self.run_known(cancelling_transient,
            max_average_time=90., sample_dt=.005, force_atol=1e-4)
        self.assertTrue(info['converged'])
        self.assertEqual(info['averaging_time'], 90.)
        self.assertEqual(info['last_check_time'], 90.)
        np.testing.assert_allclose(force, [0,0,0], atol=1e-6)
    def test_periods_and_aligned_doublings(self):
        for v in (np.array([.1,0,0]), np.array([.1,.1,0])/np.sqrt(2)):
            period=m.common_field_period(v)
            cycles=v*period/(2*np.pi)
            np.testing.assert_allclose(cycles,np.round(cycles),atol=1e-14)
            checkpoints,_=m.averaging_schedule(v,20.,4.,2e5,8)
            np.testing.assert_allclose(np.array(checkpoints)/period,
                                       np.round(np.array(checkpoints)/period))
            np.testing.assert_allclose(np.diff(np.log2(checkpoints)),1.)
        self.assertTrue(np.isnan(m.common_field_period([1.,np.sqrt(2),0.])))
    def test_smooth_window_rejects_endpoint_phase_bias(self):
        t = np.linspace(0., 111., 20001)
        constant = np.array([-.003, 0., .004])
        force = constant[:, None] + .1*np.cos(np.array([1., np.sqrt(2), 2.])[:, None]*t)
        plain = np.trapezoid(force, t, axis=1) / t[-1]
        self.assertGreater(np.max(np.abs(plain-constant)), 5e-4)
        tapered = m.weighted_force_average(t, force, .721, 110.345)
        np.testing.assert_allclose(tapered, constant, atol=2e-6, rtol=0.)
    def test_phase_average_cancels_slow_beat_and_keeps_locked_phase(self):
        class PhaseForce:
            position = np.array([.2, .4, .7])

            def stationary_density(self, position):
                return None, 0.

            def solve_trajectory(self, *args, **kwargs):
                return SimpleNamespace(sol=lambda t: None)

            def force(self, position, times, states):
                x, y, z = position
                return np.array([.1*np.cos(4*x-5*y), .2*np.sin(x-y),
                                 np.cos(y-z)])

        direction = np.array([np.sqrt(1.5), 1., 1.])
        direction /= np.linalg.norm(direction)
        phase_axis = m.independent_phase_axis(direction)
        np.testing.assert_array_equal(phase_axis, [0., 1., 1.])
        self.assertIsNone(m.independent_phase_axis(np.array([1., .5, .5])))
        force, info = m.phase_averaged_force(
            PhaseForce(), .001*direction, phase_axis,
            dict(burn_in=500., max_average_time=2e5, max_doublings=8, max_wall_time=5.,
                 rtol=1e-6, atol=1e-8, force_atol=1e-6, force_rtol=0.))
        self.assertTrue(info['converged'])
        np.testing.assert_allclose(force, [0., 0., np.cos(.3)], atol=1e-12)
    def test_wall_limit_during_burn_in_is_flagged(self):
        with patch.object(m, 'monotonic', side_effect=iter(range(100))):
            _,force,info=self.run_known(lambda t: np.array([0*t,0*t,0*t]),
                                       integration_chunk=5.,max_wall_time=2.)
        self.assertEqual(info['status'],'wall_time_during_burn_in')
        self.assertFalse(info['converged'])
        self.assertTrue(np.isnan(force).all())
    def test_pipeline_counts_unique_failures_and_saves_diagnostics(self):
        def point(task):
            di,vi,n,v,*_=task
            ok=not(di==0 and vi==0)
            return di,vi,-n*v,dict(converged=ok,status='converged' if ok else 'wall_time_limit',
                averaging_time=100.,burn_in_time=10.,wall_time=1.,chunks=4,checks=2,
                stable_checks=2 if ok else 0,force_change=np.ones(3)*.0001,field_period=np.nan,
                last_check_time=100.,last_check_force_change=np.ones(3)*.0001)
        output=io.StringIO()
        with patch.object(m,'calculate_force_point',side_effect=point),redirect_stdout(output):
            data=m.calculate_profiles(speeds=[.01,.1],workers=1,progress_bar=False)
        self.assertIn('1/18 independent',output.getvalue())
        self.assertEqual(data['independent_converged'].shape,(9,2))
        periodic = data['independent_method'] == 'periodic_bdf'
        np.testing.assert_array_equal(periodic.sum(axis=0), [2, 2])
        np.testing.assert_allclose(data['force_parallel_mean'],[-.01,-.1])
        self.assertFalse(data['average_converged'][0])
        self.assertTrue(data['average_converged'][1])
        with tempfile.TemporaryDirectory() as td:
            target=Path(td)/'data.npz'
            np.savez_compressed(target,**data)
            with np.load(target,allow_pickle=False) as stored:
                np.testing.assert_array_equal(stored['converged'],data['converged'])
            retried=[]
            def retry_point(task):
                retried.append(task[:2])
                di,vi,f,info=point(task)
                info.update(converged=True,status='converged',stable_checks=2)
                return di,vi,f,info
            with patch.object(m,'calculate_force_point',side_effect=retry_point):
                resumed=m.calculate_profiles(speeds=[.01,.1],workers=1,
                    progress_bar=False,resume_from=target,max_average_time=8e5)
            self.assertEqual(retried,[(0,0)])
            self.assertTrue(resumed['independent_converged'].all())
            np.testing.assert_allclose(resumed['force_vectors'],data['force_vectors'])
            with self.assertRaisesRegex(ValueError,'looser force_atol'):
                m.calculate_profiles(speeds=[.01,.1],workers=1,progress_bar=False,
                    resume_from=target,force_atol=1e-5)
            legacy = {key: value for key, value in data.items()
                      if key not in ('independent_method', 'independent_density_change',
                                     'independent_quadrature_change')}
            legacy['averaging_method'] = 'cumulative_doubling'
            np.savez_compressed(target, **legacy)
            retried.clear()
            with patch.object(m, 'calculate_force_point', side_effect=retry_point):
                resumed = m.calculate_profiles(speeds=[.01, .1], workers=1,
                    progress_bar=False, resume_from=target)
            self.assertEqual(retried, [tuple(point) for point in np.argwhere(periodic)])
            self.assertTrue(resumed['independent_converged'].all())
            for j,fig in enumerate(m.plot_results(data)):
                fig.savefig(Path(td)/f'plot-{j}.svg')
            plt.close('all')

if __name__=='__main__': unittest.main(verbosity=2)
