import os

# These small matrix operations run faster without BLAS thread overhead.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np
import matplotlib.pyplot as plt
import pylcp
import scipy.constants as cts
import lmfit



atom = pylcp.atom('23Na')
mass = (atom.state[2].gamma*atom.mass)/(cts.hbar*(100*2*np.pi*atom.transition[1].k)**2)
# print(mass)



def return_hamiltonian(Fl, Delta):
    Hg, Bgq = pylcp.hamiltonians.singleF(F=Fl, gF=0, muB=1) # type: ignore
    He, Beq = pylcp.hamiltonians.singleF(F=Fl+1, gF=1/(Fl+1), muB=1) # type: ignore
    dijq = pylcp.hamiltonians.dqij_two_bare_hyperfine(Fl, (Fl+1))
    hamiltonian = pylcp.hamiltonian(Hg, -Delta*np.eye(He.shape[0])+He, Bgq, Beq, dijq, mass=mass)

    return hamiltonian

# Now, make 1D laser beams:
def return_lasers(delta, s, pol):
    if pol[0][2]>0 or pol[0][1]>0:
        pol_coord = 'spherical'
    else:
        pol_coord = 'cartesian'

    return pylcp.laserBeams([
        {'kvec':np.array([0., 0., 1.]), 'pol':pol[0],
         'pol_coord':pol_coord, 'delta':delta, 's':s},
        {'kvec':np.array([0., 0., -1.]), 'pol':pol[1],
         'pol_coord':pol_coord, 'delta':delta, 's':s},
        ], beam_type=pylcp.infinitePlaneWaveBeam)

magField = pylcp.constantMagneticField(np.array([0., 0., 0.]))

# Now make a bunch of polarization keys:
pols = {'$\\sigma^+\\sigma^-$':[np.array([0., 0., 1.]), np.array([1., 0., 0.])],
        '$\\sigma^+\\sigma^+$':[np.array([0., 0., 1.]), np.array([0., 0., 1.])]}

phi = [0, np.pi/4, np.pi/2]
phi_keys = ['$\\phi=0$', '$\\phi=\\pi/4$', '$\\phi=\\pi/2$']
for phi_i, key_beam in zip(phi, phi_keys):
        pols[key_beam] = [np.array([1., 0., 0.]), np.array([np.cos(phi_i), np.sin(phi_i), 0.])]
det = -2.5
s = 1.0

hamiltonian = return_hamiltonian(2, det)

v = np.concatenate((np.arange(0.001, 0.01, 0.001),
                    np.arange(0.01, 0.02, 0.002),
                    np.arange(0.02, 0.03, 0.005),
                    np.arange(0.03, 0.1, 0.01),
                    np.arange(0.1, 5.1, 0.1)))

tmax = 1e5
det = -2.73
s = 1.25
key =  '$\\sigma^+\\sigma^-$'

laserBeams = return_lasers(0., s, pol=pols[key])
hamiltonian = return_hamiltonian(2, det)

obe = pylcp.obe(laserBeams, magField, hamiltonian,
                include_mag_forces=False)

obe.set_initial_position(np.array([0., 0., 0.]))
obe.set_initial_velocity(np.array([0., 0., 0.]))
obe.set_initial_rho_equally()

obe.evolve_motion(
    [0, tmax],
    t_eval=np.linspace(0, tmax, 501),
    random_recoil=True,
    # pylcp's recoil solver needs an explicit empty event list with newer SciPy.
    events=[],
    progress_bar=True,
    max_scatter_probability=0.5,
    record_force=True,
    freeze_axis=[True, True, False]
)

fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.75))
ll = 0
styles = ['-', '--', '-.']
for jj in range(3):
    ax[0].plot(obe.sol.t/1e3,# pyright: ignore[reportOptionalMemberAccess]
               obe.sol.v[jj], styles[jj], # pyright: ignore[reportOptionalMemberAccess]
               color='C%d'%ll, linewidth=0.75)
    ax[1].plot(obe.sol.t/1e3,# pyright: ignore[reportOptionalMemberAccess]
               obe.sol.r[jj],# pyright: ignore[reportOptionalMemberAccess]
               styles[jj], color='C%d'%ll, linewidth=0.75)

#ax[1].set_ylim(-5., 5.)
ax[0].set_ylabel(r'$v_i/(\Gamma/k)$')
ax[1].set_ylabel('$k r_i$')
ax[0].set_xlabel(r'$10^{3} \Gamma t$')
ax[1].set_xlabel(r'$10^{3} \Gamma t$')
fig.subplots_adjust(left=0.1, wspace=0.22)

# Sample the moving axis after the first 20% of the trajectory has elapsed.
# A single trajectory provides a time-sampled velocity distribution.
vs = obe.sol.v[2, obe.sol.t >= 0.2*tmax]
xb = np.arange(-0.1, 0.1, 0.005)
fig_hist, ax_hist = plt.subplots(1, 1)
ax_hist.hist(vs, bins=xb)
x = xb[:-1] + np.diff(xb)/2
y = np.histogram(vs, bins=xb)[0]

model = lmfit.models.GaussianModel(prefix='A_')
params = model.make_params()
params['A_sigma'].value = 0.05

ok = y > 0
if np.count_nonzero(ok) > 3:
    result = model.fit(y[ok], params, x=x[ok], weights=1/np.sqrt(y[ok]))
    x_fit = np.linspace(-0.1, 0.1, 101)
    ax_hist.plot(x_fit, result.eval(x=x_fit))

    # Convert the fitted width from Gamma/k units to temperature in microkelvin.
    temperature_uK = (result.best_values['A_sigma']**2 * mass * cts.hbar
                      * atom.state[2].gamma / cts.k * 1e6)
    print('Temperature: %.1f uK' % temperature_uK)
else:
    print('Temperature fit unavailable: too few populated velocity bins.')

ax_hist.set_xlabel(r'$v/(\Gamma/k)$')
ax_hist.set_ylabel('Counts')
plt.show()
