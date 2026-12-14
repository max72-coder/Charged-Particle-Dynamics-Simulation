# Numerical Simulation and Validation of Charged Particle Dynamics in Electromagnetic Fields

A computational physics project investigating electron and singly ionized argon (Ar+) motion in uniform, prescribed electric and magnetic fields. The project combines analytical benchmarks, adaptive RK45 integration, an explicit fixed-step RK4 implementation and a convergence study relevant to computational plasma physics.

## Objectives

- Model the nonrelativistic Lorentz force in three dimensions.
- Reproduce circular, electric-field-driven, helical and crossed-field trajectories.
- Compare electrons and argon ions at equal kinetic energy.
- Quantify numerical error, energy conservation and RK4 convergence.

## Governing equations

The state vector contains the three position and three velocity components. In SI units,

- `dr/dt = v`
- `dv/dt = (q/m) * (E + v x B)`

For a uniform magnetic field, the cyclotron angular frequency is `omega = |q| B/m`, the period is `T = 2 pi/omega`, and the gyroradius is `rL = v_perp/omega`. In crossed, perpendicular uniform fields, the average drift velocity is `E x B / B^2`. The helical pitch is `v_parallel T`.

## Experiments and results

| Experiment | Main benchmark | Result |
|---|---|---|
| Magnetic field only | Electron radius | 5.685630 mm |
| Electric field only | Final x displacement at 20 ns | -35.176400 mm |
| 3D helical motion | Pitch per revolution | 17.861934 mm |
| Crossed fields | Mean y drift | -1.000000e6 m/s |
| Electron vs. argon ion (3 eV) | Gyroradii | 5.8407 mm / 1.5761 m |
| Fixed-step RK4 | Observed global position-error order | 3.997826 |

The adaptive RK45 cases are validated against analytical trajectories or expected physical invariants. The RK4 study uses six resolutions (10 to 320 steps per cyclotron period) over a fixed duration of three periods. Position error is the maximum Euclidean trajectory error normalized by the theoretical gyroradius; energy error is the maximum relative kinetic-energy deviation. At 320 steps per period, the position error is approximately 2.335e-6% and energy error is 7.640e-8%.

### Representative figures

![Magnetic trajectory](figures/01_magnetic.png)
<img width="609" height="624" alt="image" src="https://github.com/user-attachments/assets/577d516f-ec15-4d2c-88e3-33b463f94938" />
<img width="790" height="590" alt="image" src="https://github.com/user-attachments/assets/a14279c5-cec1-4bc9-b71c-24d00aa3cf73" />

![Helical motion](figures/03_helical.png)
<img width="767" height="810" alt="image" src="https://github.com/user-attachments/assets/0f72f1c8-c24b-4e69-9a3f-d4be42b3c75a" />

![Crossed fields](figures/04_exb.png)
<img width="1189" height="490" alt="image" src="https://github.com/user-attachments/assets/c908b2aa-3450-4521-9018-c63d7a4c84a4" />

![Species comparison](figures/05_species.png)
<img width="1289" height="489" alt="image" src="https://github.com/user-attachments/assets/88bbfc69-f959-4e76-b0c7-e6075f6f30ff" />

![RK4 convergence](figures/06_convergence.png)

## Reproduce the project

From the repository root, with Python 3.10 or newer:

```bash
python -m pip install -r requirements.txt
python simulate.py
```

The script performs all six experiments, checks numerical results using assertions, and writes PNG figures and CSV files. Run it in a fresh directory or expect existing generated results to be overwritten. Alternatively, upload `Charged_Particle_Dynamics.ipynb` to Google Colab and run its cells in order. The notebook is a consolidated, self-contained reconstruction of the experiments, not the original personal Colab notebook.

## Repository structure

```text
simulate.py                       # reproducible solver and experiments
Charged_Particle_Dynamics.ipynb     # Colab/Jupyter version
requirements.txt                  # Python dependencies
figures/                          # six generated figures
results/                          # trajectory data, metrics and convergence data
Technical_Report.pdf              # concise technical report
README.md                         # project description and instructions
```

## Scope and limitations

This is a collisionless, nonrelativistic single-particle test problem in uniform, prescribed fields. It is not a self-consistent plasma reactor, PIC/MCC solver, Maxwell field solver or semiconductor fabrication model. The equal-energy species comparison is a controlled benchmark and does not represent equal electron and ion temperatures in actual low-temperature plasmas. RK4 is not exactly energy conserving; energy error is assessed numerically. The reported very small errors apply only to these idealized tests, not to arbitrary plasma simulations.

## References

- Lorentz force and charged-particle motion: standard undergraduate electrodynamics.
- SciPy `solve_ivp` documentation: https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html
- SciPy physical constants: https://docs.scipy.org/doc/scipy/reference/constants.html
- Classical fourth-order Runge-Kutta method: standard numerical integration literature.

