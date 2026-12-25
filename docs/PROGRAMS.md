# 📜 Programs in the book

This catalogue follows the current manuscript numbering. Some Python source comment headings retain earlier numbers or placeholder labels. Identify a program by its filename and its entry in this catalogue.

All 144 numbered listings are supplied in `python_codes/`. Programs 3.11 and 6.8 are supporting libraries without separate stdout records. Other libraries may include executable demonstrations. The 142 corresponding output files are stored in `numerical_results/` under the source basename (with `.txt`).

| Program | File | Description |
|:-:|---|---|
| 1.1 | [`chapter01/picard_iteration.py`](../python_codes/chapter01/picard_iteration.py) | Picard iteration with SymPy |
| 1.2 | [`chapter01/one_step_methods.py`](../python_codes/chapter01/one_step_methods.py) | Euler, Heun and RK4 methods |
| 1.3 | [`chapter01/stiff_euler.py`](../python_codes/chapter01/stiff_euler.py) | Explicit and implicit Euler for a stiff problem |
| 1.4 | [`chapter01/fd_derivative.py`](../python_codes/chapter01/fd_derivative.py) | Truncation and rounding errors of difference quotients |
| 1.5 | [`chapter01/fd_bvp.py`](../python_codes/chapter01/fd_bvp.py) | Finite difference method with the Thomas algorithm |
| 1.6 | [`chapter01/shooting_secant.py`](../python_codes/chapter01/shooting_secant.py) | Nonlinear shooting with the secant method |
| 1.7 | [`chapter01/heat_ftcs.py`](../python_codes/chapter01/heat_ftcs.py) | FTCS scheme for the heat equation |
| 1.8 | [`chapter01/least_squares.py`](../python_codes/chapter01/least_squares.py) | Discrete and continuous least squares |
| 1.9 | [`chapter01/optimisation.py`](../python_codes/chapter01/optimisation.py) | Gradient descent and Newton's method |
| 1.10 | [`chapter01/convergence_order.py`](../python_codes/chapter01/convergence_order.py) | Observed order of convergence |
| 1.11 | [`chapter01/torch_collocation.py`](../python_codes/chapter01/torch_collocation.py) | Least-squares collocation trained with PyTorch |
| 2.1 | [`chapter02/perceptron.py`](../python_codes/chapter02/perceptron.py) | Perceptron learning of the AND function |
| 2.2 | [`chapter02/activation_check.py`](../python_codes/chapter02/activation_check.py) | Checking derivatives of activation functions |
| 2.3 | [`chapter02/relu_interpolation.py`](../python_codes/chapter02/relu_interpolation.py) | A one-hidden-layer ReLU network interpolating a function |
| 2.4 | [`chapter02/deep_relu_square.py`](../python_codes/chapter02/deep_relu_square.py) | Yarotsky's deep ReLU approximation of $x^{2}$ |
| 2.5 | [`chapter02/forward_backward.py`](../python_codes/chapter02/forward_backward.py) | Forward and backward propagation by hand for a 2-2-1 network |
| 2.6 | [`chapter02/torch_backprop_check.py`](../python_codes/chapter02/torch_backprop_check.py) | The gradients of Example 2.16 computed by PyTorch |
| 2.7 | [`chapter02/gradient_check.py`](../python_codes/chapter02/gradient_check.py) | Gradient checking with central differences |
| 2.8 | [`chapter02/network_derivatives.py`](../python_codes/chapter02/network_derivatives.py) | Derivatives of a network with respect to its input |
| 2.9 | [`chapter02/dual_numbers.py`](../python_codes/chapter02/dual_numbers.py) | Forward-mode AD with dual numbers |
| 2.10 | [`chapter02/reverse_mode.py`](../python_codes/chapter02/reverse_mode.py) | A minimal reverse-mode AD engine |
| 2.11 | [`chapter02/torch_autograd_graph.py`](../python_codes/chapter02/torch_autograd_graph.py) | Gradients and Jacobians with PyTorch autograd |
| 2.12 | [`chapter02/ad_loops.py`](../python_codes/chapter02/ad_loops.py) | Automatic differentiation through Newton's method |
| 2.13 | [`chapter02/sgd_regression.py`](../python_codes/chapter02/sgd_regression.py) | Stochastic gradient descent for a one-parameter regression |
| 2.14 | [`chapter02/optimisers.py`](../python_codes/chapter02/optimisers.py) | GD, heavy-ball momentum and Adam written from scratch |
| 2.15 | [`chapter02/lbfgs_adam.py`](../python_codes/chapter02/lbfgs_adam.py) | Adam versus Adam followed by L-BFGS |
| 2.16 | [`chapter02/initialisation.py`](../python_codes/chapter02/initialisation.py) | Activations in a deep tanh network for three initialisations |
| 2.17 | [`chapter02/numpy_mlp.py`](../python_codes/chapter02/numpy_mlp.py) | A 1-20-1 network trained by backpropagation and Adam in NumPy |
| 2.18 | [`chapter02/torch_mlp.py`](../python_codes/chapter02/torch_mlp.py) | Comparing tanh and ReLU derivatives for a sine target |
| 2.19 | [`chapter02/overfitting.py`](../python_codes/chapter02/overfitting.py) | Overfitting of noisy data and $L^{2}$ regularisation |
| 3.1 | [`chapter03/hand_residual.py`](../python_codes/chapter03/hand_residual.py) | Residual of a one-neuron trial solution by hand and by automatic differentiation |
| 3.2 | [`chapter03/linear_collocation.py`](../python_codes/chapter03/linear_collocation.py) | Least-squares collocation in a linear trial space |
| 3.3 | [`chapter03/poly_collocation.py`](../python_codes/chapter03/poly_collocation.py) | Least-squares collocation with polynomial trial functions of increasing degree |
| 3.4 | [`chapter03/pinn_ode.py`](../python_codes/chapter03/pinn_ode.py) | A first complete PINN for $u' = -u$, $u(0) = 1$ |
| 3.5 | [`chapter03/inverse_decay.py`](../python_codes/chapter03/inverse_decay.py) | Identification of a decay rate from noisy data |
| 3.6 | [`chapter03/grad_balance.py`](../python_codes/chapter03/grad_balance.py) | Gradient statistics of the loss terms and adaptive boundary weights |
| 3.7 | [`chapter03/sampling.py`](../python_codes/chapter03/sampling.py) | Point sets and the error of the sample mean of a model squared residual |
| 3.8 | [`chapter03/adaptive_sampling.py`](../python_codes/chapter03/adaptive_sampling.py) | Adaptive sampling for an interior layer |
| 3.9 | [`chapter03/linear_soft_hard.py`](../python_codes/chapter03/linear_soft_hard.py) | Soft versus hard initial condition for a linear trial function |
| 3.10 | [`chapter03/distance_function.py`](../python_codes/chapter03/distance_function.py) | Hard constraints from distance functions |
| 3.11 | [`chapter03/poisson1d.py`](../python_codes/chapter03/poisson1d.py) | A configurable one-dimensional Poisson solver |
| 3.12 | [`chapter03/hard_soft_poisson.py`](../python_codes/chapter03/hard_soft_poisson.py) | Hard versus soft boundary conditions and the effect of the boundary weight |
| 3.13 | [`chapter03/hp_activation.py`](../python_codes/chapter03/hp_activation.py) | Seed-to-seed variation, activation functions and network size |
| 3.14 | [`chapter03/hp_learning_rate.py`](../python_codes/chapter03/hp_learning_rate.py) | Effect of the Adam learning rate |
| 3.15 | [`chapter03/hp_collocation.py`](../python_codes/chapter03/hp_collocation.py) | Training loss, test residual and error for different numbers of collocation points |
| 3.16 | [`chapter03/spectral_bias.py`](../python_codes/chapter03/spectral_bias.py) | The same PINN for solutions of increasing frequency |
| 3.17 | [`chapter03/error_bound_check.py`](../python_codes/chapter03/error_bound_check.py) | A posteriori error bounds evaluated on trained PINNs |
| 3.18 | [`chapter03/pinn_poisson.py`](../python_codes/chapter03/pinn_poisson.py) | A hard-constraint PINN for the one-dimensional Poisson equation |
| 3.19 | [`chapter03/pinn_poisson2d.py`](../python_codes/chapter03/pinn_poisson2d.py) | PINN for the Poisson equation on the unit square with a hard boundary condition |
| 3.20 | [`chapter03/pinn_burgers_steady.py`](../python_codes/chapter03/pinn_burgers_steady.py) | PINN for the steady viscous Burgers equation with hard boundary conditions |
| 3.21 | [`chapter03/pinn_heat.py`](../python_codes/chapter03/pinn_heat.py) | Latin hypercube collocation for the heat equation |
| 4.1 | [`chapter04/ode_pinn.py`](../python_codes/chapter04/ode_pinn.py) | A small library for PINNs for ordinary differential equations |
| 4.2 | [`chapter04/classical.py`](../python_codes/chapter04/classical.py) | Classical reference solvers: Euler, RK4, finite differences and shooting |
| 4.3 | [`chapter04/decay_pinn.py`](../python_codes/chapter04/decay_pinn.py) | PINNs for $u' = -ku$, $u(0) = 1$ with $k = 1$, $10$, $50$ |
| 4.4 | [`chapter04/linear_first_order.py`](../python_codes/chapter04/linear_first_order.py) | PINN for $u' + 2tu = t$, $u(0) = 1$, and comparison with Euler and RK4 |
| 4.5 | [`chapter04/second_order_ivp.py`](../python_codes/chapter04/second_order_ivp.py) | Two formulations of a damped oscillator |
| 4.6 | [`chapter04/oscillator_periods.py`](../python_codes/chapter04/oscillator_periods.py) | The harmonic oscillator over an increasing number of periods |
| 4.7 | [`chapter04/nonlinear_ivp.py`](../python_codes/chapter04/nonlinear_ivp.py) | Training on logistic and Riccati equations |
| 4.8 | [`chapter04/time_marching.py`](../python_codes/chapter04/time_marching.py) | Time marching for the harmonic oscillator on eight periods |
| 4.9 | [`chapter04/pendulum.py`](../python_codes/chapter04/pendulum.py) | The nonlinear pendulum by a single PINN, by time marching and by RK4 |
| 4.10 | [`chapter04/bvp_linear.py`](../python_codes/chapter04/bvp_linear.py) | PINN for $-u'' + u = f$ with Dirichlet and with Robin conditions, and finite differences |
| 4.11 | [`chapter04/convection_diffusion.py`](../python_codes/chapter04/convection_diffusion.py) | A convection–diffusion boundary layer |
| 4.12 | [`chapter04/bratu.py`](../python_codes/chapter04/bratu.py) | The Bratu problem: exact branches, PINNs from two starts, and shooting |
| 4.13 | [`chapter04/lotka_volterra.py`](../python_codes/chapter04/lotka_volterra.py) | The Lotka–Volterra system: plain and causal PINNs against RK4 |
| 4.14 | [`chapter04/lv_inverse.py`](../python_codes/chapter04/lv_inverse.py) | Inverse Lotka–Volterra problem: parameters and solution from noisy data |
| 4.15 | [`chapter04/masses.py`](../python_codes/chapter04/masses.py) | Two coupled oscillators |
| 4.16 | [`chapter04/stiffness_demo.py`](../python_codes/chapter04/stiffness_demo.py) | Stiffness seen by classical solvers |
| 4.17 | [`chapter04/stiff_linear_pinn.py`](../python_codes/chapter04/stiff_linear_pinn.py) | PINNs for the stiff linear system with two trial functions and two point sets |
| 4.18 | [`chapter04/prothero_robinson.py`](../python_codes/chapter04/prothero_robinson.py) | Error bounds for the Prothero–Robinson equation |
| 4.19 | [`chapter04/vanderpol.py`](../python_codes/chapter04/vanderpol.py) | The van der Pol oscillator: single and time-marching PINNs against Radau |
| 4.20 | [`chapter04/convergence.py`](../python_codes/chapter04/convergence.py) | Observed orders of Euler, RK4 and shooting, and PINN errors against network width |
| 4.21 | [`chapter04/compare_methods.py`](../python_codes/chapter04/compare_methods.py) | Accuracy and cost of PINNs and classical methods on four test problems |
| 4.22 | [`chapter04/seed_study.py`](../python_codes/chapter04/seed_study.py) | Five initialisations of three PINNs, with a posteriori error bounds |
| 4.23 | [`chapter04/parametric_decay.py`](../python_codes/chapter04/parametric_decay.py) | Identifying a decay coefficient with a parametric PINN |
| 5.1 | [`chapter05/pde_pinn.py`](../python_codes/chapter05/pde_pinn.py) | A small library for PINNs for partial differential equations |
| 5.2 | [`chapter05/fd_pde.py`](../python_codes/chapter05/fd_pde.py) | Classical reference solvers for Chapter 5 |
| 5.3 | [`chapter05/poisson_compare.py`](../python_codes/chapter05/poisson_compare.py) | Poisson solvers with inhomogeneous boundary data |
| 5.4 | [`chapter05/helmholtz.py`](../python_codes/chapter05/helmholtz.py) | Increasing frequency: hard-constraint PINNs and the five-point method for $a = 1, 2, 4, 8$ |
| 5.5 | [`chapter05/neumann_poisson.py`](../python_codes/chapter05/neumann_poisson.py) | Mixed Dirichlet–Neumann conditions: soft and partly hard PINNs against the five-point scheme with ghost points |
| 5.6 | [`chapter05/convdiff2d.py`](../python_codes/chapter05/convdiff2d.py) | A convection-dominated problem with a boundary layer: PINN against central and upwind differences |
| 5.7 | [`chapter05/eigen_laplace.py`](../python_codes/chapter05/eigen_laplace.py) | The smallest Dirichlet eigenvalue of the unit square by minimising the Rayleigh quotient |
| 5.8 | [`chapter05/interface.py`](../python_codes/chapter05/interface.py) | An interface problem: one network, two networks with interface conditions, and finite differences |
| 5.9 | [`chapter05/heat_compare.py`](../python_codes/chapter05/heat_compare.py) | Heat equation with a fast initial transient: PINNs with different trial functions against FTCS and Crank–Nicolson |
| 5.10 | [`chapter05/advection.py`](../python_codes/chapter05/advection.py) | Advection with increasing speed: soft and hard PINNs, time marching, upwind and Lax–Wendroff |
| 5.11 | [`chapter05/wave.py`](../python_codes/chapter05/wave.py) | The wave equation on short and long time intervals: hard-constraint PINN against leapfrog |
| 5.12 | [`chapter05/wave_march.py`](../python_codes/chapter05/wave_march.py) | Time marching with four windows for the wave equation for $0\le t\le4$ |
| 5.13 | [`chapter05/heat_inverse.py`](../python_codes/chapter05/heat_inverse.py) | Estimating thermal diffusivity from scattered observations |
| 5.14 | [`chapter05/laplace_lshape.py`](../python_codes/chapter05/laplace_lshape.py) | Laplace equation on the L-shaped domain with a corner singularity |
| 5.15 | [`chapter05/lshape_enriched.py`](../python_codes/chapter05/lshape_enriched.py) | Singular-function enrichment for the L-shaped domain |
| 5.16 | [`chapter05/poisson_disk.py`](../python_codes/chapter05/poisson_disk.py) | Poisson equation in the unit disk with soft and hard boundary conditions |
| 5.17 | [`chapter05/burgers.py`](../python_codes/chapter05/burgers.py) | The Burgers benchmark: PINN against the Cole–Hopf solution and central differences with RK4 |
| 5.18 | [`chapter05/burgers_inverse.py`](../python_codes/chapter05/burgers_inverse.py) | Identifying the Burgers viscosity from scattered data |
| 5.19 | [`chapter05/schrodinger.py`](../python_codes/chapter05/schrodinger.py) | Two-output and split-step solvers for the nonlinear Schrödinger equation |
| 5.20 | [`chapter05/schrodinger_linear.py`](../python_codes/chapter05/schrodinger_linear.py) | Free Schrödinger equation: PINN and Crank–Nicolson |
| 5.21 | [`chapter05/kovasznay.py`](../python_codes/chapter05/kovasznay.py) | Kovasznay flow: primitive-variable and stream-function PINNs |
| 5.22 | [`chapter05/taylor_green.py`](../python_codes/chapter05/taylor_green.py) | The Taylor–Green vortex: a PINN with periodic input features |
| 5.23 | [`chapter05/poisson_highdim.py`](../python_codes/chapter05/poisson_highdim.py) | The Poisson equation in $d$ dimensions: PINN against the $(2d + 1)$-point scheme |
| 5.24 | [`chapter05/heat2d.py`](../python_codes/chapter05/heat2d.py) | The heat equation in two space dimensions: PINN against Crank–Nicolson |
| 5.25 | [`chapter05/nonlinear_poisson.py`](../python_codes/chapter05/nonlinear_poisson.py) | A quasilinear elliptic problem: hard-constraint PINN against finite differences with Picard iteration |
| 5.26 | [`chapter05/fisher_kpp.py`](../python_codes/chapter05/fisher_kpp.py) | Fisher's equation: PINN against an explicit finite-difference scheme |
| 5.27 | [`chapter05/seed_study.py`](../python_codes/chapter05/seed_study.py) | Seed sensitivity of two PINN results |
| 5.28 | [`chapter05/sampling_study.py`](../python_codes/chapter05/sampling_study.py) | Grid, random and Sobol collocation points: training loss against test residual |
| 5.29 | [`chapter05/burgers_adaptive.py`](../python_codes/chapter05/burgers_adaptive.py) | Residual-based adaptive sampling for the Burgers equation |
| 5.30 | [`chapter05/fourier_features.py`](../python_codes/chapter05/fourier_features.py) | Fourier features for the high-frequency Poisson problem |
| 5.31 | [`chapter05/heat_parametric.py`](../python_codes/chapter05/heat_parametric.py) | A parametric PINN for the heat equation and its use for parameter identification |
| 6.1 | [`chapter06/frac_lib.py`](../python_codes/chapter06/frac_lib.py) | Numerical tools for nonlocal differential equations |
| 6.2 | [`chapter06/l1_convergence.py`](../python_codes/chapter06/l1_convergence.py) | Convergence of L1 and fractional Adams schemes |
| 6.3 | [`chapter06/fode_pinn.py`](../python_codes/chapter06/fode_pinn.py) | L1 and Gauss–Jacobi PINNs for fractional relaxation |
| 6.4 | [`chapter06/fode_riccati.py`](../python_codes/chapter06/fode_riccati.py) | Three solvers for the fractional Riccati equation |
| 6.5 | [`chapter06/fode_inverse.py`](../python_codes/chapter06/fode_inverse.py) | Identifying the order of a fractional relaxation process from samples |
| 6.6 | [`chapter06/tfde.py`](../python_codes/chapter06/tfde.py) | The time-fractional diffusion equation: L1 finite differences on uniform and graded meshes and a Gauss–Jacobi PINN |
| 6.7 | [`chapter06/sfde.py`](../python_codes/chapter06/sfde.py) | A space-fractional boundary value problem: shifted Grünwald finite differences, a grid fPINN and a mesh-free Gauss–Jacobi PINN |
| 6.8 | [`chapter06/dde_lib.py`](../python_codes/chapter06/dde_lib.py) | The method of steps with RK4 and cubic Hermite interpolation |
| 6.9 | [`chapter06/dde_steps.py`](../python_codes/chapter06/dde_steps.py) | Solving a delay equation by the method of steps |
| 6.10 | [`chapter06/dde_hutchinson.py`](../python_codes/chapter06/dde_hutchinson.py) | Hutchinson's equation on $0\le t\le15$: RK4, a single PINN and a method-of-steps PINN |
| 6.11 | [`chapter06/dde_stability.py`](../python_codes/chapter06/dde_stability.py) | Characteristic roots of $y' = -by(t-1)$ by the Lambert $W$ function, compared with long-time RK4 solutions |
| 6.12 | [`chapter06/dde_inverse.py`](../python_codes/chapter06/dde_inverse.py) | Identifying the rate and the delay of Hutchinson's equation from data |
| 6.13 | [`chapter06/ide_volterra.py`](../python_codes/chapter06/ide_volterra.py) | A Volterra integro-differential equation: trapezoidal scheme, RK4 for the equivalent local system and a quadrature PINN |
| 6.14 | [`chapter06/ide_chain.py`](../python_codes/chapter06/ide_chain.py) | Kernel compression: a quadrature PINN against a PINN for the equivalent local system |
| 6.15 | [`chapter06/ide_fredholm.py`](../python_codes/chapter06/ide_fredholm.py) | A Fredholm integro-differential equation near and at an eigenvalue |
| 6.16 | [`chapter06/pantograph.py`](../python_codes/chapter06/pantograph.py) | The pantograph equation: exact series, RK4 with Hermite interpolation and a PINN |
| 6.17 | [`chapter06/state_dependent.py`](../python_codes/chapter06/state_dependent.py) | A state-dependent delay: RK4 and a PINN |
| 6.18 | [`chapter06/iterative.py`](../python_codes/chapter06/iterative.py) | Iterative differential equations: Picard iteration and PINNs |
| 6.19 | [`chapter06/nonlocal_accuracy.py`](../python_codes/chapter06/nonlocal_accuracy.py) | Accuracy and cost of four Caputo approximations |
| 6.20 | [`chapter06/soe.py`](../python_codes/chapter06/soe.py) | Sum-of-exponentials approximation of $t^{-\alpha}$ and a fast L1 scheme |
| 6.21 | [`chapter06/seed_study.py`](../python_codes/chapter06/seed_study.py) | Seed sensitivity of a fractional and a delay PINN |
| 7.1 | [`chapter07/pinn_lib.py`](../python_codes/chapter07/pinn_lib.py) | Shared tools for the Chapter 7 programs |
| 7.2 | [`chapter07/inv_ode.py`](../python_codes/chapter07/inv_ode.py) | Identifying damping and stiffness: PINN against least squares |
| 7.3 | [`chapter07/inv_identifiability.py`](../python_codes/chapter07/inv_identifiability.py) | Structural and practical non-identifiability |
| 7.4 | [`chapter07/inv_coeff.py`](../python_codes/chapter07/inv_coeff.py) | Recovering the coefficient $k(x)$: PINN against regularised output least squares |
| 7.5 | [`chapter07/adaptive_sampling.py`](../python_codes/chapter07/adaptive_sampling.py) | Uniform, random, RAR and RAD collocation points |
| 7.6 | [`chapter07/loss_balance.py`](../python_codes/chapter07/loss_balance.py) | Fixed weights, learning-rate annealing and hard constraints |
| 7.7 | [`chapter07/domain_decomp.py`](../python_codes/chapter07/domain_decomp.py) | Domain decomposition: single PINN, cPINN- and XPINN-type interface conditions |
| 7.8 | [`chapter07/domain_decomp_2d.py`](../python_codes/chapter07/domain_decomp_2d.py) | Domain decomposition for a Poisson problem on the unit square |
| 7.9 | [`chapter07/vpinn.py`](../python_codes/chapter07/vpinn.py) | Strong-form PINN, VPINN, hp-VPINN and the Legendre–Galerkin method |
| 7.10 | [`chapter07/gpinn.py`](../python_codes/chapter07/gpinn.py) | PINN against gPINN for three numbers of collocation points |
| 7.11 | [`chapter07/hybrid_fd_inverse.py`](../python_codes/chapter07/hybrid_fd_inverse.py) | Identifying diffusivity with a differentiable solver and a PINN |
| 7.12 | [`chapter07/hybrid_ude.py`](../python_codes/chapter07/hybrid_ude.py) | Grey-box and black-box models trained through an RK4 integrator |
| 7.13 | [`chapter07/hybrid_correction.py`](../python_codes/chapter07/hybrid_correction.py) | A learned correction of the explicit Euler method |
| 7.14 | [`chapter07/deeponet.py`](../python_codes/chapter07/deeponet.py) | A DeepONet for the antiderivative operator |
| 7.15 | [`chapter07/fno.py`](../python_codes/chapter07/fno.py) | A Fourier neural operator for the Burgers equation |
| 7.16 | [`chapter07/case_sir.py`](../python_codes/chapter07/case_sir.py) | Case study: SIR parameters from infection data |
| 7.17 | [`chapter07/case_beam.py`](../python_codes/chapter07/case_beam.py) | Case study: bending stiffness from deflection readings |
| 7.18 | [`chapter07/seed_study.py`](../python_codes/chapter07/seed_study.py) | Seed sensitivity of two Chapter 7 experiments |
