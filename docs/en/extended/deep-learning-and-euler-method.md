# Deep Learning and Euler's Method (Extended)

> Stage: **In Progress** (~6 pages) · Status: **WIP** · Last updated: 2026-11-30
> Language: [中文](../../扩展中途版/深度学习与欧拉折线法.md) · English

## 1. From Vector Fields to Sequence Prediction

Given a vector field $v(y,t)$ and a starting point $y_0$, the trajectory is determined by an ordinary differential equation (ODE):

$$
\frac{\mathrm{d}y}{\mathrm{d}t} = v(y,t),\qquad y(0)=y_0
$$

Finding "the endpoint after time $T$" usually has no closed form, so one integrates numerically. **Euler's method** is the simplest approach: slice time into steps of size $h$ and, at each step, move along a straight line in the direction of the current vector,

$$
y_{n+1} = y_n + h\, v(y_n, t_n)
$$

The local truncation error is $O(h^2)$; over a fixed horizon the global error is $O(h)$.

Move this to sequence prediction: at each step an autoregressive model maps the current context $s_t$ to the next state $s_{t+1}$,

$$
s_{t+1} = f_\theta(s_t)
$$

which is a **discrete dynamical system**. Euler's method extrapolates the next step by "current position + vector × step size"; an autoregressive model extrapolates the next token by "current representation + parameter map". Both are doing one thing: **taking one step along some field**.

## 2. The Model as a "Substitute" Vector Field

### 2.1 Continuous Lift of a Discrete Map

If a discrete map $f$ is viewed as unit-time evolution, one may ask whether there is a vector field $v$ whose flow $\Phi_v^t$ satisfies

$$
f = \Phi_v^{1}
$$

Under conditions such as "$f$ is a diffeomorphism close to the identity", such a $v$ exists (the classical flow-map result). Hence:

- the model parameters give a discrete map $f_\theta$;
- a continuous lift of $f_\theta$ is a vector field $v_\theta$ with $f_\theta = \Phi_{v_\theta}^1$;
- the learned $v_\theta$ need not equal the "true" vector field $v$; it only needs its flow to land on the target at the required times.

This borrows the intuition of a "covering lift": the discrete map is a section over the base space, and the continuous flow is its lift in the time direction. A rigorous covering-space treatment requires local homeomorphisms; here it is only an analogy, and we do not claim it holds in general.

### 2.2 The Substitute Field May Look Different

The key point: **the same endpoint does not imply the same field**. The same input–output pairs can be realized by infinitely many vector fields, whose intermediate trajectories may differ completely. Deep learning picks one that is **easy to learn and easy to integrate**:

- the true field may be complicated and steep, so a small Euler step already drifts;
- a substitute field can be trained to be "flat", so Euler's method reaches the endpoint in fewer steps;
- this is exactly what flow matching, consistency models, and shortcut models do: they do not require reproducing the true velocity field, only aligning the flow at the endpoint.

In one sentence: **deep learning is not recovering the original vector field; it is finding a better one to walk along.**

## 3. Error of Euler's Method and "Changing the Field"

Euler's error comes from two places:

1. **Truncation error**: replacing a curve with a straight line, $O(h^2)$ per step;
2. **Accumulation**: over $n$ autoregressive steps the per-step error is repeatedly amplified, giving $O(h)$ globally and potentially exponential growth.

There are two ways to fight it:

- **smaller steps**: finer discretization and more compute — trading compute for accuracy;
- **change the field or the coordinates**: make the field smoother and the coordinates closer to conserved quantities, so the same step size is more stable — trading structure for accuracy.

The second route is the subject of the kinematics example below.

## 4. Kinematics Example: Position First or Velocity First? The Key Is Whether Step 2 Reuses the New Value

Take the one-dimensional harmonic oscillator with Hamiltonian $H(q,p)=\tfrac{1}{2}(q^2+p^2)$ and equations

$$
\dot{q} = p,\qquad \dot{p} = -q
$$

### 4.1 Explicit Euler

Both updates use the old values:

$$
q_{n+1} = q_n + h p_n,\qquad p_{n+1} = p_n - h q_n
$$

The energy is multiplied by $1+h^2$ each step, becoming $(1+h^2)^n$ after $n$ steps — **energy grows monotonically**, and long-time simulation must diverge. This is exactly "trajectory deviation and effect accumulation".

### 4.2 Symplectic Euler: the Second Step Uses the New Value

If we update position first and then update velocity using the **new position**:

$$
q_{n+1} = q_n + h p_n,\qquad p_{n+1} = p_n - h q_{n+1}
$$

or update velocity first and then update position using the **new velocity**:

$$
p_{n+1} = p_n - h q_n,\qquad q_{n+1} = q_n + h p_{n+1}
$$

Both are **symplectic Euler**. They preserve the symplectic structure, so energy no longer drifts monotonically but oscillates within a bounded range around the true value; long-time simulation is stable.

| Update order | Value used in step 2 | Symplectic? | Long-time energy |
| --- | --- | --- | --- |
| Explicit Euler | old value | no | exponential growth |
| Symplectic Euler (position first) | new position | yes | bounded oscillation |
| Symplectic Euler (velocity first) | new velocity | yes | bounded oscillation |

The user's observation that "computing position change first vs velocity change first gives a larger trajectory gap" essentially lives here: **the difference is not which one is computed first, but whether the second step uses the freshly updated variable**. If it does, the scheme matches the Hamiltonian structure and accumulates no drift; if both steps use old values, it is explicit Euler, and errors add up. Hence "only one update order satisfies Hamiltonian mechanics" is not accurate: both symplectic Euler variants preserve structure; the genuinely non-structure-preserving scheme is explicit Euler, which uses old values in both steps.

### 4.3 Mapping Back to Deep Learning

- **Predicting absolutes vs increments**: predicting position vs velocity is a change of coordinates, which changes how smooth the "field" is and how stable integration becomes;
- **Residual connections**: $h_{l+1}=h_l+F(h_l)$ keeps the "position" explicitly and lets the increment only correct it;
- **Structure-preserving networks**: Hamiltonian neural networks, Lagrangian neural networks, and symplectic integrators bake conservation structure into the model and stabilize long-horizon rollouts;
- **Substitute fields**: instead of hard-learning the true velocity field, learn one that makes Euler steps fewer and trajectories straighter (flow matching, consistency models).

## 5. Concrete Implications for Sequence Models

1. **Errors accumulate**: autoregressive rollout is long-time integration; small per-step errors get amplified (exposure bias). Teacher forcing in training and self-generation at inference create a distribution shift — a mismatch between the field and the coordinates.
2. **Coordinate choice affects stability**: predicting deltas, residuals, or velocities is often more stable than predicting absolutes; this is the same origin as "the second step reuses the new value" in the symplectic scheme.
3. **Structure before capacity**: on long-horizon prediction, models that preserve symplectic/energy structure may be more stable than larger models that do not.
4. **Step count is compute**: Euler steps correspond to inference steps; a substitute field lets the same number of steps go farther (flow matching, consistency, shortcut).

## 6. Testable Predictions and Experiments

- **E1 toy ODE**: harmonic oscillator/pendulum; compare explicit Euler, symplectic Euler, and a learned substitute field after $10^3$–$10^5$ steps in energy error;
- **E2 coordinates**: the same model predicting position vs velocity (or absolute token vs delta); compare long-horizon rollout drift;
- **E3 structure**: a plain MLP vs a Hamiltonian/symplectic network with the same parameter count, on long-time stability;
- **E4 substitute field**: a flow-matching field differs pointwise from the true field but may have smaller endpoint error and need fewer steps;
- **E5 language models**: in long-context generation, compare the error-accumulation curves of "predict next token" vs "predict a representation increment".

## 7. Limitations

- **The discrete vocabulary is not a smooth manifold**: token space is discrete; the "vector field" is only an analogy, and ODE error bounds do not directly apply;
- **Lift conditions are strict**: not every discrete map is a time-1 flow; only diffeomorphisms close to the identity are guaranteed;
- **Learned fields may be discontinuous**: a neural field need not satisfy numerical stability conditions;
- **Error bounds do not transfer**: the $O(h)$ bound of Euler's method assumes smoothness that language models lack;
- **The price of symplectic structure**: structure-preserving networks have restricted expressivity and may sacrifice fitting ability.

## 8. Related Work

- Numerical integration and geometric numerical methods: Euler's method, symplectic integrators (Hairer et al., 2006; Leimkuhler & Reich, 2004);
- Continuous-depth models: Neural ODE (Chen et al., 2018), FFJORD (Grathwohl et al., 2018);
- Structure-preserving networks: Hamiltonian NN (Greydanus et al., 2019), Lagrangian NN (Cranmer et al., 2020);
- Substitute fields and few-step generation: Flow Matching (Lipman et al., 2023), Consistency Models (Song et al., 2023), Shortcut Models (Frans et al., 2024);
- Error accumulation in sequence prediction: scheduled sampling (Bengio et al., 2015), exposure bias.

## 9. Roadmap

| Version | Goal | Criterion |
| --- | --- | --- |
| v0.1 | Toy ODE comparison | reproduce explicit Euler's energy drift and symplectic Euler's bounded error |
| v0.2 | Coordinate comparison | predicting increments gives smaller rollout error than predicting absolutes |
| v0.3 | Structured networks | symplectic networks are more stable at equal parameter count |
| v0.4 | Substitute fields | the learned field has lower endpoint error than pointwise regression of the true field |
| v1.0 | Full report | toy + language-model experiments, ablations, reproducible |

## 10. TODO

- [ ] Choose toy ODEs and error metrics
- [ ] Implement the explicit/symplectic Euler comparison
- [ ] Design a "predict increment vs absolute" language-model experiment
- [ ] Compare symplectic networks with plain networks
- [ ] Assess the boundary of the analogy under a discrete vocabulary

## 11. Glossary

| Term | Meaning |
| --- | --- |
| Vector field | a map assigning a direction and speed to each state point |
| Flow | the map $\Phi_v^t$ obtained by moving along the field for time $t$ |
| Euler's method | a first-order method approximating the integral curve with straight segments |
| Symplectic scheme | a numerical integrator preserving the symplectic structure of phase space |
| Substitute field | another vector field with the same endpoints but different pointwise values |
| Lift | a representation of a discrete map as a continuous flow |

## 12. References

1. Hairer, E., Lubich, C., & Wanner, G. (2006). *Geometric Numerical Integration: Structure-Preserving Algorithms for Ordinary Differential Equations*. Springer.
2. Leimkuhler, B., & Reich, S. (2004). *Simulating Hamiltonian Dynamics*. Cambridge University Press.
3. Chen, R. T. Q., Rubanova, Y., Bettencourt, J., & Duvenaud, D. (2018). Neural Ordinary Differential Equations. *NeurIPS 2018*.
4. Grathwohl, W., Chen, R. T. Q., Bettencourt, J., Sutskever, I., & Duvenaud, D. (2018). FFJORD: Free-form Continuous Dynamics for Scalable Reversible Generative Models. *ICLR 2019*.
5. Greydanus, S., Dzamba, M., & Yosinski, J. (2019). Hamiltonian Neural Networks. *NeurIPS 2019*.
6. Cranmer, M., Greydanus, S., Hoyer, S., Battaglia, P., Spergel, D., & Ho, S. (2020). Lagrangian Neural Networks. arXiv:2003.04630.
7. Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2023). Flow Matching for Generative Modeling. *ICLR 2023*.
8. Song, Y., Dhariwal, P., Chen, M., & Sutskever, I. (2023). Consistency Models. *ICML 2023*.
9. Frans, K., Hafner, D., Levine, S., & Abbeel, P. (2024). One Step Diffusion via Shortcut Models. arXiv:2410.12557.
10. Bengio, S., Vinyals, O., Jaitly, N., & Shazeer, N. (2015). Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks. *NeurIPS 2015*.

## 13. Changelog

| Date | Change |
| --- | --- |
| 2026-11-30 | First draft: the analogy from vector fields/Euler's method to autoregressive sequence prediction, substitute fields, the kinematics example, and the experiment plan |
| 2026-11-30 | Review: clarified that both symplectic Euler variants preserve structure and "only one satisfies Hamiltonian mechanics" is inaccurate; 5.2 now says "step 2 reuses the new value" |
