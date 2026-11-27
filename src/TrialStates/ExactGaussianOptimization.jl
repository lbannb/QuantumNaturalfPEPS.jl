#=
    ExactGaussianOptimization.jl — exact (noise-free) variational optimisation of a fermionic Gaussian
    state parametrised directly by its covariance matrix, on the SO(2N) orbit of a reference state.

    Conventions (those of `get_Γ_from_H_BdG`, i.e. of the state whose amplitudes GaussianState gives):
        Majorana qq-ordering, c_j = (γ_{2j-1} - iγ_{2j})/2, γ² = 1,
        ⟨γ_a γ_b⟩ = δ_ab - 2i Γ_ab,   vacuum Γ_{2j-1,2j} = +1/2,   n_j = 1/2 - Γ_{2j-1,2j}.
    (Checked by brute force against GaussianState amplitudes for complex T, D. The convention
    c = (γ₁ + iγ₂)/2, ⟨γγ⟩ = δ + 2iΓ gives the complex-conjugate correlators, i.e. the
    time-reversed state; both agree for real states such as those of real η.)
    Internally we use W = 2Γ (real antisymmetric, pure ⇔ W² = -1, parity = sign Pf(W), even ⇔ +1,
    the convention of `getParity(Γ) = sign Pf(2Γ)`).

    State: W = U J Uᵀ with U ∈ SO(2N) and J = ⊕_j [0 s_j; -s_j 0] (s_j = +1: vacuum, even; s_N = -1:
    one fermion, odd). SO(2N) preserves Pf, so the parity is fixed by the reference J.

    Hamiltonian (`GaussianEnergyHamiltonian`):
        H = Σ_ij T_ij c_i† c_j + ½ Σ_ij (D_ij c_i† c_j† + h.c.) + Σ_k V_k n_{a_k} n_{b_k} + const
    i.e. the normal-ordered form of ½ Ψ† [T D; D† -Tᵀ] Ψ + ½ Tr T (Ψ = (c; c†), qp-ordered) plus
    density-density terms (a_k ≠ b_k).

    Energy (Wick), with C_ij = ⟨c_i† c_j⟩, F_ij = ⟨c_i c_j⟩, n_a = C_aa:
        E = Σ_ij T_ij C_ij + Re Σ_ij conj(D_ij) F_ji + Σ_k V_k (n_a n_b - |C_ab|² + |F_ab|²) + const
    and C, F are linear in W:
        C = (2I - iW₁₁ - W₁₂ + W₂₁ - iW₂₂)/4,   F = (-iW₁₁ - W₁₂ - W₂₁ + iW₂₂)/4,
    W_xy = W[x:2:end, y:2:end] (x, y ∈ {1 = γ_{2j-1}, 2 = γ_{2j}}).

    Gradient: G = ∂E/∂W (antisymmetric part, so dE = Σ_ab G_ab dW_ab for antisymmetric dW). In the
    Γ convention the HFB matrix is h = ∂E/∂Γ = 2G (exactly NN + on-site for an NN Hamiltonian).
    Rotation W(τ) = e^{τX} W e^{-τX}, X ∈ so(2N): dE/dτ = ⟨[W, G], X⟩_F, so the Riemannian gradient
    (Frobenius metric on so(2N)) is [W, G] and steepest descent is X = [G, W] = [h, Γ], with
    dE/dτ = -‖[h, Γ]‖_F². [h, Γ] anticommutes with W (horizontal). Optimisation: L-BFGS in the body
    frame (κ = Uᵀ X U, gradient g = Uᵀ [W, G] U = [J, Uᵀ G U]), step U ← U exp(α κ), Armijo
    backtracking that requires E to decrease strictly.

    fix3 (2026-11-17, third review): the floor test no longer certifies a stationary point without
    looking at the curvature (D1: randomised Lanczos probe of the manifold Hessian, also at s = 0);
    its round-off estimate δE is eps × the magnitude of the summed terms instead of eps·|E| (D2);
    directions of round-off-level curvature are tested on the true energy and, if flat, deflated
    instead of failing the test (D3); a detected saddle is escaped by a step along the escape
    direction instead of ending the run (D4); Γ0 of the wrong size gives a clear error (S3). Same
    certificate code as option A. Details at `rounding_floor_test` and `optimize_gaussian_state`.

    fix4 (2026-11-17, fourth review): the floor test's curvature probe re-projects every Lanczos vector
    onto the horizontal space (D2: round-off had drifted into the gauge space, giving λ_min ≈ ±1e-10 at
    true minima) and runs until its lowest Ritz pair has converged instead of a fixed 80 steps; an
    unconverged probe certifies nothing (D1: exactly stationary saddles with λ_min = -1e-5, -1e-6 had
    been certified). Details at `rounding_floor_test`.

    fix5 (2026-11-18, fifth review): `parity_W` takes the Pfaffian of the antisymmetrised (W - Wᵀ)/2, so a
    state that passes the tolerance check of `check_gaussian_W` but is antisymmetric only to round-off no
    longer throws (D2); every trial frame of the optimiser gets a Newton–Schulz re-orthogonalisation
    before its energy is evaluated, so the state stays pure to round-off and E cannot drift below the
    minimum through accumulated impurity (D3). Details at `parity_W` and `_reorthogonalize_frame`.

    fix6 (2026-11-18, after the fifth review; option B only, option A was dropped): the floor test's scales
    were fixed. The curvature probe stops when the residual of its lowest Ritz pair is small relative to the
    Ritz value θ itself (and to the flat band), not only to the Hessian scale: a cluster of tiny curvatures of
    both signs had stopped it at an unresolved mean θ > 0 and saddles 2e3–6e6·δE above the minimum were
    certified (review5 D1); the probe now reports :positive / :flat / :negative / :unresolved, and only the
    first two certify. The flat band is tied to δE (2·floor_factor·δE, curvature that cannot lower E
    resolvably over the probed steps) instead of 1e-6·λmax. δE covers the measured evaluation noise (model-
    subtracted rotations by 1e-8; at L = 12 the old estimate was 2–6× below it and a label flipped with the
    round-off). Every converged exit returns its floor test (`:converged` dropped it), the opt-in
    `floor_gtol` rule has its own non-converged label `:floor_gtol`, `probe_steps`/`cg_maxiter` are optimiser
    keywords, the CG cap scales with the dimension and a capped CG is reported. Details at
    `rounding_floor_test`, `_lanczos_lowest`, `_floor_core` and `optimize_gaussian_state`.

    fix7 (2026-11-18, after the sixth review; option B): the floor test got a mean-field consistency test (A1: the true energy
    along the geodesic to the ground state of the point's own HFB matrix h in its parity sector; a resolvable decrease is an escape,
    source :mean_field; review6 had a saddle of 60 sub-band flipped modes certified 30× resolvable above the minimum), and its
    headline guarantee is stated per direction within |τ| ≤ 1; the probe reports :flat when its whole Ritz spectrum lies inside
    the flat band, and a round-off remnant after deflation no longer stops CG as "not converged" (A2); a soft direction whose
    second-order model decrement is not realised by the true energy is deflated after true-energy probes (the line |τ| ≤ 1 and
    a two-step valley path; a resolvable decrease there is an escape, source :soft) instead of refusing a near-flat minimum (A3); a Newton fallback step must lower E by more than floor_factor·δE (A4); keyword
    validation for check_every, max_step and random_gaussian_covariance(parity) (A5); the probe docs say consistently that a probe
    hitting its step cap certifies only if its explicit residual resolves θ (A6); the constant of H no longer enters δE or any
    energy comparison (A7). Details at `rounding_floor_test`, `_mean_field_consistency`, `_floor_core`, `_probe_tol` and
    `optimize_gaussian_state`.

    fix8 (2026-11-18, after the seventh review; option B): the mean-field target flips, when the parity must change, the mode of
    lowest one-body cost among ALL modes (resolved and unresolved; fix7 took the lowest resolved level and certified states up to
    2.4× resolvable above the sector minimum, D1); with unresolved levels a second target classifies every level by its
    computed sign (flips of modes below 8·eps·max λ are seen down to the eigensolver's accuracy; the remaining limit is stated
    with its scaling, count × level, D3); floor_factor must be finite and > 0 and an escape must have dE > 0 and τ ≠ 0 (D2); the
    soft-escape text says what the optimiser actually does (D4); near-π angles of the mean-field geodesic are taken from the sine
    (endpoint error up to 8.8e-5 → ≤ 5.3e-15, D5); after a soft deflation the steepest-descent decrement is a true-energy probe, not the model
    (which contained the deflated direction); the docs state the low bias of the reported E and what the odd-parity optimum is.

    fix9 (2026-11-18, after the eighth review; option B): the mean-field targets are built with the small levels of h (at or
    below 64·eps·max λ, where the ± eigenvectors of a level are not reliably conjugate pairs) as one real block, so they are
    pure and of the requested parity by construction, and each is checked and dropped if not (D1: fix8 built impure targets
    of arbitrary parity when h had numerically exact zero levels); the angles of the mean-field geodesic above 2π/3 come from
    the sine (endpoint error just outside the fix8 sine block, deficit π - φ ≈ 1e-2: up to 2.3e-11, now ≤ 1.7e-14 in the
    same tests; it had kept the path's end up to 0.7 resolvable away from the signed target; the exact-flip block,
    sin δ < 1e-8, keeps its fix8 error ≤ 1e-8); the low bias of E is traced to the sequential summation of the bond terms (D2, docs; evaluator unchanged); the
    measured statement on flips of tiny levels says what was measured (D3); c1 is validated, 0 < c1 < 1/2; the BLAS
    dependence of the iteration count and the degenerate zero-flux limit are documented. Nothing changes where h has no
    level ≤ 64·eps·max λ and no angle > 2π/3, which includes every t-V optimum (bit-identical reruns).

    fix10 (2026-11-18, after the ninth review; option B): the energy evaluator sums the one-body and the interaction terms in
    separate compensated (Neumaier) accumulators (D1; up to fix9 the bond terms were added one by one to E, which rounded
    each to ulp(E): a systematic low bias of ≈ -0.9 δE at the t-V optima and, in degenerate models with tiny U, errors up to
    -5.8 δE frozen under the τ = 1e-8 noise rotations, so δE did not contain them and spurious escapes were taken). Now
    |E64 - E_BigFloat| ≤ 0.26·eps·E_scale (≤ 0.19 at L = 12) at all 83 saved t-V optima and their τ = 1e-4 neighbours
    (std 0.1·eps·E_scale, mean ~0); δE is set by eps·E_scale (4–7× smaller at L = 6–12) and the floor test also measures the noise at a
    decorrelating step τ = 1e-4 (`dE_round_noise_wide`, `dE_round_offset`), which sees a frozen component (checked with the
    fix9 evaluator). Bit-identity with fix9 is given up: E and δE change everywhere and most iteration counts change (by ≤ 7;
    the labels of the 83 reference runs do not). The geodesic generator cuts between its cosine and sine route in the widest gap of the cosines in
    [-0.9, -0.1] instead of at -0.5, so it no longer splits clusters of equal angles (D2; endpoint error 0.31 → 7e-15); the
    kept target's sub-block is extended only across gaps ≤ its pairing tolerance, not ≤ tolz (D3; ladder excess 9.9e-14 →
    3.6e-15); a point with a mean-field target dropped by its purity/parity check is not certified (S1).
=#

using SkewLinearAlgebra: pfaffian

"""
    GaussianEnergyHamiltonian(T, D, bonds, constant)

Quadratic (hopping `T`, N×N Hermitian; pairing `D`, N×N antisymmetric, as in `[T D; D† -Tᵀ]`)
plus density-density terms `bonds = [(a, b, V_ab), ...]` (a ≠ b) plus a constant:
`H = Σ T_ij c_i†c_j + ½Σ (D_ij c_i†c_j† + h.c.) + Σ V_ab n_a n_b + constant`.
"""
struct GaussianEnergyHamiltonian
    T::Matrix{ComplexF64}
    D::Matrix{ComplexF64}
    bonds::Vector{Tuple{Int,Int,Float64}}
    constant::Float64
    function GaussianEnergyHamiltonian(T::AbstractMatrix, D::AbstractMatrix,
                                       bonds::AbstractVector, constant::Real = 0.0)
        N = size(T, 1)
        size(T) == (N, N) && size(D) == (N, N) || throw(DimensionMismatch("T and D must be N×N"))
        norm(T - T', Inf) <= 1e-12 * max(1, norm(T, Inf)) || throw(ArgumentError("T is not Hermitian"))
        norm(D + transpose(D), Inf) <= 1e-12 * max(1, norm(D, Inf)) || throw(ArgumentError("D is not antisymmetric"))
        bs = Tuple{Int,Int,Float64}[(Int(a), Int(b), Float64(V)) for (a, b, V) in bonds]
        all(((a, b, _),) -> a != b && 1 <= a <= N && 1 <= b <= N, bs) || throw(ArgumentError("bad bond"))
        return new(Matrix{ComplexF64}(T), Matrix{ComplexF64}(D), bs, Float64(constant))
    end
end


"""
    quadratic_gaussian_hamiltonian(H_BdG; rtol=1e-10)

Purely quadratic `GaussianEnergyHamiltonian` of the qp-ordered BdG matrix `H_BdG = [T D; D† -Tᵀ]`,
i.e. `Σ T c†c + ½Σ(D c†c† + h.c.)`, whose ground-state energy is `Σ_{ε<0} ε/2 + Tr(T)/2`.
Only the T and D blocks are read, so the BdG structure is checked first (to `rtol·max(1, max|H|)`):
square of even size, Hermitian, lower-right block = -Tᵀ, D antisymmetric (lower-left = D† then
follows from Hermiticity). Anything else throws an `ArgumentError` (fix2: a general Hermitian matrix
used to be misread silently; option A accepts general Hermitian input, B does not).
"""
function quadratic_gaussian_hamiltonian(H_BdG::AbstractMatrix; rtol::Real = 1e-10)
    n = size(H_BdG, 1)
    (size(H_BdG, 2) == n && iseven(n)) || throw(DimensionMismatch("H_BdG must be 2N×2N, got $(size(H_BdG))"))
    N = n ÷ 2
    H = Matrix(H_BdG)
    tol = rtol * max(1.0, maximum(abs, H; init = 0.0))
    T = H[1:N, 1:N]
    D = H[1:N, N+1:2N]
    herr = maximum(abs, H - H'; init = 0.0)
    herr <= tol || throw(ArgumentError("H_BdG is not Hermitian (max |H - H'| = $herr)"))
    berr = maximum(abs, H[N+1:2N, N+1:2N] + transpose(T); init = 0.0)
    berr <= tol || throw(ArgumentError("H_BdG is not a BdG matrix [T D; D† -Tᵀ]: max |H₂₂ + Tᵀ| = $berr"))
    derr = maximum(abs, D + transpose(D); init = 0.0)
    derr <= tol || throw(ArgumentError("H_BdG is not a BdG matrix [T D; D† -Tᵀ]: D is not antisymmetric (max |D + Dᵀ| = $derr)"))
    return GaussianEnergyHamiltonian((T + T') / 2, (D - transpose(D)) / 2, Tuple{Int,Int,Float64}[], 0.0)
end

"Open Lx×Ly NN bonds `(a, b, σ)` of `hamiltonian_hubbard_pi_flux_hopping` (column-major s = i + (j-1)Lx)."
function pi_flux_hopping_bonds(Lx::Int, Ly::Int)
    s(i, j) = i + (j - 1) * Lx
    bonds = Tuple{Int,Int,Float64}[]
    for i in 1:Lx, j in 1:Ly
        j < Ly && push!(bonds, (s(i, j), s(i, j + 1), Float64((-1)^i)))  # y bond, σ = (-1)^i
        i < Lx && push!(bonds, (s(i, j), s(i + 1, j), 1.0))               # x bond, σ = 1
    end
    return bonds
end

"""
    hubbard_pi_flux_gaussian_hamiltonian(t, U, Lx, Ly)

`GaussianEnergyHamiltonian` of `hamiltonian_hubbard_pi_flux_hopping(t, U, Lx, Ly)`: per NN bond
`-tσ(c_a†c_b + h.c.) + U n_a n_b - U/2 (n_a + n_b)`, σ = 1 on x bonds, (-1)^i on y bonds.
"""
function hubbard_pi_flux_gaussian_hamiltonian(t::Real, U::Real, Lx::Int, Ly::Int)
    N = Lx * Ly
    T = zeros(ComplexF64, N, N)
    bonds = Tuple{Int,Int,Float64}[]
    for (a, b, σ) in pi_flux_hopping_bonds(Lx, Ly)
        T[a, b] += -t * σ
        T[b, a] += -t * σ
        T[a, a] += -U / 2
        T[b, b] += -U / 2
        push!(bonds, (a, b, Float64(U)))
    end
    return GaussianEnergyHamiltonian(T, zeros(ComplexF64, N, N), bonds, 0.0)
end

# ------------------------------------------------------------------------------------------------
# correlators, energy, gradient (W = 2Γ)
# ------------------------------------------------------------------------------------------------

"`C_ij = ⟨c_i†c_j⟩`, `F_ij = ⟨c_i c_j⟩` of the state with `W = 2Γ`."
function majorana_correlators(W::AbstractMatrix{<:Real})
    W11 = W[1:2:end, 1:2:end]; W12 = W[1:2:end, 2:2:end]
    W21 = W[2:2:end, 1:2:end]; W22 = W[2:2:end, 2:2:end]
    N = size(W11, 1)
    C = (Matrix(2.0I, N, N) .- im .* W11 .- W12 .+ W21 .- im .* W22) ./ 4
    F = (.-im .* W11 .- W12 .- W21 .+ im .* W22) ./ 4
    return Matrix{ComplexF64}(C), Matrix{ComplexF64}(F)
end

# fix10 (D1): compensated (Neumaier) summation. One step adds x to the running sum s and keeps the rounding error of that
# addition, exactly, in the compensation c (TwoSum); the sum is s + c at the end.
@inline function _neumaier_add(s::Float64, c::Float64, x::Float64)
    t = s + x
    c += abs(s) >= abs(x) ? (s - t) + x : (x - t) + s
    return t, c
end

# E from correlators; also the coefficients X_C, X_F of E's linearisation dE = Re Σ X_C dC + Re Σ X_F dF.
# fix10 (D1): the one-body part Σ Re(T_ij C_ij) + Re(conj(D_ij) F_ji) and the interaction part Σ V(n_a n_b - |C_ab|² + |F_ab|²)
# are summed in separate compensated (Neumaier) accumulators and added (with the constant) only at the end, so the
# result carries one final rounding, ≤ ½ulp(E), plus the rounding of the individual terms (a few eps·|term| each), instead
# of one rounding to ulp(partial sum) per term. Up to fix9 the bond terms were added one by one to E (`E += V*(…)`): with
# U = 1e-8 each ~1e-9 term was rounded to ulp(E) = 3.55e-15 (E ≈ -26.4), an error of up to -5.8 δE that is frozen under the
# τ = 1e-8 rotations of δE_noise and decorrelates only at τ ≳ 1e-4, where the probes and the mean-field path compare
# (review9/t1_offset, t3_diff, t6_Uscan, t7b_step: an escape lowered the Float64 E by 6 δE while the exact E rose by
# 0.29 δE); at the π-flux U = 1 optima it was the uniform ≈ -1 δE low bias of fix9 (D2), review8/t6b.
function _energy_and_coefficients(H::GaussianEnergyHamiltonian, C, F; coefficients::Bool = true)
    N = size(C, 1)
    sq = 0.0; cq = 0.0                           # one-body part
    @inbounds for j in 1:N, i in 1:N
        t = H.T[i, j]
        t == 0 || ((sq, cq) = _neumaier_add(sq, cq, real(t) * real(C[i, j]) - imag(t) * imag(C[i, j])))
        d = H.D[i, j]
        d == 0 || ((sq, cq) = _neumaier_add(sq, cq, real(d) * real(F[j, i]) + imag(d) * imag(F[j, i])))
    end
    sb = 0.0; cb = 0.0                           # interaction part
    XC = coefficients ? copy(H.T) : nothing
    XF = coefficients ? Matrix{ComplexF64}(H.D') : nothing
    @inbounds for (a, b, V) in H.bonds
        na = real(C[a, a]); nb = real(C[b, b])
        (sb, cb) = _neumaier_add(sb, cb, V * (na * nb - abs2(C[a, b]) + abs2(F[a, b])))
        if coefficients
            XC[a, a] += V * nb
            XC[b, b] += V * na
            XC[a, b] += -2V * conj(C[a, b])
            XF[a, b] += 2V * conj(F[a, b])
        end
    end
    s, c = _neumaier_add(0.0, 0.0, Float64(H.constant))
    s, c = _neumaier_add(s, c, sq); s, c = _neumaier_add(s, c, sb)
    s, c = _neumaier_add(s, c, cq); s, c = _neumaier_add(s, c, cb)
    return s + c, XC, XF
end

"Exact energy ⟨H⟩ of the Gaussian state with `W = 2Γ`."
gaussian_energy_W(H::GaussianEnergyHamiltonian, W::AbstractMatrix{<:Real}) =
    first(_energy_and_coefficients(H, majorana_correlators(W)...; coefficients = false))

"""
    gaussian_energy_and_gradient_W(H, W) -> (E, G)

Energy and `G = ∂E/∂W` (antisymmetric) for `W = 2Γ`.
"""
function gaussian_energy_and_gradient_W(H::GaussianEnergyHamiltonian, W::AbstractMatrix{<:Real})
    C, F = majorana_correlators(W)
    E, XC, XF = _energy_and_coefficients(H, C, F)
    N = size(C, 1)
    G = zeros(2N, 2N)
    S = XC .+ XF; Dm = XC .- XF
    G[1:2:end, 1:2:end] .= real.(.-im .* S) ./ 4
    G[1:2:end, 2:2:end] .= real.(.-S) ./ 4
    G[2:2:end, 1:2:end] .= real.(Dm) ./ 4
    G[2:2:end, 2:2:end] .= real.(.-im .* Dm) ./ 4
    return E, (G .- transpose(G)) ./ 2
end

"""
    exact_gaussian_energy(H, Γ)

Exact energy of the Gaussian state with covariance matrix `Γ` (QNfP convention, `Γ² = -1/4`).
`H` is a `GaussianEnergyHamiltonian` or a qp-ordered BdG matrix (purely quadratic Hamiltonian).
"""
exact_gaussian_energy(H::GaussianEnergyHamiltonian, Γ::AbstractMatrix) = gaussian_energy_W(H, 2 .* _real_covariance(Γ))
exact_gaussian_energy(H_BdG::AbstractMatrix, Γ::AbstractMatrix) =
    exact_gaussian_energy(quadratic_gaussian_hamiltonian(H_BdG), Γ)

"""
    hfb_matrix(H, Γ) -> h

Hartree-Fock-Bogoliubov matrix `h = ∂E/∂Γ` (real antisymmetric, Majorana qq basis); linear in Γ.
"""
hfb_matrix(H::GaussianEnergyHamiltonian, Γ::AbstractMatrix) =
    2 .* last(gaussian_energy_and_gradient_W(H, 2 .* _real_covariance(Γ)))

"""
    riemannian_gradient(H, Γ) -> [h, Γ]

Steepest-descent generator: for `Γ(τ) = e^{τX} Γ e^{-τX}`, `dE/dτ = -⟨[h,Γ], X⟩_F`.
"""
function riemannian_gradient(H::GaussianEnergyHamiltonian, Γ::AbstractMatrix)
    Γr = _real_covariance(Γ)
    h = hfb_matrix(H, Γr)
    return h * Γr - Γr * h
end

function _real_covariance(Γ::AbstractMatrix)
    if eltype(Γ) <: Complex
        maximum(abs, imag.(Γ); init = 0.0) <= 1e-10 || error("covariance matrix has an imaginary part $(maximum(abs, imag.(Γ)))")
        return Matrix{Float64}(real.(Γ))
    end
    return Matrix{Float64}(Γ)
end

# ------------------------------------------------------------------------------------------------
# state checks, reference states, frames
# ------------------------------------------------------------------------------------------------

"Signs s_j of the reference J = ⊕[0 s_j; -s_j 0]: all +1 (vacuum) for parity 0, s_N = -1 for parity 1."
reference_signs(N::Int, parity::Int) = (s = ones(N); parity == 1 && (s[N] = -1.0); s)

function reference_W(s::AbstractVector)
    N = length(s)
    J = zeros(2N, 2N)
    for j in 1:N
        J[2j-1, 2j] = s[j]; J[2j, 2j-1] = -s[j]
    end
    return J
end

# U*J for J = reference_W(s), by column operations
function _times_J(U::AbstractMatrix, s::AbstractVector)
    UJ = similar(U)
    @inbounds for j in eachindex(s)
        @views UJ[:, 2j-1] .= -s[j] .* U[:, 2j]
        @views UJ[:, 2j] .= s[j] .* U[:, 2j-1]
    end
    return UJ
end

"`W = U J Uᵀ`, exactly antisymmetrised."
function covariance_from_frame(U::AbstractMatrix, s::AbstractVector)
    W = _times_J(U, s) * transpose(U)
    return (W .- transpose(W)) ./ 2
end

"""
    parity_W(W)

Parity of `W = 2Γ` from the sign of its Pfaffian (0 even, 1 odd), as `getParity`. The Pfaffian is taken
of the antisymmetrised matrix (W - Wᵀ)/2 (fix5, D2: `pfaffian` requires exact skew-symmetry, so a valid
state such as Γ0 = OΓOᵀ, antisymmetric to 8e-17, made `check_gaussian_state` and `optimize_gaussian_state`
throw although it passes the tolerance check of `check_gaussian_W`; for an exactly antisymmetric W the
result is unchanged). Callers check the antisymmetry error first (`check_gaussian_W`).
"""
function parity_W(W::AbstractMatrix)
    Wf = Matrix{Float64}(W)
    return real(pfaffian((Wf .- transpose(Wf)) ./ 2)) > 0 ? 0 : 1
end

"""
    check_gaussian_W(W; parity, tol=1e-10) -> (skew, purity)

Asserts `W = 2Γ` is antisymmetric, pure (`W² = -1`, max-entry error ≤ `tol`) and, if `parity`
is given, has that parity (sign of its Pfaffian). Returns the two errors.
"""
function check_gaussian_W(W::AbstractMatrix; parity::Union{Nothing,Int} = nothing, tol::Real = 1e-10)
    skew = maximum(abs, W .+ transpose(W))
    pur = maximum(abs, W * W + I)
    skew <= tol || error("covariance not antisymmetric: max|W + Wᵀ| = $skew")
    pur <= tol || error("covariance not pure: max|W² + 1| = $pur")
    if parity !== nothing
        p = parity_W(W)
        p == parity || error("covariance has parity $p, expected $parity")
    end
    return skew, pur
end

"""
    check_gaussian_state(Γ; parity=0, tol=1e-10)

Same check in the QNfP Γ convention (`(2Γ)² = -1`, even parity ⇔ Pf(2Γ) > 0); also rejects a
non-negligible imaginary part. Use it on every Γ obtained from `get_Γ_from_H_BdG` (SVD fallback).
"""
check_gaussian_state(Γ::AbstractMatrix; parity::Union{Nothing,Int} = 0, tol::Real = 1e-10) =
    check_gaussian_W(2 .* _real_covariance(Γ); parity, tol)

"Haar-random element of SO(n)."
function random_SO(n::Int; rng::AbstractRNG = Random.default_rng())
    Q, R = qr(randn(rng, n, n))
    Q = Matrix(Q) * Diagonal(sign.(diag(R)))
    det(Q) < 0 && (Q[:, 1] .*= -1)
    return Q
end

"""
    random_gaussian_covariance(N; parity=0, rng) -> Γ

Γ of a random pure Gaussian state of fixed parity: Haar-random O ∈ SO(2N) applied to the reference
state (vacuum for parity 0), `Γ = O Γ_ref Oᵀ`. `parity` must be 0 or 1 (fix7, A5: any other value used to give
an even state silently; now an `ArgumentError`).
"""
function random_gaussian_covariance(N::Int; parity::Int = 0, rng::AbstractRNG = Random.default_rng())
    parity in (0, 1) || throw(ArgumentError("parity must be 0 (even) or 1 (odd), got $parity"))
    U = random_SO(2N; rng)
    return covariance_from_frame(U, reference_signs(N, parity)) ./ 2
end

"""
    covariance_frame(W) -> (U, s)

Orthogonal `U` (det +1) and reference signs `s` with `W ≈ U J(s) Uᵀ`, from the eigenvectors of the
Hermitian matrix iW (eigenvalue +1 ↔ w = (x - iy)/√2, W x = -y, W y = x).
"""
function covariance_frame(W::AbstractMatrix{<:Real})
    n = size(W, 1); N = n ÷ 2
    F = eigen(Hermitian(im .* (W .- transpose(W)) ./ 2))
    maximum(abs, abs.(F.values) .- 1) <= 1e-8 || error("covariance not pure (eigenvalues of iW not ±1)")
    w = F.vectors[:, N+1:2N]                # eigenvalue +1
    U = zeros(n, n)
    for k in 1:N
        U[:, 2k-1] .= sqrt(2) .* real.(w[:, k])
        U[:, 2k] .= -sqrt(2) .* imag.(w[:, k])
    end
    U = _polar_orthogonalize(U)
    s = ones(N)
    if det(U) < 0                           # odd state: flip the last pair
        U[:, [2N-1, 2N]] .= U[:, [2N, 2N-1]]
        s[N] = -1.0
    end
    return U, s
end

# Newton-Schulz iteration towards the orthogonal polar factor (U close to orthogonal)
function _polar_orthogonalize(U::AbstractMatrix; maxit::Int = 20)
    for _ in 1:maxit
        E = transpose(U) * U - I
        maximum(abs, E) < 1e-15 && break
        U = U * (I - E ./ 2 + (3 / 8) .* (E * E))
    end
    return U
end

# fix5 (D3): re-orthogonalisation of every trial frame of the optimiser (L-BFGS line search, escape and
# Newton steps) before its state W = UJUᵀ and energy are evaluated: one Newton–Schulz step (error
# e = max|UᵀU - I| → O(e³) + round-off), more (at most 3) only if e > 1e-5. Before fix5 the frame was
# re-orthogonalised only after acceptance and only when max|UᵀU - I| > 1e-13; the frame drifted by
# ~1e-16 per step without ever reaching that trigger (review5/t3c: 693 iterations, purity max|W² + 1|
# rising monotonically to 1.2e-13), and the line search, which accepts only E_new < E, selected the
# impure drift that lowers E: the returned state had n_i = -3e-14 and E 1.8e-13 = 73 δE below the exact
# minimum (4.7e-15 above it after re-purification). One step per trial keeps max|UᵀU - I| at its
# round-off floor (≤ ~2e-15 for 2N ≤ 288, fix5/logs/ns_floor.log) and costs three n×n products, less
# than one energy-and-gradient evaluation. The accepted frame is the evaluated trial frame, so the
# stored E is the E the line search accepted. (`_polar_orthogonalize`, which iterates to < 1e-15, is not
# used here: for 2N ≥ 128 that is at or below the round-off floor and it would run to `maxit`.)
function _reorthogonalize_frame(U::AbstractMatrix)
    for _ in 1:3
        E = transpose(U) * U - I
        e = maximum(abs, E)
        U = U * (I - E ./ 2 + (3 / 8) .* (E * E))
        e <= 1e-5 && break
    end
    return U
end

# ------------------------------------------------------------------------------------------------
# optimiser
# ------------------------------------------------------------------------------------------------

frob(A, B) = sum(A .* B)

"""
    optimize_gaussian_state(H, Γ0; gtol=1e-9, maxiter=20_000, memory=20, max_step=1.0,
                            check_every=1, floor_factor=4.0, floor_gtol=nothing, newton_fallback=true,
                            probe_steps=1000, cg_maxiter=nothing, verbose=0, callback=nothing) -> NamedTuple

Minimises the exact energy over the SO(2N) orbit of `Γ0` (fixed parity = parity of Γ0) with
L-BFGS in the body frame, steps `U ← U exp(ακ)` (κ ∈ so(2N)), and Armijo backtracking that only
accepts strictly lower energies. Checks antisymmetry, purity and parity every `check_every`
iterations (error on violation); every trial frame is re-orthogonalised before it is evaluated (fix5,
D3: `_reorthogonalize_frame`), so the iterates and the returned Γ are pure to round-off. Γ0 needs to be
antisymmetric and pure only to 1e-8: the run starts from the exactly antisymmetric, re-purified state
U J Uᵀ of its frame (`covariance_frame`), with the parity of Γ0 (fix5, D2). Γ0 must be 2N×2N for the N
modes of H (fix3: a clear `DimensionMismatch`). `floor_factor`, `probe_steps` and `cg_maxiter` (fix6,
5b: forwarded) are passed to every floor test of the run (`rounding_floor_test`). fix7 (A5): `check_every ≥ 1` and
`max_step > 0` are required (`ArgumentError`; check_every = 0 threw a DivideError, max_step ≤ 0 froze L-BFGS at α ≤ 0 and
only escape steps moved the state). fix8 (D2): `floor_factor` must be finite and > 0 (`ArgumentError`; with -1 a skipped
mean-field test counted as an escape of length 0 and the run took 43 of them; with 0 nothing can be certified). fix7 (A7):
all energy comparisons of the run use H without its constant (it cancels in every difference); the constant is added back
to `E`, `E_history` and the energy passed to `callback`. fix9: `c1` (Armijo constant of the backtracking line search) must
satisfy 0 < c1 < 1/2 (`ArgumentError`; with c1 ≥ 1/2 the unit quasi-Newton step at a quadratic minimum, whose decrease is half
the linear prediction, is never accepted: review8/t6, c1 = 0.9 ended :linesearch 15.8 δE up).
The returned `E` is the Float64 Wick evaluation at the returned Γ. fix10 (D1): `_energy_and_coefficients` sums the one-body
terms and the interaction (bond) terms in two separate compensated (Neumaier) accumulators and adds them, with the constant,
at the end, so E carries one final rounding plus the rounding of the individual terms and of the correlators. Against a
BigFloat Wick evaluation of the same Float64 Γ (fix10/logs/final/x_eval_cmp.log; the 35 + 48 fix9 optima, each with 12
neighbours at τ = 1e-4): at L = 12 mean +2e-16 / -4e-16, std 8.0e-15 / 8.3e-15, max |.| 1.5e-14 = 0.19·eps·E_scale
(fix9 evaluator at the same states: mean -4.5e-14 / -2.8e-14, std 2.0e-13, max 7.5e-13 = 9.3·eps·E_scale, and at the optima
themselves -4.1e-13 on average, i.e. biased low by ≈ 0.9 δE); L = 6–10: max |.| ≤ 1.4e-14, ≤ 0.26·eps·E_scale. The ends of
the fix10 reruns (fix10/logs/final/rerun_B10.log, fresh_B10.log) lie -0.19 … +0.07 δE from BigFloat. Up to fix9 the bond
terms were added one by one to E (`E += V*(…)`), which rounded each to ulp(E): review8/t6b traced the low bias at the t-V
optima to it, and in degenerate models with tiny U the same rounding produced offsets up to -5.8 δE that were frozen under
the τ = 1e-8 rotations of the noise measurement (review9/t1_offset, t6_Uscan), so δE did not contain them, differences
along the floor test's paths were off by up to 10 δE (t3_diff) and the optimiser took an escape whose Float64 decrease was
6.0 δE while the exact E rose (t7b). With fix10: the same zero-flux U = 1e-8 ends are 0.0–0.3 δE from BigFloat, differences
along the mean-field paths and random lines are within 1.2 δE of the exact ones at the fix9 ends and within 1.6 δE at the
fix10 ends (worst: zero-flux p = 0 k = 3, random line at τ = 1e-6; fix10/logs/final/r9old_t3_diff.log,
r9_t3_diff_newends.log); of that each of the two Float64 evaluations contributes ≤ 0.32 δE (at that line 0.30 at the
rotated point and 0.23 at the end itself), the rest, up to 1.15 δE, is the round-off of the test harness's Float64 rotation
e^{τX}Γe^{-τX} (review9 common9.jl rotΓ) against the exact rotation (x_d_split.log, x_d_split2.log) and no
accepted step of the t7b run has a Float64 decrease > 4δE without an exact decrease (fix10/logs/final/r9_t7b_step.log).
Bit-identity with fix9 is given up: E changes by the removed bias (ΔE/N = +0.7 … +5e-15 at the reference optima), δE is now set
by eps·E_scale and is 3–7× smaller (L = 6: 1.88e-14, L = 8: 3.46e-14, L = 10: 5.52e-14, L = 12: 8.06e-14 at the optima,
against fix9 5.0e-14 … 6.4e-13), and iteration counts change by up to ±7 (the line search decides on different round-off;
fix10/logs/final/rerun_B10.log). `exact_gaussian_energy` uses the same evaluator, so its values and their noise change in
the same way. The evaluator costs the same (≈ 0.7 ms at L = 12, dominated by `majorana_correlators`).
Optima stored by earlier versions are not necessarily at the floor at the finer fix10 resolution: of the 83 fix9 optima
(fix9/results/{B,fresh}) the fix10 floor test refuses 6 (all L = 12, no escape, dE_newton 1.02–1.29× resolvable), and
those 6 lie 0.96–1.24× resolvable above the fix10 end of the same start in exact (BigFloat) energy; the 77 accepted ones lie
-0.22 … +0.89× (fix10/logs/final/x_d_stored.log). Re-run the optimiser from a stored optimum (a few iterations) rather than
re-certifying it.
The iteration count depends on the BLAS thread count (round-off of the matrix products) while E does not, to the
resolution (measured with the fix9 code): review8/t11, L = 6 haar 1, BLAS 4 vs the stored run: 33 vs 36 iterations, the same E/N; L = 12 haar 1: 52 vs 52,
E/N differs by 2.2e-16 (3e-14 in E, < 0.1 δE). At threshold points the end label can depend on it too (below).
Degenerate models (fix9, limit; fix10 numbers): where the free spectrum has a degenerate zero-energy shell and U is tiny, the
energy landscape is flat at the resolution over a large set and runs can end honestly unconverged. Zero flux, open 4×4,
U = 1e-9, 8 Haar starts (review5/t11): fix9 3 of 8 ended :linesearch 4.0–4.5 δE above the best start after 10–14 escapes
(fix9/logs/final/r5_t11_zeroflux_smallU.log); fix10 all 8 end :converged within 0.73 δE in Float64 E (fix10/logs/final/
r5_t11_zeroflux_smallU.log). Zero flux, 6×6, U = 1e-8, 4 Haar starts per parity (review8/t4): fix8 3 of 8 :linesearch
5.5–7.3 δE above the best start in Float64 E, fix9 2 of 8 (0.94–1.01× resolvable above the lowest end in BigFloat); fix10 1 of
8 (even parity, k = 3) ends :linesearch after 10 escapes, 4.8 δE = 1.2× resolvable above the best start in Float64 E and
its Float64 E is 0.2 δE from BigFloat, so ≈ 1.2× resolvable in exact energy too; the other 7 are certified and lie within
0.6 δE of the best start of their parity (fix10/logs/final/r8_t4_models.log, r9_t1_offset.log). The same model with
U = 1e-4: 1 of 8 (odd, k = 1) ends :linesearch 4.2 δE above. None of the :linesearch ends is certified (converged = false).
Up to fix9 the Float64 offset against BigFloat differed between states (-5.8 … +0.2 δE at the 6×6 U = 1e-8 ends,
fix9/logs/dev_zf2_after.log) and Float64 energies of different runs were not comparable at the δE level; with the fix10
evaluator it is -0.2 … +0.3 δE there (r9_t1_offset.log, r9_t6_Uscan.log).

Stop labels and what each guarantees (fix6, item 3: every exit with `converged = true` goes through the
floor test and returns its result in `floor`):
- `:converged` (converged = true): ‖[h,Γ]‖_F ≤ `gtol` AND `rounding_floor_test` certified the point
  (`floor.at_floor = true`; fix6: `floor` is that test's result, it was `nothing` on this exit). An
  uncertified point with ‖[h,Γ]‖_F ≤ gtol goes to the escape / Newton step below (fix2).
- `:rounding_floor` (converged = true): the L-BFGS line search found no lower E and the floor test
  certified the point (`floor.at_floor = true`). Same guarantee as `:converged`; see "What certified
  means" at `rounding_floor_test` (to the resolution of the energy; not a proof of local minimality).
- `:saddle` (converged = false, failure): the floor test found a direction of resolvable decrease
  (`floor.escape`) but the escape step along it did not lower E.
- `:linesearch` (converged = false, failure): no step lowers E resolvably and the point is not certified:
  the second-order model predicts a resolvable decrease (that the Newton step could not realise by more
  than floor_factor·δE, fix7 A4), or the probe's explicit residual did not resolve the sign of its lowest
  Ritz value (`floor.probe_status = :unresolved`, whether it stopped at `probe_steps` or exhausted the
  space; fix6: this is the honest "cannot tell", e.g. for a cluster of tiny curvatures it cannot split),
  or it found curvature below -flat_tol without a resolvable decrease along it, or CG reached its cap
  (`floor.cg_capped`).
- `:floor_gtol` (fix6; converged = false): only with the opt-in `floor_gtol` (a number): the floor test
  did not certify the point, found no escape direction, and ‖[h,Γ]‖_F ≤ floor_gtol (the fix1 rule, kept
  for comparison). Before fix6 this exit returned `:rounding_floor` with converged = true, i.e. it
  certified points the floor test had rejected.
- `:maxiter` (converged = false, `floor = nothing`).

Rounding-floor rule: when the L-BFGS line search fails (or ‖[h,Γ]‖_F ≤ gtol), `rounding_floor_test` is
run at the point. If it certifies, the run stops (above). Otherwise:
- (fix3, D4) if the test found an escape direction X (negative curvature, or a flat direction with a
  resolvable decrease; e.g. at the vacuum or at the π-flux saddle at U = 3, where the gradient
  vanishes and L-BFGS cannot move; fix7: or the mean-field path to the ground state of the point's own h,
  source :mean_field, or a soft direction, source :soft), the step U ← e^{τX}U with the τ of the test's
  line probe is taken if it lowers E by more than floor_factor·δE (L-BFGS memory reset; `n_escape`).
  The floor test runs only where L-BFGS stops: an escape the test would find at some point is taken only if the run
  stops there (fix8, D4: at the review6 L = 12 shifted point Γ* the test finds a :soft escape of 1.35× resolvable, but
  from Γ* L-BFGS first makes small steps (1.1e-13), and at the point where it stops the escape it finds is 1.00×
  resolvable and is refused: the run ends :saddle, BLAS 4, or :linesearch, BLAS 1 and 2; review7/t20, t22,
  fix7/logs/after/f7_d_a3b.log; the end label of such threshold points depends on the BLAS thread count; fix10: with the
  finer δE the same runs take an escape and end certified, :rounding_floor, 1.8e-12 below E(Γ*), fix10/logs/final/
  r7_t22_soft_saddle.log, f7_d_a3b.log, f7_repro7_after.log, r6_t12_shiftL12.log);
- if `newton_fallback`, the model minimiser (Newton step) is tried as a search direction (Armijo
  backtracking from α = 1; L-BFGS memory reset) and the run continues if it lowers E by more than
  floor_factor·δE (fix7, A4: was any decrease, E_new < E; at a true minimum the floor test cannot certify,
  review6/t10 (a), it took three Newton steps of 1e-15 = round-off and paid three more floor tests);
- otherwise the stop is `:floor_gtol` (if enabled and applicable), `:saddle` or `:linesearch`.
Every accepted escape or Newton step lowers E strictly, by more than floor_factor·δE, so the rule cannot cycle (fix7: this
includes the new mean-field and soft escapes); an escape that fails its re-evaluation ends the run (`:saddle`).
(fix6, D4: the test's δE now covers the measured evaluation noise; before, at L = 12 it was 2–6× below
it, and a stop whose Newton decrement was 4.4·δE could neither be certified nor improved upon, so the
label flipped between `:rounding_floor` and `:linesearch` with the round-off, fix5 B L = 12 haar 65.)
(fix2: the rule used to compare the one-step steepest-descent decrease s²/(2κ) with 4δE; that is false
with soft modes. fix1: that rule had replaced the fixed threshold ‖[h,Γ]‖_F ≤ floor_gtol = 1e-6.)

Returns `(Γ, E, E_history, gnorm_history, iterations, converged, reason, time, parity,
max_purity_error, floor, n_newton, n_escape)`; `floor` is the NamedTuple of `rounding_floor_test` at
the final point for every stop except `:maxiter` (`nothing`); `n_newton` counts accepted Newton
steps, `n_escape` accepted escape steps.
"""
function optimize_gaussian_state(H::GaussianEnergyHamiltonian, Γ0::AbstractMatrix;
                                 gtol::Real = 1e-9, maxiter::Int = 20_000, memory::Int = 20,
                                 max_step::Real = 1.0, check_every::Int = 1, c1::Real = 1e-4,
                                 floor_factor::Real = 4.0, floor_gtol::Union{Nothing,Real} = nothing,
                                 newton_fallback::Bool = true, probe_steps::Int = 1000,
                                 cg_maxiter::Union{Nothing,Integer} = nothing, verbose::Int = 0, callback = nothing)
    t0 = time()
    # fix7 (A5): keyword validation (check_every = 0 threw a DivideError at the first check, max_step ≤ 0 froze L-BFGS at α ≤ 0)
    check_every >= 1 || throw(ArgumentError("check_every must be ≥ 1, got $check_every"))
    max_step > 0 || throw(ArgumentError("max_step must be > 0, got $max_step"))
    _check_floor_factor(floor_factor)
    # fix9 (minor): Armijo constant of the backtracking line search, 0 < c1 < 1/2 (with c1 ≥ 1/2 the unit quasi-Newton step at a
    # quadratic minimum, decrease = ½ of the linear prediction, is never accepted; review8/t6: c1 = 0.9 ended :linesearch 15.8 δE up)
    (isfinite(c1) && 0 < c1 < 0.5) || throw(ArgumentError("c1 must satisfy 0 < c1 < 1/2, got $c1"))
    fkw = (; floor_factor, probe_steps, cg_maxiter)     # fix6 (5b): forwarded to every floor test of the run
    W0 = 2 .* _real_covariance(Γ0)
    _check_sizes(H, W0, "Γ0")
    # fix7 (A7): all energies of the run are compared without the constant (it cancels in every difference; a large constant
    # only adds its own round-off, eps·|constant|, to each comparison); it is added back to every reported energy (E,
    # E_history, callback). For constant = 0 nothing changes (`_without_constant` returns H itself, Ec = 0.0).
    Ec = H.constant
    H = _without_constant(H)
    check_gaussian_W(W0; tol = 1e-8)
    U, s = covariance_frame(W0)
    parity = parity_W(W0)
    W = covariance_from_frame(U, s)
    check_gaussian_W(W; parity)

    function evaluate(U)
        W = covariance_from_frame(U, s)
        E, G = gaussian_energy_and_gradient_W(H, W)
        return W, E, G, transpose(U) * G * U
    end
    # body-frame Riemannian gradient g = Uᵀ [W, G] U = [J, Gb] = J Gb - Gb J, Gb = Uᵀ G U;
    # J Gb = (Gb J)ᵀ since both are antisymmetric
    function body_gradient(Gb)
        GJ = _times_J(Gb, s)
        return transpose(GJ) .- GJ
    end

    W, E, G, Gb = evaluate(U)
    g = body_gradient(Gb)
    gn = sqrt(frob(g, g))
    Ehist = [E + Ec]; ghist = [gn]
    S = Matrix{Float64}[]; Y = Matrix{Float64}[]; ρs = Float64[]
    reason = :maxiter; it = 0; max_pur = 0.0; floor_info = nothing; n_newton = 0; n_escape = 0
    while it < maxiter
        skip_lbfgs = false
        if gn <= gtol
            # fix2: certify the gradient stop by the floor test (with soft modes a tiny ‖[h,Γ]‖ can still
            # leave a resolvable decrease; fix3: a stationary point can be a saddle); if the point is not
            # at the floor, go to the escape / Newton step below
            fl0, X0, Xe0 = _rounding_floor_and_newton(H, W ./ 2; fkw...)
            if fl0.at_floor
                floor_info = fl0            # fix6 (item 3): the certificate of this exit was dropped (floor = nothing)
                reason = :converged; break
            end
            skip_lbfgs = true
        end
        accepted = false
        local Un, Wn, En, Gn, Gbn
        if !skip_lbfgs
        # L-BFGS two-loop
        q = copy(g); αs = zeros(length(S))
        for i in length(S):-1:1
            αs[i] = ρs[i] * frob(S[i], q); q .-= αs[i] .* Y[i]
        end
        γ = isempty(S) ? 1.0 : frob(S[end], Y[end]) / frob(Y[end], Y[end])
        r = γ .* q
        for i in eachindex(S)
            β = ρs[i] * frob(Y[i], r); r .+= (αs[i] - β) .* S[i]
        end
        d = -r
        slope = frob(g, d)
        if !(slope < -1e-3 * gn * sqrt(frob(d, d)))   # not a descent direction: reset
            empty!(S); empty!(Y); empty!(ρs)
            d = -g; slope = -gn^2
        end
        dn = sqrt(frob(d, d))
        α = min(1.0, max_step / dn)
        for _ in 1:60
            O = exp(α .* d)
            Un = _reorthogonalize_frame(U * O)      # fix5 (D3)
            Wn = covariance_from_frame(Un, s)
            En = gaussian_energy_W(H, Wn)
            if En < E + c1 * α * slope && En < E
                accepted = true; break
            end
            # quadratic interpolation, safeguarded
            αq = -slope * α^2 / (2 * (En - E - slope * α))
            α = (isfinite(αq) && 0.1α <= αq <= 0.5α) ? αq : α / 2
        end
        end # !skip_lbfgs
        if !accepted
            floor_info, Xn, Xe = skip_lbfgs ? (fl0, X0, Xe0) : _rounding_floor_and_newton(H, W ./ 2; fkw...)
            at_floor = floor_info.at_floor
            # fix6 (item 3): the opt-in old rule ‖[h,Γ]‖_F ≤ floor_gtol ends the run with its own label :floor_gtol,
            # converged = false; before fix6 it returned :rounding_floor, converged = true at points the floor test
            # had rejected
            if !at_floor && floor_gtol !== nothing && gn <= floor_gtol && !floor_info.escape
                reason = :floor_gtol; break
            end
            kind = :none; αN = 1.0
            if !at_floor && Xe !== nothing && norm(Xe) > 0      # fix8 (D2): never a step of length 0
                # fix3 (D4): escape step τX along the floor test's escape direction (space frame,
                # Γ ← e^{τX}Γe^{-τX}, i.e. U ← e^{τX}U), τ from the test's line probe
                Un = _reorthogonalize_frame(exp(Xe) * U)        # fix5 (D3)
                Wn = covariance_from_frame(Un, s)
                En = gaussian_energy_W(H, Wn)
                if En < E - floor_factor * floor_info.dE_round
                    accepted = true; kind = :escape
                end
            end
            if !accepted && !at_floor && newton_fallback && all(isfinite, Xn)
                # fix2: the second-order model still predicts a resolvable decrease: try its minimiser
                # (space frame, Γ ← e^{αX}Γe^{-αX}, i.e. U ← e^{αX}U), Armijo backtracking from α = 1
                slopeN = frob(W * G - G * W, Xn)          # dE/dα at α = 0 (= ⟨[Γ,h], X⟩)
                if slopeN < 0
                    for _ in 1:30
                        Un = _reorthogonalize_frame(exp(αN .* Xn) * U)      # fix5 (D3)
                        Wn = covariance_from_frame(Un, s)
                        En = gaussian_energy_W(H, Wn)
                        # fix7 (A4): a Newton step must lower E resolvably, by more than floor_factor·δE as an escape step
                        # (was En < E: at true minima the floor test cannot certify, steps of 1e-15 = round-off were taken)
                        if En < E + c1 * αN * slopeN && En < E - floor_factor * floor_info.dE_round
                            accepted = true; kind = :newton; break
                        end
                        αN /= 2
                    end
                end
            end
            if accepted
                kind === :newton ? (n_newton += 1; α = αN) : (n_escape += 1)
                empty!(S); empty!(Y); empty!(ρs)
                it += 1
                # fix5 (D3): Un is already re-orthogonalised (trial frame); was: polar step if max|UᵀU - I| > 1e-13
                Wn, En, Gn, Gbn = evaluate(Un)
                if it % check_every == 0
                    _, pur = check_gaussian_W(Wn; parity)
                    max_pur = max(max_pur, pur)
                end
                U, W, E, G, g = Un, Wn, En, Gn, body_gradient(Gbn)
                gn = sqrt(frob(g, g))
                push!(Ehist, E + Ec); push!(ghist, gn)
                callback === nothing || callback(it, E + Ec, gn, W)
                verbose > 0 && println("it $it  E = $(E + Ec)  ‖[h,Γ]‖ = $gn  ", kind === :newton ? "Newton step α = $αN" : "escape step")
                floor_info = nothing
                continue
            end
            reason = at_floor ? :rounding_floor : (floor_info.escape ? :saddle : :linesearch); break
        end
        it += 1
        # fix5 (D3): Un is already re-orthogonalised (trial frame); was: polar step if max|UᵀU - I| > 1e-13
        Wn, En, Gn, Gbn = evaluate(Un)
        gnew = body_gradient(Gbn)
        sk = α .* d; yk = gnew .- g
        sy = frob(sk, yk)
        if sy > 1e-12 * sqrt(frob(sk, sk) * frob(yk, yk))
            push!(S, sk); push!(Y, yk); push!(ρs, 1 / sy)
            if length(S) > memory
                popfirst!(S); popfirst!(Y); popfirst!(ρs)
            end
        end
        if it % check_every == 0
            _, pur = check_gaussian_W(Wn; parity)
            max_pur = max(max_pur, pur)
        end
        U, W, E, G, g = Un, Wn, En, Gn, gnew
        gn = sqrt(frob(g, g))
        push!(Ehist, E + Ec); push!(ghist, gn)
        callback === nothing || callback(it, E + Ec, gn, W)
        verbose > 0 && it % verbose == 0 && println("it $it  E = $(E + Ec)  ‖[h,Γ]‖ = $gn  α = $α")
    end
    _, pur = check_gaussian_W(W; parity)
    return (Γ = W ./ 2, E = E + Ec, E_history = Ehist, gnorm_history = ghist, iterations = it,
            converged = reason in (:converged, :rounding_floor), reason = reason, time = time() - t0, parity = parity,
            max_purity_error = max(max_pur, pur), floor = floor_info, n_newton = n_newton, n_escape = n_escape)
end

"""
    manifold_newton(Gfun, Γ, G; rtol=1e-8, maxiter=2000) -> (; X, decrement, iterations, converged, negative_curvature)

Newton step of the exact second-order model of E on the manifold of pure Gaussian states at Γ, for
an energy that is a quadratic polynomial in Γ with affine HFB matrix `Gfun(Γ) = ∂E/∂Γ` (`G = Gfun(Γ)`).
Chart Γ(X) = e^X Γ e^{-X} restricted to horizontal X (XW = -WX, W = 2Γ; the vertical X, which commute
with Γ, do not move the state). With Γ(X) = Γ + [X,Γ] + ½[X,[X,Γ]] + O(X³) and
E(Γ + Δ) = E + ⟨G,Δ⟩ + ½⟨Δ, K Δ⟩ exactly (K Δ = Gfun(Γ + Δ) - G):
    E(Γ(X)) = E + ⟨g, X⟩ + ½⟨X, 𝓗X⟩ + O(X³),   g = [Γ, G] = -[h,Γ],
    𝓗X = P(½([[X,Γ],G] + [Γ,[G,X]]) + [Γ, K[X,Γ]]),   P X = ½(X + WXW) (horizontal projection),
⟨A,B⟩ = Σ A_ab B_ab. Solves 𝓗X = -g by conjugate gradients (exact Hessian-vector products, O(N³)
each) and returns the model decrease `decrement = ½ gᵀ𝓗⁻¹g`. CG stops at relative residual `rtol`
(`converged`), or when it meets a direction of non-positive curvature (`negative_curvature`; then 𝓗
is not positive definite on the Krylov space and the model decrease is unbounded). Same as option A.
"""
function manifold_newton(Gfun, Γ::AbstractMatrix{<:Real}, G::AbstractMatrix{<:Real}; rtol::Real = 1e-8, maxiter::Int = 2000)
    W = 2 .* Γ
    comm(A, B) = A * B - B * A
    asym(A) = (A .- transpose(A)) ./ 2
    hor(X) = asym((X .+ W * X * W) ./ 2)
    function hess(X)
        A = comm(X, Γ)
        nA = norm(A)
        KA = nA == 0 ? zero(A) : (Gfun(Γ .+ A ./ nA) .- G) .* nA      # K[A]; Gfun is affine in Γ
        return hor((comm(A, G) .+ comm(Γ, comm(G, X))) ./ 2 .+ comm(Γ, KA))
    end
    b = -hor(comm(Γ, G))
    x = zero(b); r = copy(b); p = copy(r)
    rr = dot(r, r); nb = sqrt(rr)
    conv = nb == 0; neg = false; k = 0
    while !conv && k < maxiter
        k += 1
        Hp = hess(p); pHp = dot(p, Hp)
        if !(pHp > 0)
            neg = true; break
        end
        a = rr / pHp
        x .+= a .* p; r .-= a .* Hp
        rr_new = dot(r, r)
        if sqrt(rr_new) <= rtol * nb
            conv = true; break
        end
        p .= r .+ (rr_new / rr) .* p
        rr = rr_new
    end
    return (; X = x, decrement = dot(b, x) / 2, iterations = k, converged = conv, negative_curvature = neg)
end

# ------------------------------------------------------------------------------------------------
# fix3: floor certificate with a curvature probe, flat directions and escape directions.
# Up to fix5 the same code (`_manifold_hessian` … `_floor_core`) was in option A's ExactGaussianOptimization.jl;
# fix6 (option B only: option A was dropped by the user) changed `_lanczos_lowest`, `_deflated_newton` and `_floor_core`
# here only, so the two copies now differ.
# ------------------------------------------------------------------------------------------------

"τ grid (used with both signs) of the true-energy line probes along a unit-norm horizontal generator X."
const FLOOR_PROBE_TAUS = [10.0^p for p in -4:0.25:0]

"fix10 (D1): step of the decorrelated noise measurement of the floor test (`dE_round_noise_wide`); τ = 1e-8 rotations leave
the rounding of terms that move by less than their ulp unchanged."
const FLOOR_NOISE_TAU_WIDE = 1e-4

# Hessian-vector product of the exact second-order model on the horizontal space (as in manifold_newton)
# and the horizontal projection
function _manifold_hessian(Gfun, Γ::AbstractMatrix{<:Real}, G::AbstractMatrix{<:Real})
    W = 2 .* Γ
    comm(A, B) = A * B - B * A
    asym(A) = (A .- transpose(A)) ./ 2
    hor(X) = asym((X .+ W * X * W) ./ 2)
    function hess(X)
        A = comm(X, Γ)
        nA = norm(A)
        KA = nA == 0 ? zero(A) : (Gfun(Γ .+ A ./ nA) .- G) .* nA      # K[A]; Gfun is affine in Γ
        return hor((comm(A, G) .+ comm(Γ, comm(G, X))) ./ 2 .+ comm(Γ, KA))
    end
    return hess, hor
end

# energy of e^{τX} Γ e^{-τX}
function _rotated_energy(Efun, Γ::AbstractMatrix{<:Real}, X::AbstractMatrix{<:Real}, τ::Real)
    O = exp(τ .* X)
    Γt = O * Γ * transpose(O)
    return Efun((Γt .- transpose(Γt)) ./ 2)
end

# largest decrease E - E(e^{τX}Γe^{-τX}) over τ ∈ ±FLOOR_PROBE_TAUS (‖X‖_F = 1), and its τ
function _line_probe(Efun, Γ::AbstractMatrix{<:Real}, X::AbstractMatrix{<:Real}, E::Real)
    best, τbest = -Inf, 0.0
    for τ in FLOOR_PROBE_TAUS, σ in (1.0, -1.0)
        d = E - _rotated_energy(Efun, Γ, X, σ * τ)
        if isfinite(d) && d > best
            best, τbest = d, σ * τ
        end
    end
    return best, τbest
end

# Lanczos with full reorthogonalisation for the extreme eigenvalues of the symmetric operator `op`
# (vectors: arrays with dot/norm) from v0, min(kmax, Krylov dimension) steps: smallest / largest Ritz
# value, the unit Ritz vector of the smallest one, number of steps. Used by option A's
# `_eta_escape_directions` (η space); no longer by the floor test (fix4, D2): its basis is not
# re-projected, so for an operator meant to act on a subspace only (the manifold Hessian on the
# horizontal space, horizontal only to round-off) the basis drifts out of that subspace and its Ritz
# values are no bounds there — at the fix3 optima the 80-step probe returned λmin ≈ ±1e-10 with a
# vertical Ritz vector where the horizontal λmin is 0.07–0.24. (The fix3 comment "a negative λmin proves
# negative curvature" was false for that use.) The floor test uses `_lanczos_lowest`.
function _lanczos_extremes(op, v0, kmax::Int)
    Vs = [v0 ./ norm(v0)]
    α = Float64[]; β = Float64[]
    w = op(Vs[1])
    while true
        j = length(Vs)
        a = dot(Vs[j], w); push!(α, a)
        w = w .- a .* Vs[j]
        j > 1 && (w = w .- β[j-1] .* Vs[j-1])
        for _ in 1:2, v in Vs
            w = w .- dot(v, w) .* v
        end
        b = norm(w)
        (j >= kmax || !(b > 1e-12 * maximum(abs, α))) && break
        push!(β, b); push!(Vs, w ./ b)
        w = op(Vs[end])
    end
    F = eigen(SymTridiagonal(α, β))
    y = F.vectors[:, 1]
    v = sum(y[i] .* Vs[i] for i in eachindex(α))
    return (; λmin = F.values[1], λmax = F.values[end], vmin = v ./ norm(v), steps = length(α))
end

# fix4 (D1, D2): lowest eigenpair of the symmetric operator `op` on the range of the orthogonal projector
# `proj` (the manifold Hessian on the horizontal space, proj = hor) by Lanczos from proj(v0). The start
# vector and every new basis vector are re-projected with `proj` and fully re-orthogonalised (twice
# before and twice after the projection; reference: review4/t14_lanczos_hor.jl), so round-off cannot
# accumulate outside the range (𝓗 is 0 on the vertical space: without the re-projection the basis
# drifted there and gave a Ritz value ≈ 0 with a vertical Ritz vector).
# fix6 (D1, review5): the stopping test is relative to the lowest Ritz value θ itself, not only to the
# Hessian scale hs = max(|θ|, |θmax|). Stop when the residual estimate β_k|y_k| ≤ tol(θ)/2 with
#     tol(θ) = min(rtol·hs, sign_rtol·m(θ)),   m(θ) = _sign_margin(θ, band) = θ + band for θ ≥ -band,
#                                                       |θ| + band for θ < -band,
# and call the pair converged iff the explicit residual r = ‖proj(op(v)) - ρv‖ of the returned unit vector v,
# ρ = ⟨v, proj(op(v))⟩, satisfies r ≤ min(10·rtol·hs, sign_rtol·m(ρ)). Before fix6 the test was
# β_k|y_k| ≤ rtol·hs alone (rtol = 1e-8, hs ≈ 3): a cluster of eigenvalues of both signs narrower than ~1e-8
# then stopped Lanczos after ~17 steps with θ = an unresolved weighted mean of the cluster (+2.4e-9 where the
# dense λmin was -2.5e-9), and the saddle was certified (review5/t3_cert.jl). Exhaustion of the Krylov space
# (β_k → 0) needs no separate rule any more: it gives a residual ≤ β_k and passes or fails the same test (the
# old absolute exhaustion test β_k ≤ 1e-12·hs is gone). A tiny β_k that does not pass the test does not stop
# the iteration: the next basis vector is then a new direction orthogonal to the (invariant) Krylov space,
# i.e. a restart in its complement. Stops after kmax steps or when the basis spans the range (`dim`).
# What the converged test means (Kahan/Weinstein): some eigenvalue lies in [ρ - r, ρ + r]. It is NOT a bound
# on λmin. It also bounds what the vector can hide: if v has weight w on an eigenvector of eigenvalue
# λ < -band, then r² ≥ w(ρ - λ)² > w(ρ + band)² = w·m(ρ)² (ρ ≥ -band), so w < sign_rtol² (1e-2 for the default
# 0.1): an unresolved mean of a cluster that contains a resolvably negative eigenvalue with weight ≥ 1% is not
# accepted. An eigenvector (nearly) orthogonal to the Krylov space (start weight ≈ 0) can still be missed by
# single-vector Lanczos. ρ is a Rayleigh quotient on the range (ρ ≥ λmin), so ρ < -band shows negative
# curvature beyond the band at any residual, converged or not (ρ rather than the tridiagonal θ is returned:
# after a round-off-sized β the appended basis vector is noise and θ can differ from ⟨v,𝓗v⟩).
# Returns λmin = ρ, λmax (largest Ritz value: a lower bound of the largest eigenvalue), unit (projected)
# vector vmin, steps, residual = r/hs, residual_abs = r, converged.
_sign_margin(θ, band) = θ >= -band ? θ + band : abs(θ) + band
function _lanczos_lowest(op, proj, v0, kmax::Int, rtol::Real; band::Real = 0.0, sign_rtol::Real = 0.1,
                         dim::Integer = typemax(Int))
    v = proj(v0)
    Vs = [v ./ norm(v)]
    α = Float64[]; β = Float64[]
    θ = NaN; θmax = NaN; y = [1.0]; stop = false
    while true
        j = length(Vs)
        w = proj(op(Vs[j]))
        push!(α, dot(Vs[j], w))
        for _ in 1:2, u in Vs
            w .-= dot(u, w) .* u
        end
        w = proj(w)
        for _ in 1:2, u in Vs
            w .-= dot(u, w) .* u
        end
        b = norm(w)
        T = SymTridiagonal(α, β)
        F = eigen(T, 1:1)
        θ = F.values[1]; y = F.vectors[:, 1]; θmax = eigvals(T, j:j)[1]
        hs = max(abs(θ), abs(θmax))
        stop = !(b > 0) || b * abs(y[end]) <= _probe_tol(hs, θ, band, rtol, sign_rtol / 2)
        (stop || j >= kmax || j >= dim) && break
        push!(β, b); push!(Vs, w ./ b)
    end
    v = zero(Vs[1])
    for i in eachindex(y)
        v .+= y[i] .* Vs[i]
    end
    v = proj(v); v ./= norm(v)
    # the reported value is the Rayleigh quotient ρ = ⟨v,𝓗v⟩ of the returned (projected, normalised) vector, not the
    # tridiagonal θ: after a round-off-sized β the basis vector appended is noise, and θ can differ from ⟨v,𝓗v⟩;
    # ρ is a true Rayleigh quotient on the range (ρ ≥ λmin), and r = ‖𝓗v - ρv‖ is the explicit residual for it
    Hv = proj(op(v))
    ρ = dot(v, Hv)
    hs = max(abs(ρ), abs(θmax))
    r = norm(Hv .- ρ .* v)
    return (; λmin = ρ, λmax = θmax, vmin = v, steps = length(α), residual = r / max(hs, floatmin()),
            residual_abs = r, converged = r <= _probe_tol(hs, ρ, band, 10 * rtol, sign_rtol))
end

# fix7 (A2): residual tolerance of the probe. min(rtol·hs, sign_rtol·m(θ)) as in fix6, except when the whole Ritz spectrum lies
# inside the flat band (hs = max(|θ|, |θmax|) ≤ band): then only the sign test sign_rtol·m(θ) applies. The relative-accuracy part
# rtol·hs is meant to resolve θ against the Hessian scale; with every Ritz value within the band it asked for r ≲ 1e-23 (hs ≈ 1e-16,
# review6/t6, t10 (b): the N = 2 even t-V sector, an exactly flat orbit) and the probe ran to exhaustion and reported :unresolved
# although every curvature it could see was flat. The sign test keeps the weight bound (a resolvably negative eigenvector holds
# < sign_rtol² of v), so a :flat status needs the same evidence against hidden negative curvature as before.
_probe_tol(hs, θ, band, rtol, sign_rtol) =
    hs <= band ? sign_rtol * _sign_margin(θ, band) : min(rtol * hs, sign_rtol * _sign_margin(θ, band))

# CG for the Newton step 𝓗X = -g on the horizontal space (as manifold_newton), except at a search
# direction p of curvature pᵀ𝓗p ≤ flat_tol·‖p‖² (non-positive, or flat to round-off): the true energy
# is probed along p (`_line_probe`). A decrease > `resolvable` makes p an escape direction (CG stops,
# not converged). Otherwise p is flat to the energy resolution: it is deflated, i.e. CG restarts on
# the orthogonal complement of all deflated directions (at most `max_flat`; then not converged).
# `decrement` = ½ bᵀx is the model decrease on that complement; along the deflated directions the
# largest decrease of the true energy is `flat_dE` (< resolvable). fix6: `capped` = CG stopped at `maxiter`
# without reaching rtol (5c: the outcome is then explicit, `cg_capped` in the floor test, and nothing is
# certified); `flat_capped` = more than `max_flat` flat directions.
# fix7 (A3): `Z0` = directions deflated from the start (unit, mutually orthogonal: the soft direction of `_floor_core` (7)); they
# are not counted in `n_flat`.
function _deflated_newton(hess, hor, g, Efun, Γ, E, flat_tol, resolvable; rtol, maxiter, max_flat,
                          Z0::Vector{Matrix{Float64}} = Matrix{Float64}[])
    Z = copy(Z0); nZ0 = length(Z0)
    function proj(X)
        Y = copy(X)
        for z in Z
            Y .-= dot(z, Y) .* z
        end
        return Y
    end
    b0 = -hor(g)
    nb0 = norm(b0)
    total = 0; neg = false; flat_dE = 0.0
    while true
        b = proj(b0)
        x = zero(b); r = copy(b); p = copy(r)
        rr = dot(r, r); nb = sqrt(rr)
        # fix7 (A2): nothing left to solve once the deflated directions hold b0 to CG's own tolerance (was nb == 0; with Z empty
        # this is the same test). The remnant of b0 after deflation was round-off (6e-33 at the N = 2 even t-V sector, review6/t10 (b)
        # seed 3), its direction noise outside the horizontal space, and the next deflation failed (‖proj(hit)‖ = 5e-3 < 0.5):
        # flat_capped, CG "not converged", nothing certified.
        conv = nb <= rtol * nb0; hit = nothing; κhit = 0.0; k = 0
        while !conv && k < maxiter
            k += 1
            Hp = proj(hess(p)); pHp = dot(p, Hp); pp = dot(p, p)
            if !(pHp > flat_tol * pp)
                hit = p ./ sqrt(pp); κhit = pHp / pp
                break
            end
            a = rr / pHp
            x .+= a .* p; r .-= a .* Hp
            rr_new = dot(r, r)
            if sqrt(rr_new) <= rtol * nb
                conv = true; break
            end
            p .= r .+ (rr_new / rr) .* p
            rr = rr_new
        end
        total += k
        res(c, esc; capped = false, flat_capped = false) =
            (; X = x, decrement = dot(b, x) / 2, iterations = total, converged = c, n_flat = length(Z) - nZ0,
             flat_dE, negative_curvature = neg, escape = esc, capped, flat_capped)
        hit === nothing && return res(conv, nothing; capped = !conv)
        κhit < -flat_tol && (neg = true)
        dE, τ = _line_probe(Efun, Γ, hit, E)
        dE > resolvable && return res(false, (; X = hit, dE, τ))
        flat_dE = max(flat_dE, dE)
        z = proj(hit); nz = norm(z)
        (length(Z) - nZ0 < max_flat && nz > 0.5) || return res(false, nothing; flat_capped = true)
        push!(Z, z ./ nz)
    end
end

# ------------------------------------------------------------------------------------------------
# fix7 (A1): mean-field consistency test. Curvature below the Hessian-product noise cannot be resolved by Lanczos in Float64
# (review6/t10 (c), t15b (D): 60 modes in their upper state at |ε| = 2e-14, every pair curvature -1e-14 inside the band; the
# point was certified although the joint flip of all 60 lowers E by 30× resolvable). The one-body spectrum of the point's own
# HFB matrix h = ∂E/∂Γ does show it: the levels are resolved by a dense eigendecomposition to ~eps·‖h‖ (1e-16 against 5e-15 at
# N = 80, fix7/logs/d_a1_proto2.log). So the floor test builds the ground state of h in the parity sector of Γ and evaluates the
# TRUE energy along the geodesic from Γ to it. One-sided: it can only add an escape direction (source :mean_field), never certify.
# ------------------------------------------------------------------------------------------------

"Fractions t of the geodesic Γ → (sector ground state of h) at which the mean-field consistency test evaluates the true energy."
const MF_PATH_TS = collect(1:16) ./ 16
"Largest rotation angle (rad) between Γ and the ground state of its own h below which the mean-field path is not evaluated."
const MF_SKIP_ANGLE = 1e-3
"fix8 (D5): sine of the angle deficit π - φ below which a mode pair of the mean-field geodesic counts as exactly flipped."
const MF_EXACT_FLIP_SIN = 1e-8
"fix9: cos φ below which the angles of the mean-field geodesic are taken from the sine (φ > 2π/3). fix10 (D2): the nominal
centre only; the cut is the midpoint of the widest gap of the sorted cos φ inside `MF_SINE_WINDOW`, so it never splits a cluster."
const MF_SINE_C = -0.5
"fix10 (D2): window of cos φ in which `_mf_generator` places the cut between the cosine and the sine route."
const MF_SINE_WINDOW = (-0.9, -0.1)

"fix9 (D1): levels of i·h at or below MF_PAIR_TOL·eps·max λ (and every level joined to them by gaps ≤ that) are handled as
one real block in `_mf_target`: there the ± eigenvectors of a level are not reliably complex-conjugate pairs."
const MF_PAIR_TOL = 64

# W_t = 2Γ_t of the ground state, in the sector `parity`, of the quadratic form Γ' ↦ Σ_ab h_ab Γ'_ab (h real antisymmetric):
# W_t = -polar(h) = -2 Im P₊, P₊ the spectral projector of i·h on its positive eigenvalues λ (the levels; at a point that is the
# ground state of its own h, sym(W·h) has eigenvalues +λ, i.e. W·h ≻ 0, checked in fix7/logs/d_a1_proto2.log; flipping the mode
# of level λ costs 2λ of one-body energy). The levels are taken by index (eigenvalue N+k of the ascending 2N is the k-th level,
# N+1-k its partner -λ), so blocks always hold whole ±λ pairs.
# fix9 (D1): small levels are handled as a block. The eigenvectors of a ±λ pair are complex conjugates only to ~eps·‖h‖/2λ; at
# the eigensolver's error (an exact zero level of h is computed at up to 17.6·eps·max λ, review8/t3f) the vectors of a
# degenerate null space are an arbitrary basis, and -2 Im(P P†) over the positively computed ones was impure (eigenvalues of
# i·W_t ±0.04…±0.7 or ±0, so parity_W was arbitrary and the purification could not repair it; review8/t3d: signed target
# impure in 573 and of the wrong parity in 195 of 2944 draws with tiny levels, kept target 17 / 1). Now the c lowest levels
# with λ ≤ max(tolz, MF_PAIR_TOL·eps·max λ), extended upward while the next gap is ≤ that tolerance (so the block is separated
# from the rest by a gap > 64·eps·max λ and its real span is accurate), form a real 2c-dim subspace Q0 (span of the real and
# imaginary parts of their 2c eigenvectors). h and W are compressed to it, hb = Q0ᵀhQ0, Wb = Q0ᵀWQ0, and the block target is
# built from hb with the same rule at the block's own scale (`_mf_block_target`); what is left there (levels of hb ≤ tolz, or
# at hb's own pairing tolerance; fix10, D3: joined to them only by gaps ≤ that pairing tolerance, not by gaps ≤ tolz, see
# `_mf_block_target` for the exact rule) takes the occupation of W (nearest complex structure of Wb on it, or a fixed reference
# structure if Wb is near-singular there). Every piece is a complex structure on its own orthogonal real subspace, so the
# assembled W_t is pure up to the pairing error of the levels outside the blocks (≲ 1/128, far inside the gap the
# purification needs), deterministic, and of a defined parity. Levels λ ≤ tolz = tolz_factor·eps·max λ keep W's occupation
# (the kept target, tolz_factor = 8); with tolz_factor = 0 (the signed target of `_mean_field_consistency`) every level is
# set by its computed sign, in the block by its sign in hb. Neither can sign-resolve a level below the eigensolver's error
# (a few eps·max λ, up to 17.6 measured): such a level gets an arbitrary but pure occupation, which costs at most 2λ. With no
# level in the block (c = 0; all t-V optima: lowest level 0.23–0.43, fix8/logs/dev_levels.log) the arithmetic is that of fix8.
# Wrong parity (fix8, D1): the single mode of the assembled W_t whose flip costs least, 2u†(ih)u, among ALL its modes, is
# flipped. So W_t is the minimiser of Σ h_ab Γ'_ab over the given parity among the state "levels in their ground state by
# computed sign ⊕ W's occupation of the kept part" and all its single-mode flips; with no level ≤ tolz it is the sector ground
# state of h to the accuracy of the eigensolver. Finally W_t is purified (polar factor of W_t itself from its top N
# eigenvectors) and checked: `ok` = pure to 1e-8 and of the requested parity; `_mean_field_consistency` does not use a target
# that fails the check and counts it in `n_failed`. Returns W_t, the lowest level above tolz (NaN if none), the number z of
# levels ≤ tolz, whether parity flipped, the one-body cost of that flip (0 if none), and ok.
function _mf_target(h::AbstractMatrix{<:Real}, W::AbstractMatrix{<:Real}, parity::Integer; tolz_factor::Real = 8)
    n = size(h, 1); N = n ÷ 2
    F = eigen(Hermitian(im .* h))
    λ = F.values; V = F.vectors                  # ascending; λ[N+k] = -λ[N+1-k] ≥ 0 (levels, paired by index)
    lmax = maximum(abs, λ; init = 0.0)
    tolz = tolz_factor * eps() * lmax
    z = count(k -> !(λ[N+k] > tolz), 1:N)        # levels at or below tolz (kept target: W's occupation)
    c = _mf_cluster_count(view(λ, N+1:n), max(tolz, MF_PAIR_TOL * eps() * lmax))   # the block (c ≥ z)
    P = V[:, N+c+1:n]
    Wt = -2 .* imag.(P * adjoint(P))
    if c > 0
        V0 = V[:, N-c+1:N+c]
        Q0 = svd(hcat(real.(V0), imag.(V0))).U[:, 1:2c]           # real orthonormal basis of the block
        hb = transpose(Q0) * h * Q0; hb = (hb .- transpose(hb)) ./ 2
        Wb = transpose(Q0) * W * Q0; Wb = (Wb .- transpose(Wb)) ./ 2
        Wt .+= Q0 * _mf_block_target(hb, Wb, tolz) * transpose(Q0)
    end
    Wt = (Wt .- transpose(Wt)) ./ 2
    flip = false; fcost = 0.0
    if parity_W(Wt) != parity
        # fix8 (D1): the cheapest single-mode flip over ALL modes of the assembled W_t. The modes are the eigenvectors u of i·W_t
        # to the eigenvalue -1 (for the resolved part these are the +λ eigenvectors of i·h); flipping u is W_t += 4 Im(u u†) and
        # costs Σ_ab h_ab ΔΓ_ab = 2 u†(ih)u. Minimised over the mode space: the lowest eigenvector of U₋†(ih)U₋. (fix7 flipped
        # the lowest RESOLVED level; with an unresolved, near-zero level present that left W_t up to 2λ_min(resolved) above the
        # sector minimum of the linear form, review7/t9 (+2.00), t23 (a).)
        flip = true
        Fw = eigen(Hermitian(im .* Wt))
        Um = Fw.vectors[:, 1:N]                  # eigenvalues ≈ -1 (gap ≈ 2: well conditioned)
        Fm = eigen(Hermitian(adjoint(Um) * (im .* h) * Um))
        u = Um * Fm.vectors[:, 1]
        fcost = 2 * Fm.values[1]
        Wt .+= 4 .* imag.(u * adjoint(u)); Wt = (Wt .- transpose(Wt)) ./ 2
    end
    Fp = eigen(Hermitian(im .* Wt))
    Pp = Fp.vectors[:, N+1:n]                    # top N (eigenvalues ≈ +1)
    Wt = 2 .* imag.(Pp * adjoint(Pp)); Wt = (Wt .- transpose(Wt)) ./ 2
    ok = maximum(abs, Wt * Wt + I; init = 0.0) <= 1e-8 && parity_W(Wt) == parity
    return Wt, (z < N ? λ[N+z+1] : NaN), z, flip, fcost, ok
end

# fix9 (D1): number of lowest levels (ascending `lev`) in the block: all ≤ tol, extended while the next gap is ≤ gaptol
# (fix10, D3: a separate gap tolerance, default tol).
function _mf_cluster_count(lev::AbstractVector{<:Real}, tol::Real, gaptol::Real = tol)
    c = count(x -> !(x > tol), lev)
    while 0 < c < length(lev) && !(lev[c+1] - lev[c] > gaptol)
        c += 1
    end
    return c
end

# fix9 (D1): the target on a block (real, 2m-dim; hb and Wb compressed to it): levels μ of i·hb above max(tolz, the block's own
# pairing tolerance tolp = MF_PAIR_TOL·eps·max μ) by their computed sign; the rest (a sub-block) the occupation of Wb.
# fix10 (D3): the sub-block is the levels μ ≤ max(tolz, tolp), extended upward only while the next gap is ≤ tolp (the
# block's pairing tolerance, which is what makes its real span accurate). fix9 extended while the gap was ≤ max(tolz, tolp),
# so a ladder of levels spaced ≤ tolz was kept to its top: 2e-15·(0:9) kept all 10 levels (top 1.8e-14 ≈ 8.6 tolz) and the
# kept target lay 9.9e-14 above the sector minimum against the documented 2z·tolz (review9/t4d_kept). Rule: k kept levels,
# each ≤ max(tolz, tolp) + (k-1)·tolp, tolp ≤ 64·eps·max λ; when the block holds only levels ≲ 64·eps·max λ (the usual case),
# tolp ≲ 1e-27·max λ and the kept levels are those with μ ≤ tolz (μ computed from the compressed hb, accurate to a few eps·max λ).
function _mf_block_target(hb::AbstractMatrix{<:Real}, Wb::AbstractMatrix{<:Real}, tolz::Real)
    m2 = size(hb, 1); m = m2 ÷ 2
    Fb = eigen(Hermitian(im .* hb))
    μ = Fb.values; Vb = Fb.vectors
    tolp = MF_PAIR_TOL * eps() * maximum(abs, μ; init = 0.0)
    c = _mf_cluster_count(view(μ, m+1:m2), max(tolz, tolp), tolp)
    Pb = Vb[:, m+c+1:m2]
    B = -2 .* imag.(Pb * adjoint(Pb))
    if c > 0
        V1 = Vb[:, m-c+1:m+c]
        Q1 = svd(hcat(real.(V1), imag.(V1))).U[:, 1:2c]
        B1 = transpose(Q1) * Wb * Q1; B1 = (B1 .- transpose(B1)) ./ 2
        F1 = eigen(Hermitian(im .* B1))
        S1 = minimum(abs, F1.values) > 1e-3 ? 2 .* imag.(F1.vectors[:, c+1:2c] * adjoint(F1.vectors[:, c+1:2c])) :
                                             reference_W(ones(c))   # nearest complex structure of Wb there, or a fixed one
        B .+= Q1 * S1 * transpose(Q1)
    end
    return (B .- transpose(B)) ./ 2
end

# fix10 (D2): cut between the cosine and the sine route of `_mf_generator` (c ascending): the midpoint of the widest gap of
# [lo; c ∩ (lo, hi); hi], (lo, hi) = MF_SINE_WINDOW.
function _mf_sine_cut(c::AbstractVector{<:Real})
    lo, hi = MF_SINE_WINDOW
    pts = vcat(lo, sort(filter(x -> lo < x < hi, c)), hi)
    j = argmax(diff(pts))
    return (pts[j] + pts[j+1]) / 2
end

# Horizontal generator X (XW = -WX, so e^{X} W e^{-X} = e^{2X} W) with e^{2X} = M = -W_t W, i.e. the geodesic W → W_t:
# X = ½ f(S) A, S and A the symmetric and antisymmetric parts of M (they commute, A anticommutes and S commutes with W),
# f(c) = acos(c)/√(1 - c²) (on an eigenspace cos φ of S, M = cos φ + A with A² = -sin²φ, so ½f(S)A = ½ log M there; fix8, D5,
# and fix9: for φ > 2π/3 the angle is taken from sin φ, see below). On the exactly flipped block (sin(π - φ) < 1e-8,
# where log M is not unique and f(S)A is 0·∞) X = (π/2)K with K a complex
# structure that anticommutes with W: the flipped modes, ordered by their level in h, are paired (1,2), (3,4), … and each pair
# is rotated jointly (a single flipped mode cannot be rotated into its other state: parity). Returns X, the number of flipped
# modes (c < 0) and the largest angle φ between the two states' modes (π for a full flip).
function _mf_generator(W::AbstractMatrix{<:Real}, Wt::AbstractMatrix{<:Real}, h::AbstractMatrix{<:Real})
    M = -Wt * W
    F = eigen(Symmetric((M .+ transpose(M)) ./ 2))
    A = (M .- transpose(M)) ./ 2
    c = clamp.(F.values, -1.0, 1.0)
    # fix8 (D5): near-π angles. fix7 treated every c < -1 + 1e-8 (angle within ~1.4e-4 of π) as an exact flip, so the geodesic
    # ended up to 5.8e-5 away from W_t (review7/t9). acos(c) and √(1-c²) are ill-conditioned there (c carries the angle
    # deficit δ = π - φ only as δ²/2), so on the block c < -1 + 1e-4 (δ ≲ 1.4e-2) the angles come from the sine instead: A
    # restricted to that S-invariant block has eigenvalues ±i·sin δ (absolute accuracy eps), φ = π - asin(sin δ), and X = ½φ/sinφ·A
    # there as on the rest. Only sin δ < MF_EXACT_FLIP_SIN (1e-8) counts as an exact flip (endpoint error ≤ 1e-8 there; ≤ eps/1e-8
    # ≈ 2e-8 just above), where X = (π/2)K as before.
    # fix9: the sine route on the whole block c < MF_SINE_C = -0.5 (φ > 2π/3; there sin δ ≤ sin(π/3), so asin is well
    # conditioned). With the fix8 block c < -1 + 1e-4 the angles just outside it kept √(1 - c²) from c, whose absolute error
    # (eps·n) is a relative error ~eps·n/δ² in sin φ: endpoint max|e^X W e^-X - W_t| up to 2.3e-11 for δ = 1e-2 (random pairs),
    # 2–8e-12 for the signed targets of the review8/t5 |ε| = 1e-15 case (108–112 of the 164 eigenvalues of S there), which put the path's end
    # 0.1–0.7 resolvable away from the target in BigFloat energy (fix9/logs/dev_gen.log, dev_d3_dev.log = fix9 targets with the fix8 generator; fix8 t9 Haar row:
    # 9.0e-12). Now ≤ 1.7e-14 on the same cases (dev_gen.log, variant (b)). No angle reaches the block at the t-V optima.
    # fix10 (D2): the cut between the two routes is the midpoint of the widest gap of the sorted c inside MF_SINE_WINDOW =
    # [-0.9, -0.1] (window edges count as gap ends), not the fixed value -0.5: `near` is decided per eigenvector of S, and
    # a cluster of (near-)degenerate c straddling -0.5 was split, so the near block was not invariant under A and the
    # generator was wrong on that cluster (review9/t4c_gen: endpoint error 0.24–0.31 for pairs at 2π/3, 1.9e-6 at
    # 2π/3 ± 1e-10, wrong mf_angle_max). With ≤ n values in the window the gap is ≥ 0.8/(n+1) (2.8e-3 at n = 288), far
    # above the spread of a cluster. Both routes are well conditioned on the window: the cosine route needs √(1-c²) ≥
    # 0.44 (c ≥ -0.9), the sine route asin(sin δ) with sin δ ≤ sin(acos(0.1)) = 0.995 (derivative ≤ 10).
    near = c .< _mf_sine_cut(c)
    f = [near[j] ? 0.0 : (c[j] > 1 - 1e-14 ? 1.0 : acos(c[j]) / sqrt(1 - c[j]^2)) for j in eachindex(c)]
    Qv = F.vectors
    X = (Qv * Diagonal(f) * transpose(Qv)) * A ./ 2
    φmax = acos(minimum(c[.!near]; init = 1.0))
    Qm = zeros(size(W, 1), 0)
    if any(near)
        Qn = Qv[:, near]
        An = transpose(Qn) * A * Qn; An = (An .- transpose(An)) ./ 2
        Fa = eigen(Hermitian(im .* An))                              # eigenvalues σ = ±sin δ
        σ = Fa.values; Va = Fa.vectors
        big = abs.(σ) .>= MF_EXACT_FLIP_SIN
        if any(big)
            sδ = abs.(σ[big]); wgt = (π .- asin.(min.(sδ, 1.0))) ./ sδ   # φ/sin φ
            Xn = real.(-im .* (Va[:, big] * Diagonal(wgt .* σ[big]) * adjoint(Va[:, big])))   # = wgt(iA_n)·A_n
            X .+= (Qn * Xn * transpose(Qn)) ./ 2
            φmax = max(φmax, π - asin(min(minimum(sδ), 1.0)))
        end
        ns = count(.!big)
        if ns > 0
            Vs = Va[:, .!big]
            Qm = Qn * svd(hcat(real.(Vs), imag.(Vs))).U[:, 1:ns]      # real orthonormal basis of the exactly flipped block
            φmax = π
        end
    end
    if size(Qm, 2) >= 4
        B = transpose(Qm) * W * Qm; B = (B .- transpose(B)) ./ 2
        hm = transpose(Qm) * h * Qm; hm = (hm .- transpose(hm)) ./ 2
        Fb = eigen(Hermitian(im .* B))
        m2 = size(B, 1); m = m2 ÷ 2
        w = Fb.vectors[:, m2-m+1:m2]                                # eigenvalue +1 of iB
        w = w * eigen(Hermitian(adjoint(w) * (im .* hm) * w)).vectors   # ordered by level
        Ub = zeros(m2, m2)
        for k in 1:m
            Ub[:, 2k-1] .= sqrt(2) .* real.(w[:, k]); Ub[:, 2k] .= -sqrt(2) .* imag.(w[:, k])
        end
        K = zeros(m2, m2)
        for k in 1:2:m-1                                            # K = E + JEJ, E: a_k → a_l (body frame of B, J = J(+1))
            l = k + 1
            K[2l-1, 2k-1] = 1; K[2k-1, 2l-1] = -1
            K[2l, 2k] = -1; K[2k, 2l] = 1
        end
        X .+= (π / 2) .* (Qm * (Ub * K * transpose(Ub)) * transpose(Qm))
    end
    X = (X .- transpose(X)) ./ 2
    X = (X .+ W * X * W) ./ 2                                       # horizontal projection (round-off)
    return X, count(<(0), c) ÷ 2, φmax
end

# The test: largest decrease of the true energy E - E(e^{tX}Γe^{-tX}) over t ∈ MF_PATH_TS (t = 1: the sector ground state of h).
# Not evaluated (dE = 0, skipped) when the largest angle is ≤ MF_SKIP_ANGLE: then Γ is the ground state of its own h up to a
# rotation of that size, which the local tests (steepest descent, Newton, probe) already cover; at the t-V optima the angle is
# 3e-7–1e-6 (fix7/logs/d_a1_proto2.log), so the test adds no noisy evaluations there.
function _mean_field_consistency(Efun, Γ::AbstractMatrix{<:Real}, h::AbstractMatrix{<:Real}, E::Real)
    W = 2 .* Γ
    p = parity_W(W)
    Wt, lmin, nunres, pflip, fcost, okk = _mf_target(h, W, p)
    # fix8 (D3): with levels ≤ 8·eps·max λ present, a second target with every level classified by its computed sign
    # (tolz_factor = 0): it sees flips of modes whose level is below 8·eps·max λ but above the eigensolver's error
    # (review7/t20: 60 modes flipped at |ε| = 2e-15, kept by the first target, certified 2.9× resolvable above). Energy-gated
    # like the first; evaluated only when z > 0 (never at the t-V optima, z = 0 there). fix9 (D1): a target that is not pure
    # or not of the state's parity (`ok` of `_mf_target`) is not evaluated; it is counted in `n_failed`.
    targets = Any[]; nfail = 0
    okk ? push!(targets, (Wt, :kept)) : (nfail += 1)
    if nunres > 0
        Ws, _, _, _, _, oks = _mf_target(h, W, p; tolz_factor = 0)
        oks ? push!(targets, (Ws, :signed)) : (nfail += 1)
    end
    best, tb, Efull, Xb, nb = -Inf, 0.0, NaN, zeros(size(W)), 0.0
    nflip, φmax = 0, 0.0
    skipped = true; dE_signed = NaN
    for (k, (Wk, kind)) in enumerate(targets)
        X, nfk, φk = _mf_generator(W, Wk, h)
        kind === :kept && ((nflip, φmax) = (nfk, φk))
        nX = norm(X)
        (φk > MF_SKIP_ANGLE && nX > 0) || continue
        skipped = false
        F = eigen(Hermitian(im .* X))                               # e^{tX} = V e^{-itλ} V†
        bk, tk = -Inf, 0.0
        for t in MF_PATH_TS
            O = real.(F.vectors * Diagonal(cis.(-t .* F.values)) * adjoint(F.vectors))
            Γt = O * Γ * transpose(O)
            Et = Efun((Γt .- transpose(Γt)) ./ 2)
            t == 1 && kind === :kept && (Efull = Et - E)
            d = E - Et
            isfinite(d) && d > bk && ((bk, tk) = (d, t))
        end
        kind === :signed && (dE_signed = bk)
        bk > best && ((best, tb, Xb, nb) = (bk, tk, X, nX))
    end
    # a skipped test never yields a direction (fix8, D2: with floor_factor < 0 the skipped dE = 0 counted as an escape of length 0)
    skipped && ((best, tb, nb) = (0.0, 0.0, 0.0))
    return (; dE = best, X = nb > 0 ? Xb ./ nb : Xb, τ = tb * nb, path_norm = nb, flipped = nflip, angle_max = φmax,
            level_min = lmin, n_unresolved = nunres, parity_flip = pflip, skipped, dE_target = Efull, flip_cost = fcost,
            dE_signed, n_targets = length(targets), n_failed = nfail)
end

# fix7 (A3): realised decrease of the two-step path Γ → Γ_v = e^{τv}Γe^{-τv} (τ = the best point of the line-probe grid on the side σ
# of the unit soft vector v) → e^{αX_v}Γ_v e^{-αX_v} (X_v: Newton step of the full second-order model at Γ_v, α ∈ (1, ½, ¼); or an escape
# direction the CG at Γ_v found). Returns the largest decrease E - E(·) over Γ_v and the relaxed points, and the composite rotation R
# (Γ_end = R Γ Rᵀ, R = e^{αX_v}e^{τv}) that achieves it.
function _soft_valley(Efun, Gfun, Γ::AbstractMatrix{<:Real}, E::Real, v::AbstractMatrix{<:Real}, σ::Real, band::Real, resolvable::Real;
                      rtol::Real, maxiter::Integer, max_flat::Integer)
    σ = σ == 0 ? 1.0 : Float64(σ)
    best, τb = -Inf, 0.0
    for τ in FLOOR_PROBE_TAUS
        d = E - _rotated_energy(Efun, Γ, v, σ * τ)
        isfinite(d) && d > best && ((best, τb) = (d, σ * τ))
    end
    Rv = exp(τb .* v)
    Γv = Rv * Γ * transpose(Rv); Γv = (Γv .- transpose(Γv)) ./ 2
    Ev = Efun(Γv)
    Gv = Gfun(Γv)
    hessv, horv = _manifold_hessian(Gfun, Γv, Gv)
    ntv = _deflated_newton(hessv, horv, Γv * Gv - Gv * Γv, Efun, Γv, Ev, band, resolvable; rtol, maxiter, max_flat)
    dbest, Rbest = E - Ev, Rv
    if all(isfinite, ntv.X)
        for α in (1.0, 0.5, 0.25)
            RN = exp(α .* ntv.X)
            Γa = RN * Γv * transpose(RN)
            d = E - Efun((Γa .- transpose(Γa)) ./ 2)
            isfinite(d) && d > dbest && ((dbest, Rbest) = (d, RN * Rv))
        end
    end
    if ntv.escape !== nothing
        d = (E - Ev) + ntv.escape.dE
        d > dbest && ((dbest, Rbest) = (d, exp(ntv.escape.τ .* ntv.escape.X) * Rv))
    end
    return dbest, Rbest
end

# The floor test. Efun(Γ) = E, Gfun(Γ) = ∂E/∂Γ (affine), Escale = Σ|terms of E|.
# Returns (NamedTuple, Newton step X, escape step τX or nothing); see rounding_floor_test.
# fix6: (2) δE is measured before the probe (it sets the flat band the probe needs); it covers the measured
# evaluation noise (`noise_samples` model-subtracted rotations by τ = ±1e-8); the flat band is tied to δE
# (`band` below, reported as `flat_tol`); the curvature along the steepest-descent direction is ⟨dir,𝓗dir⟩
# (was a second difference at τ0, whose noise ~4δE/τ0² ≈ 1e-7 the old flat_tol hid); only a probe whose lowest
# Ritz value is resolved non-negative (or within the band) certifies; the CG cap scales with the dimension.
function _floor_core(Efun, Gfun, Γ::AbstractMatrix{<:Real}, Escale::Real; floor_factor::Real, τ0::Real,
                     cg_rtol::Real, cg_maxiter::Union{Nothing,Integer}, probe_steps::Int, probe_rtol::Real,
                     probe_sign_rtol::Real, probe_seed::Integer, max_flat::Int, noise_samples::Int)
    E = Efun(Γ)
    G = Gfun(Γ)
    C = G * Γ - Γ * G
    g = Γ * G - G * Γ                       # E(e^{τX}Γe^{-τX}) = E + τ⟨g,X⟩ + ½τ²⟨X,𝓗X⟩ + O(τ³) (X horizontal)
    s = norm(C)
    hess, hor = _manifold_hessian(Gfun, Γ, G)
    n = size(Γ, 1)
    dimh = (n ÷ 2) * (n ÷ 2 - 1)            # dimension of the horizontal space (X antisymmetric, XW = -WX)
    rng = Random.Xoshiro(probe_seed)
    A0 = randn(rng, n, n)
    X0 = hor(A0 .- transpose(A0))           # probe start vector (same as fix4/fix5)
    # (1) round-off δE (fix3, D2; fix6, D4): the largest of
    #   - eps × the magnitude of the summed terms (eps·Escale);
    #   - the change of E along a direction where the true change is negligible, |τ| ≤ 3e-13 (fix3);
    #   - (fix6) the measured evaluation noise: the RMS over `noise_samples` random horizontal unit X_k of
    #     E(e^{τX_k}Γe^{-τX_k}) - E - τ⟨g,X_k⟩ - ½τ²⟨X_k,𝓗X_k⟩ at τ = ±1e-8 (the true change minus this model is
    #     O(τ³) ≲ 1e-23; measured BigFloat check ≤ 7e-15 at L = 12, fix6/logs/noise_B_before.log). The old two
    #     terms missed it: rotations by τ ≤ 3e-13 leave most of the rounding pattern of E unchanged (std 6e-14 at
    #     L = 12 against 1.7e-13 for τ = 1e-8 or for freshly built trial frames), and the RMS is taken around the
    #     E of the point, so it also contains how far that E sits below typical evaluations of the same state, as far
    #     as that offset changes under the rotation (z ≈ -3 at the fix6–fix9 L = 12 stops; fix9, D2: fix6 read this as "the lowest of many noisy evaluations"; review8/t6b traces
    #     the systematic part to the sequential summation of the bond terms, see `optimize_gaussian_state`). Before fix6, at the
    #     stop of B L = 12 haar 65, δE = 8.1e-14 while evaluations of the same state scattered by 1.7e-13 (std)
    #     around a mean 5e-13 above it, so the Newton fallback could not resolve the predicted decrease 4.4δE and
    #     the label flipped to :linesearch (fix5/logs/b65_diag_fix5.log).
    #   fix10 (D1): with the compensated evaluator the τ = 1e-8 noise is ≈ 0.1–0.2·eps·Escale and δE = eps·Escale at the
    #   t-V optima; δE is no longer ≥ its fix5/fix9 value at the same point (the evaluator changed).
    dir = s > 0 ? C ./ s : (norm(X0) > 0 ? X0 ./ norm(X0) : X0)
    δE_sum = eps() * Escale
    δE_small = 0.0
    if norm(dir) > 0
        for t in (-3e-13, -1e-13, -3e-14, 3e-14, 1e-13, 3e-13)
            δE_small = max(δE_small, abs(_rotated_energy(Efun, Γ, dir, t) - E))
        end
    end
    #   - (fix10, D1) the same noise at a decorrelating step, τw = FLOOR_NOISE_TAU_WIDE = 1e-4: along the same X_k,
    #     D_k = E(τw) + E(-τw) - 2E - τw²⟨X_k,𝓗X_k⟩ (the odd orders cancel; the model remainder is τw⁴/12·∂⁴E ≲ 1e-17·∂⁴E),
    #     `dE_round_noise_wide` = RMS(D_k)/√3. If the errors of the three evaluations are independent with std σ and the
    #     point's own evaluation sits b off their mean, E[D²] = 6σ² + 4b², so this is ≥ the RMS error of a difference
    #     E(τ) - E (√(2σ² + b²)). The τ = 1e-8 rotations cannot see a rounding component that changes only when the
    #     terms move by more than their ulp (they share it with E): up to fix9 the sequential bond sum was such a
    #     frozen component (review9/t6_Uscan: an offset of -2.9 δE at U = 1e-8 that δE_noise did not contain).
    #     `dE_round_offset` = -mean(D_k)/2 (signed) estimates b: negative = E of the point sits below its neighbours.
    rngn = Random.Xoshiro(probe_seed + 1)
    acc = 0.0; nn = 0; hsb = 0.0
    accw = 0.0; sumw = 0.0; nw = 0
    τw = FLOOR_NOISE_TAU_WIDE
    if norm(X0) > 0
        for k in 1:noise_samples
            Ak = randn(rngn, n, n)
            Xk = hor(Ak .- transpose(Ak)); Xk ./= norm(Xk)
            τ = isodd(k) ? 1e-8 : -1e-8
            q = dot(Xk, hess(Xk))
            hsb = max(hsb, abs(q))
            d = _rotated_energy(Efun, Γ, Xk, τ) - E - τ * dot(g, Xk) - τ^2 / 2 * q
            isfinite(d) && (acc += d^2; nn += 1)
            dw = (_rotated_energy(Efun, Γ, Xk, τw) - E) + (_rotated_energy(Efun, Γ, Xk, -τw) - E) - τw^2 * q
            isfinite(dw) && (accw += dw^2; sumw += dw; nw += 1)
        end
    end
    δE_noise = nn > 0 ? sqrt(acc / nn) : 0.0
    δE_wide = nw > 0 ? sqrt(accw / (3nw)) : 0.0
    δE_offset = nw > 0 ? -sumw / (2nw) : 0.0
    δE = max(δE_sum, δE_small, δE_noise, δE_wide)
    resolvable = floor_factor * δE
    # (2) flat band (fix6, D2): a curvature |κ| ≤ band changes E by at most ½·band·τ² ≤ resolvable over the steps
    # the certificate considers (|τ| ≤ τmax = max FLOOR_PROBE_TAUS = 1 along a unit generator): band = 2·resolvable/τmax²,
    # but not below the round-off of a Hessian-vector product, λ_noise = 16·eps·√n·hs_b (hs_b = largest |⟨X_k,𝓗X_k⟩|
    # above; exactly flat directions compute as ±1e-15·hs, review5/t12.log). Was flat_rtol·hs = 1e-6·λmax(Ritz)
    # ≈ 3e-6: curvatures of 1e-9 counted as flat although they can lower E by 1e5·δE over τ ≤ 1.
    τmax = maximum(FLOOR_PROBE_TAUS)
    band = max(2 * resolvable / τmax^2, 16 * eps() * sqrt(n) * hsb)
    # (3) curvature probe (fix4; fix6): horizontal Lanczos on 𝓗 from X0 until its lowest Ritz pair is resolved
    # relative to its own value, |r| ≤ probe_sign_rtol·(|θ| + band) (and ≤ probe_rtol·hs as before), at most
    # probe_steps steps. Status: :negative (θ < -band: a Rayleigh quotient, so negative curvature beyond the band
    # exists, whatever the residual), :positive (θ > band, resolved), :flat (|θ| ≤ band, resolved), :unresolved
    # (cap or the basis spans the space without resolving θ; nothing is certified), :empty (no horizontal
    # space), :off (probe_steps = 0; nothing is certified).
    pr = (probe_steps > 0 && norm(X0) > 0) ?
         _lanczos_lowest(hess, hor, X0, probe_steps, probe_rtol; band, sign_rtol = probe_sign_rtol, dim = dimh) :
         (; λmin = NaN, λmax = NaN, vmin = X0 ./ max(norm(X0), floatmin()), steps = 0, residual = NaN,
          residual_abs = NaN, converged = norm(X0) == 0)
    probe_status = pr.steps == 0 ? (norm(X0) == 0 ? :empty : :off) :
                   pr.λmin < -band ? :negative : !pr.converged ? :unresolved : pr.λmin <= band ? :flat : :positive
    esc_X = nothing; esc_dE = -Inf; esc_τ = 0.0; esc_src = :none
    neg = probe_status === :negative
    # (4) the probe's direction of lowest curvature, if not resolved positive: true energy along it
    probe_dE = 0.0
    if pr.steps > 0 && pr.λmin <= band
        probe_dE, τp = _line_probe(Efun, Γ, pr.vmin, E)
        probe_dE > resolvable && ((esc_X, esc_dE, esc_τ, esc_src) = (pr.vmin, probe_dE, τp, :probe))
    end
    # (5) one exact line search along the steepest-descent geodesic: s²/(2κ), κ = ⟨dir,𝓗dir⟩ (fix6: exact
    # Hessian product instead of a second difference), or the true energy if κ ≤ band
    κ = NaN; dE_sd = 0.0
    if s > 0
        κ = dot(dir, hess(dir))
        if κ > band
            dE_sd = s^2 / (2κ)
        else
            dE_sd, τs = _line_probe(Efun, Γ, dir, E)
            dE_sd > max(resolvable, esc_dE) && ((esc_X, esc_dE, esc_τ, esc_src) = (dir, dE_sd, τs, :steepest))
        end
    end
    # (6) Newton decrement of the exact second-order model, flat directions (curvature ≤ band) deflated after a
    # true-energy line probe. CG cap (fix6, 5c): default max(2000, 4·dimh) (CG on an n-dimensional SPD system
    # needs ≤ n steps in exact arithmetic; the δ = 1e-6 lower state of fix4/d1_cap needed 2358 > 2000 for N = 36,
    # dimh = 1260); a capped CG is reported (`cg_capped`) and certifies nothing.
    cgmax = cg_maxiter === nothing ? max(2000, 4 * dimh) : Int(cg_maxiter)
    nt = _deflated_newton(hess, hor, g, Efun, Γ, E, band, resolvable;
                          rtol = cg_rtol, maxiter = cgmax, max_flat)
    nt.negative_curvature && (neg = true)
    if nt.escape !== nothing && nt.escape.dE > esc_dE
        esc_X, esc_dE, esc_τ, esc_src = nt.escape.X, nt.escape.dE, nt.escape.τ, :newton_cg
    end
    dE_step = all(isfinite, nt.X) ? E - _rotated_energy(Efun, Γ, nt.X, 1.0) : Inf
    # (7) fix7 (A1): mean-field consistency. True energy along the geodesic to the ground state of the point's own h in its
    # parity sector (`_mean_field_consistency`); a decrease > resolvable is an escape direction (source :mean_field).
    mf = _mean_field_consistency(Efun, Γ, G, E)
    if !mf.skipped && mf.τ > 0 && mf.dE > max(resolvable, esc_dE)
        esc_X, esc_dE, esc_τ, esc_src = mf.X, mf.dE, mf.τ, :mean_field
    end
    # (8) fix7 (A3): soft direction. At a near-flat point with a nonzero gradient (review6/t9, t12: λmin = +1.5e-10 at L = 6,
    # +1e-11 at L = 12) the model decrement ⟨g,v⟩²/2θ along the soft eigenvector v is large (2.4e-11, 1.7e-8) while the true
    # energy rises like τ⁴ along ±v and its largest decrease along the line within |τ| ≤ 1 is below resolvable (0.4×, 0.8×;
    # fix7/logs/d_a3_fix6code.log); the full Newton step raised E by 1.4e-3 and 1.6e2. With the valley path below, L = 6 is
    # certified (0.1–0.4×) and L = 12 is refused with an escape (1.1–1.6×: a point ≈ 1.45× resolvable lower exists there,
    # noise-averaged, so L = 12 was not a minimum to resolution but a threshold case; fix10: at the finer δE the L = 6 point is
    # refused too, :soft 1.08×, and the exact decrease along that direction is 1.01–1.08×, fix10/logs/final/x_d_shift_bf.log).
    # When everything else would certify, the model
    # decrement exceeds resolvable, the realised full step gives less than half of it, and v (the probe's resolved lowest Ritz
    # vector, θ > flat_tol) carries at least half of it: the true energy is probed along v for |τ| ≤ 1 (`_line_probe`) and along
    # the two-step valley path (`_soft_valley`). A resolvable decrease is an escape (source :soft; the optimiser takes it if it
    # stops at this point; fix8, D4: from the L = 12 point L-BFGS moves first and the run ends :saddle/:linesearch elsewhere).
    # Otherwise v is deflated, the Newton step is recomputed on its complement (exactly: v is an eigenvector to the probe's
    # residual) and the certificate uses that step and the true-energy decreases along v and the valley (`dE_soft`,
    # `dE_soft_valley`) instead of the model's. If v does not carry the decrement the point stays refused.
    dE_newton_model = nt.decrement; dE_sd_model = dE_sd; soft = false; soft_dE = 0.0; valley_dE = 0.0
    if nt.converged && esc_X === nothing && probe_status === :positive && !neg && nt.decrement > resolvable &&
       !(dE_step >= nt.decrement / 2)
        v = pr.vmin; gv = dot(g, v)
        if gv^2 / (2 * pr.λmin) >= nt.decrement / 2
            soft_dE, τv = _line_probe(Efun, Γ, v, E)
            # valley: the straight line along v misses the decrease that comes from relaxing the other directions on the way
            # (cubic coupling; review6 t12 L = 12: 0.8× resolvable along v, but ≈ 1.45× after relaxation, noise-averaged,
            # fix7/logs/d_a3b_*.log). So the best point Γ_v along v on its downhill side (sign -⟨g,v⟩) is relaxed by a Newton step
            # of the full second-order model at Γ_v (α = 1, ½, ¼), and the realised two-step decrease counts like a line probe.
            valley_dE, Rv = _soft_valley(Efun, Gfun, Γ, E, v, -sign(gv), band, resolvable; rtol = cg_rtol, maxiter = cgmax, max_flat)
            if max(soft_dE, valley_dE) > max(resolvable, esc_dE)
                if valley_dE > soft_dE
                    Zv = real.(log(Rv)); Zv = (Zv .- transpose(Zv)) ./ 2     # e^{Zv} = the two-step rotation (near the identity)
                    nZ = norm(Zv)
                    esc_X, esc_dE, esc_τ, esc_src = Zv ./ nZ, valley_dE, nZ, :soft
                else
                    esc_X, esc_dE, esc_τ, esc_src = v, soft_dE, τv, :soft
                end
            else
                soft = true
                nt = _deflated_newton(hess, hor, g, Efun, Γ, E, band, resolvable;
                                      rtol = cg_rtol, maxiter = cgmax, max_flat, Z0 = [Matrix{Float64}(v)])
                nt.negative_curvature && (neg = true)
                if nt.escape !== nothing && nt.escape.dE > esc_dE
                    esc_X, esc_dE, esc_τ, esc_src = nt.escape.X, nt.escape.dE, nt.escape.τ, :newton_cg
                end
                dE_step = all(isfinite, nt.X) ? E - _rotated_energy(Efun, Γ, nt.X, 1.0) : Inf
                # fix8 (soft branch): the steepest-descent model s²/(2κ) mixes in the deflated v (κ = ⟨d,𝓗d⟩ is ≈ θ when g ∥ v,
                # so the model kept a near-flat minimum with g ∥ v refused after v was deflated); like the κ ≤ band branch of (5),
                # the TRUE energy along d is probed instead (|τ| ≤ 1); a resolvable decrease is an escape (source :steepest).
                if s > 0 && κ > band
                    dE_sd, τs = _line_probe(Efun, Γ, dir, E)
                    dE_sd > max(resolvable, esc_dE) && ((esc_X, esc_dE, esc_τ, esc_src) = (dir, dE_sd, τs, :steepest))
                end
            end
        end
    end
    # fix8 (D2): an escape must be a real step that lowers E: dE > 0, τ ≠ 0, a nonzero direction (with floor_factor < 0 a
    # skipped mean-field test, dE = 0, τ = 0, was taken 43 times in a row; review7/t11_kw). floor_factor is validated > 0 too.
    if esc_X !== nothing && !(esc_dE > 0 && isfinite(esc_τ) && esc_τ != 0 && norm(esc_X) > 0)
        esc_X, esc_dE, esc_τ, esc_src = nothing, -Inf, 0.0, :none
    end
    # certify only with a probe resolved non-negative (or empty space), no curvature below -band anywhere
    # (fix6: a resolved negative curvature without a resolvable decrease along it was certified before), no
    # escape direction (fix7: including the mean-field path), CG converged on the complement of the flat (and soft) directions
    # fix10 (S1): and no mean-field target dropped by its purity/parity check (`mf_n_failed` = 0): with a dropped target the
    # mean-field test did not run in full (fix9 certified even when every target failed and none was evaluated).
    ok = nt.converged && esc_X === nothing && probe_status in (:positive, :flat, :empty) && !neg && mf.n_failed == 0
    dE_star = ok ? max(nt.decrement, dE_step, dE_sd, nt.flat_dE, probe_dE, soft_dE, valley_dE) : Inf
    fl = (; stationarity = s, kappa = κ, dE_sd, dE_sd_model, dE_newton = nt.decrement, dE_newton_step = dE_step,
          dE_newton_model, soft_deflated = soft, dE_soft = soft_dE, dE_soft_valley = valley_dE,
          newton_norm = norm(nt.X), cg_iterations = nt.iterations, cg_converged = nt.converged,
          cg_capped = nt.capped, cg_maxiter = cgmax, flat_capped = nt.flat_capped,
          negative_curvature = neg, dE_star, dE_round = δE, dE_round_sum = δE_sum, dE_round_small = δE_small,
          dE_round_noise = δE_noise, dE_round_noise_wide = δE_wide, dE_round_offset = δE_offset,
          at_floor = ok && dE_star <= resolvable,
          lambda_min = pr.λmin, lambda_max = pr.λmax, probe_steps = pr.steps,
          probe_converged = pr.converged, probe_residual = pr.residual, probe_residual_abs = pr.residual_abs,
          probe_status, flat_tol = band, n_flat = nt.n_flat,
          dE_flat = nt.flat_dE, dE_probe = probe_dE, escape = esc_X !== nothing, escape_dE = esc_dE,
          escape_tau = esc_τ, escape_source = esc_src, E_scale = Escale,
          mf_dE = mf.dE, mf_dE_target = mf.dE_target, mf_tau = mf.τ, mf_path_norm = mf.path_norm, mf_flipped = mf.flipped,
          mf_angle_max = mf.angle_max, mf_level_min = mf.level_min, mf_n_unresolved = mf.n_unresolved,
          mf_parity_flip = mf.parity_flip, mf_skipped = mf.skipped, mf_flip_cost = mf.flip_cost, mf_dE_signed = mf.dE_signed,
          mf_n_targets = mf.n_targets, mf_n_failed = mf.n_failed)
    return fl, nt.X, (esc_X === nothing ? nothing : esc_τ .* esc_X)
end


# fix3 (D2): magnitude of the summed terms of the energy at W = 2Γ, every correlator counted by the
# magnitudes of its summands (C = (2I - iW₁₁ - W₁₂ + W₂₁ - iW₂₂)/4, F = (-iW₁₁ - W₁₂ - W₂₁ + iW₂₂)/4).
# eps()·this is the round-off scale of E; it does not shrink when the terms cancel (E ≈ 0, e.g. near
# the vacuum, where C_aa = (2 - W₁₂ + W₂₁)/4 is itself a cancellation), unlike eps·|E|.
function _energy_term_scale(H::GaussianEnergyHamiltonian, W::AbstractMatrix{<:Real})
    A = abs.(W)
    Wm = A[1:2:end, 1:2:end] .+ A[1:2:end, 2:2:end] .+ A[2:2:end, 1:2:end] .+ A[2:2:end, 2:2:end]
    N = size(Wm, 1)
    Cm = (Matrix(2.0I, N, N) .+ Wm) ./ 4
    Fm = Wm ./ 4
    # fix7 (A7): the constant is not counted (it cancels in every difference the floor test forms; was + |H.constant|)
    sc = sum(abs.(H.T) .* Cm) + sum(abs.(H.D) .* transpose(Fm))
    for (a, b, V) in H.bonds
        sc += abs(V) * (Cm[a, a] * Cm[b, b] + Cm[a, b]^2 + Fm[a, b]^2)
    end
    return sc
end

"""
    rounding_floor_test(H, Γ; floor_factor=4.0, cg_rtol=1e-8, cg_maxiter=nothing, probe_steps=1000, probe_rtol=1e-8,
                        probe_sign_rtol=0.1, probe_seed=20261117, max_flat=64, noise_samples=8, τ0=1e-3) -> NamedTuple

Is Γ a local minimum *to the resolution of the energy* on the manifold of pure Gaussian states — per direction, within steps
|τ| ≤ 1 along a unit generator, plus (fix7) the mean-field consistency test along the geodesic to the ground state of the
point's own h? (Not: over every path. Sub-band curvature that the one-body spectrum does not show can add up along longer
paths; its size is given at the end, "What it cannot see". Also not, in a quartic (soft-mode) valley: (i) below is a
statement about the quadratic model, and the true energy along a soft direction is line-probed only when the model
decrement already exceeds resolvable, so a certified point can lie up to ~1.3× resolvable above a point a short step
|τ| ~ 1e-3 away along a soft direction; review10/t6_quartic.log, t9a_cdw_more.log: π-flux t-V at the CDW instability
U ≈ U_c, L = 4 and 6, measured 1.10–1.30× resolvable, estimated ≤ ~1.6× for flatter power laws.)
Chart Γ(X) = e^X Γ e^{-X} on horizontal X (see `manifold_newton`): E(Γ(X)) = E + ⟨g,X⟩ + ½⟨X,𝓗X⟩ + O(X³),
g = [Γ,h] (h = ∂E/∂Γ), s = ‖g‖_F = ‖[h,Γ]‖_F; "resolvable" means larger than floor_factor·δE.
- `dE_round` = δE, the resolution of the energy: the largest of eps·`E_scale` (`dE_round_sum`; `E_scale` = Σ|terms|
  of the Wick energy with the correlators expanded in W, `_energy_term_scale`, fix3), the change of E along the
  steepest-descent direction (the start direction of the probe if s = 0) for |τ| ≤ 3e-13 (`dE_round_small`, fix3; at a non-stationary point this is the first-order change s·τ, not noise —
  δE up to 3.4e-12 at Haar states, review10/t9b_misc.log — which only affects what is reported there, since dE_sd
  refuses such points anyway),
  (fix6) the measured evaluation noise `dE_round_noise`: the RMS over `noise_samples` random horizontal unit
  directions X_k of E(e^{τX_k}Γe^{-τX_k}) - E - τ⟨g,X_k⟩ - ½τ²⟨X_k,𝓗X_k⟩, τ = ±1e-8 (the remainder of the model is
  O(τ³)), and (fix10, D1) the same noise at a decorrelating step τw = 1e-4 along the same X_k, `dE_round_noise_wide` =
  RMS(D_k)/√3, D_k = E(τw) + E(-τw) - 2E - τw²⟨X_k,𝓗X_k⟩ (odd orders cancel; remainder τw⁴/12·∂⁴E ≲ 1e-17·∂⁴E). With
  independent errors of std σ and the point's own evaluation b off its neighbours, E[D²] = 6σ² + 4b², so this is at least
  the RMS error of a difference E(τ) - E; `dE_round_offset` = -mean(D_k)/2 estimates b (negative: E of the point sits below
  its neighbours). Why the wide term: a rotation by τ = 1e-8 moves each term of E by less than its ulp, so a rounding
  pattern that changes only with larger moves is shared by E and the rotated E and cancels in the τ = 1e-8 noise. Up to
  fix9 the sequential bond sum was such a frozen component (review9/t6_Uscan: -2.9 δE at U = 1e-8). Check (fix10/logs/final/
  x_d_frozen.log, the fix10 floor test run with the fix9 evaluator on the fix9 zero-flux U = 1e-8 ends): dE_round_noise
  6.0–9.0e-15 while dE_round_noise_wide = 1.7–4.7e-14 and dE_round_offset = -1.4 … -4.0e-14, against the BigFloat offset of
  the point from its neighbours -1.3 … -4.3e-14 (π-flux L = 12 haar 1: offset -5.5e-13 against BigFloat -5.2e-13). With the
  fix10 evaluator at the same points: wide 1.4–2.5e-15, |offset| ≤ 2e-15 (L = 12: 1.5e-14, -1.1e-14), δE = eps·E_scale.
  Rotations by τ ≤ 3e-13 (fix5) and τ = 1e-8 (fix6) underestimated the fix5–fix9 noise for the same reason (std 6e-14
  against 1.7e-13 at L = 12, fix6/logs/noise_B_before.log); fix9 (D2) traced the low bias to the sequential bond sum,
  fix10 removed it (see `optimize_gaussian_state`). The terms are taken as a max; δE is not ≥ its fix5–fix9 value at the
  same point any more, because the evaluator changed: at the reference optima it is now eps·E_scale, L = 6: 1.88e-14,
  L = 8: 3.46e-14, L = 10: 5.52e-14, L = 12: 8.06e-14 (all 28 + 48 L = 12 optima; the measured terms are ≤ 0.2–0.4 of it:
  noise and wide ≈ 1.4e-14 at L = 12), i.e. resolvable = 4δE ≈ 3.2e-13 = 2.2e-15 per site at L = 12 (fix9: δE 2.3e-13 –
  6.4e-13). Against BigFloat the fix10 evaluation error is ≤ 0.26·eps·E_scale at the optima and their neighbours, so a
  difference of two evaluations is off by ≤ ~0.5 δE there; along random lines at the zero-flux ends Float64 and exact
  differences agree to 1.6 δE, of which ≤ 0.32 δE per evaluation is the evaluator and up to 1.15 δE the round-off of the
  test harness's Float64 rotation (fix10/logs/final/r9old_t3_diff.log, r9_t3_diff_newends.log, x_d_split.log, x_d_split2.log). Cost: 16 more energy evaluations per test (2 per noise sample), +0.2 s at L = 12
  (floor test 2.1 → 2.3 s at the same points, BLAS 1, fix10/logs/final/x_cost_fix9.log, x_cost_fix10.log).
- `flat_tol` = the flat band (fix6, D2): 2·floor_factor·δE/τmax² (τmax = 1, the largest step of the line probes along
  a unit generator), so a curvature |κ| ≤ flat_tol changes E by at most floor_factor·δE (second order) over every
  step the certificate considers; floored at the round-off of a Hessian-vector product, 16·eps·√(2N)·max|⟨X_k,𝓗X_k⟩|.
  (Before fix6: flat_rtol·hs = 1e-6·λmax ≈ 3e-6, independent of δE: curvatures of 1e-9 counted as flat although they
  can lower E by 1e5·δE.)
- Curvature probe (fix3, D1; fix4; fix6, D1): Lanczos on 𝓗 restricted to the horizontal space from ONE random
  horizontal start vector (seed `probe_seed`), every basis vector re-projected and fully re-orthogonalised. It stops
  when the residual of its lowest Ritz pair is small relative to the Ritz value itself; the test is applied, and
  reported, with θ = ⟨v,𝓗v⟩ (the Rayleigh quotient of the returned unit vector v) and the explicit residual
  r = ‖𝓗v - θv‖: r ≤ min(10·probe_rtol·hs, probe_sign_rtol·m(θ)), m(θ) = θ + flat_tol for θ ≥ -flat_tol (|θ| + flat_tol
  below; hs = max|Ritz value|), and (fix7, A2) r ≤ probe_sign_rtol·m(θ) alone when the whole Ritz spectrum lies inside the
  band (hs ≤ flat_tol: the relative part asked for r ≲ 1e-23 at hs ≈ 1e-16 and an exactly flat orbit ended :unresolved);
  at most `probe_steps` steps. `probe_status`:
  :positive (θ > flat_tol, resolved), :flat (|θ| ≤ flat_tol, resolved), :negative (θ < -flat_tol: θ is a Rayleigh
  quotient, so an eigenvalue below -flat_tol exists, at any residual), :unresolved (the explicit residual r does not
  resolve θ, whether the iteration stopped at `probe_steps` or exhausted the space), :empty (no horizontal space), :off
  (probe_steps = 0). Only :positive, :flat and :empty can certify; :unresolved is the honest "cannot tell" and certifies
  nothing. (fix7, A6: the iteration stops at the residual estimate β_k|y_k| ≤ min(probe_rtol·hs, ½probe_sign_rtol·m(θ)), the
  status uses the explicit r with the 10× looser relative part, so a probe that reaches its `probe_steps` cap without
  meeting the stop test can still be resolved and certify — review6/t14: L = 12 at 34 steps, r = 1.2e-7. That is
  intended: the Kahan bound and the weight bound below hold for whatever residual the returned vector has, and the
  sign part, which is what excludes hidden negative curvature, is the same or stricter in the stop test. A probe that
  hits its cap WITHOUT resolving θ certifies nothing.) If θ ≤ flat_tol the true
  energy is probed along v (τ ∈ ±10^(-4:0.25:0), `dE_probe`); a resolvable decrease is an escape direction.
  Reported: `lambda_min` = θ, `lambda_max` (largest Ritz value: a lower bound of λmax), `probe_steps`,
  `probe_residual` (r/hs), `probe_residual_abs` (r), `probe_converged`.
  What a resolved θ means (Kahan/Weinstein): SOME eigenvalue of 𝓗 lies in [θ - r, θ + r]; it is NOT a bound on the
  smallest eigenvalue. What the relative test adds: if v has weight w on an eigenvector with eigenvalue λ < -flat_tol,
  then r ≥ √w·(θ - λ) > √w·(θ + flat_tol) = √w·m(θ) (θ ≥ -flat_tol), so w < probe_sign_rtol² = 1e-2: an unresolved
  weighted mean of a cluster that holds a resolvably negative eigenvalue with weight ≥ 1% is not accepted (the
  margin m(θ) shrinks to 0 as θ → -flat_tol, so a slightly negative θ needs a correspondingly smaller residual).
  (Before fix6 the stop was r ≤ probe_rtol·hs ≈ 3e-8
  alone: for a cluster of eigenvalues of both signs narrower than that, Lanczos stopped after ~17 steps with θ = the
  cluster mean, +2.4e-9 where the dense λmin is -2.5e-9, r/θ = 1–1e4, and the saddle was certified; review5/t3_cert.jl,
  fix6/logs/branch_check_before.log.) Still possible: an eigenvector (nearly) orthogonal to the Krylov space (start
  weight ≈ 0) is missed by single-vector Lanczos; a negative eigenvalue with weight < 1% in v is not excluded by the
  residual. At the t-V optima (λmin 0.24–0.074, L = 6–12) the probe converges in 27–36 steps as in fix4/fix5 (the
  relative part of the test does not bind there); true minima whose low spectrum the probe cannot resolve within
  `probe_steps` (e.g. a log-spaced spectrum ε ∈ [1e-6, 1] at N = 40) end :unresolved.
- `dE_sd` = s²/(2κ), κ = ⟨d,𝓗d⟩ along the unit steepest-descent direction d (fix6: exact Hessian product; was a
  second difference at τ0, whose round-off ~4δE/τ0² ≈ 1e-7 only the old flat_tol hid; `τ0` is no longer used), the
  decrease of one exact line search along it; if κ ≤ flat_tol, or (fix8) after a soft deflation, the true energy is probed
  instead (`dE_sd_model` = the value before a soft deflation: s²/(2κ), or the line probe if κ ≤ flat_tol).
- `dE_newton`: the decrease ½gᵀ𝓗⁻¹g of the second-order model (CG, exact Hessian-vector products). A CG direction p
  with pᵀ𝓗p ≤ flat_tol‖p‖² is tested on the true energy (escape if E drops resolvably, else deflated, `n_flat`,
  at most `max_flat`: `flat_capped`). `dE_flat`, `dE_newton_step` = E - E(e^X Γ e^{-X}) at the CG solution X.
  CG cap (fix6, 5c): `cg_maxiter` = nothing → max(2000, 4·N(N-1)) (N(N-1) = dimension of the horizontal space;
  the fixed 2000 was hit at δ = 1e-6 in fix4/d1_cap, N = 36, which needs 2358); `cg_capped` = the cap was reached
  (nothing is certified then), `cg_maxiter` = the cap used. Cost: at the t-V optima CG takes 21–33 products; one
  product costs 13 ms at L = 12, so the default cap (82368 at L = 12) bounds a pathological CG at ≈ 18 min; a probe
  that runs to its 1000-step cap costs ≈ 0.3 s/step and ≈ 660 MB of basis at L = 12 (fix6/logs/after/fx_extra_checks.log).
  fix7 (A2): once the deflated directions hold the right-hand side to CG's tolerance (‖remnant‖ ≤ cg_rtol·‖b‖), CG is
  converged (was: only an exactly zero remnant; a round-off remnant 6e-33 gave `flat_capped`, N = 2 even t-V sector).
- Soft direction (fix7, A3): the second-order model can predict a large decrease along a soft eigenvector v (curvature θ
  just above flat_tol, nonzero ⟨g,v⟩: decrement ⟨g,v⟩²/2θ at a step ⟨g,v⟩/θ) that the true energy does not have — at the
  shifted t-V points of review6 (θ = 1.5e-10 at L = 6, 1e-11 at L = 12) E rises like τ⁴ along ±v, the model said 2.4e-11
  and 1.7e-8, the full Newton step raised E by 1.4e-3 and 1.6e2, and the largest true decrease along ±v for |τ| ≤ 1 is
  0.4× and 0.8× resolvable (fix7/logs/d_a3_fix6code.log). Before fix7 both were refused on the model decrement. Now L = 6
  is certified (a true minimum to resolution: line 0.1×, valley 0.1–0.4×) and L = 12 is refused with an escape (valley
  1.1–1.6× over 4 probe seeds; a point ≈ 1.45× resolvable lower exists, noise-averaged: a threshold case, not a minimum
  to resolution). fix8 (D4), what the optimiser does with it: nothing, unless it stops at that point. Started at Γ*, L-BFGS
  first finds small decreases (1.1e-13), and at the point where its line search fails the floor test finds a :newton_cg
  escape of exactly 1.00× resolvable that the escape step does not realise by more than floor_factor·δE: the run ends
  :saddle (BLAS 4) or :linesearch (BLAS 1, 2) at E(Γ*) - 3e-13 … -4.5e-13, i.e. not certified, label not reproducible
  across BLAS thread counts (review7/t20, t22; fix7/logs/after/f7_d_a3b.log); with gtol = 1e-6 the gradient exit runs the
  test at Γ* and the :soft escape is taken. fix10 (finer δE): the L = 12 runs from Γ* take an escape and end certified
  1.8e-12 below E(Γ*) (fix10/logs/final/r7_t22_soft_saddle.log, f7_repro7_after.log), and the L = 6 point is refused with
  a :soft escape of 1.08× (exact decrease 1.01–1.08×, below). When everything else would certify, dE_newton > resolvable, the realised full step gives less than
  half of it and the probe's (resolved, θ > flat_tol) vector v carries at least half of it, the true energy is probed
  along v for |τ| ≤ 1 (`dE_soft`) and along the two-step "valley" path: the best grid point along v on its downhill side
  (sign -⟨g,v⟩), then a Newton step of the full second-order model there (α = 1, ½, ¼; `dE_soft_valley`, realised
  energies). The straight line alone misses the decrease that relaxing the other directions on the way gives: at the
  L = 12 case the line shows 0.6–0.8× resolvable, but the reachable point is ≈ 1.45× resolvable lower (noise-averaged,
  fix7/logs/d_a3b_*.log). A resolvable decrease of either is an escape (`escape_source = :soft`; for the valley the
  composite rotation, e^{τX} = e^{αX_v}e^{τ_v v}); otherwise v is deflated, the Newton step is recomputed on the complement
  of v (exact: v is an eigenvector to the probe's residual), `dE_newton` and `dE_newton_step` refer to that step,
  `dE_newton_model` keeps the undeflated model decrement, `soft_deflated = true`, and dE_soft, dE_soft_valley enter
  dE_star. If v does not carry the decrement the point stays refused. fix8: after the deflation `dE_sd` is the true-energy
  decrease along the steepest-descent direction d for |τ| ≤ 1 (`_line_probe`; a resolvable one is an escape, :steepest),
  not the model s²/(2κ), which contains the deflated v (κ = ⟨d,𝓗d⟩ ≈ θ when g ∥ v); `dE_sd_model` keeps the model value.
  Constructed case (fix8/d_gv.jl: the review6 L = 6 shifted point after one Newton step on the complement of v, ‖g‖ 8.5e-11,
  cos(g,v) = 1.0000, true E 3.7e-15 below E(Γ*)): fix7 refused it on dE_sd = 64× resolvable (the model); now dE_sd is the
  true decrease, 0.5–0.9×, and the point is a threshold case on the TRUE energy: over 5 probe seeds 3 certify (dE* 0.70–
  0.78× resolvable) and 2 refuse with a :soft valley escape of 1.06–1.08× (fix8/logs/dev_gv_{before,after}.log,
  extra8.log). fix10 (finer δE, 1.80e-14 instead of 2.1–3.8e-14 there): all 5 seeds refuse with a :soft escape, dE_soft
  0.99×, valley 1.09× resolvable (fix10/logs/final/r7_d_extra8.log, r7_d_gv_test_after.log), and that is right on the
  true energy: the point Γp - 1e-3·v lies 7.1e-14 = 0.99× resolvable below Γp (BigFloat, r7_d_gv_test_after.log), and the
  optimiser runs of review7/t16 (12 Haar starts each at the L = 6 shifted models λmin(Γ*) = 1e-8 … 1e-12, Γ* only
  stationary to ‖g‖ ~ 1e-10) all end certified, 0.2–1.1× resolvable BELOW E(Γ*)
  (BigFloat; fix9: up to 0.86× above; fix10/logs/final/r7_t16_soft_seeds.log). The same holds at Γ* itself
  (review6 t9_shift / t15b (E), λmin = +1e-10: refused with a :soft escape of 7.8e-14 ≈ 1.08× resolvable, the optimiser
  then ends certified): along that escape direction the exact (BigFloat) decrease is 7.2–7.8e-14 = 1.01–1.08× resolvable,
  at Γ* and at the optimiser's re-purified start alike (fix10/logs/final/x_d_shift_bf.log). Limitation (fix10): the
  same decrease exists at λmin = +1e-13 (the shift changes it by < 1e-16), and there the point is refused, correctly, but
  without an escape: θ = 1e-13 lies inside the flat band (1.4e-13) so the probe status is :flat and the soft branch (which
  needs :positive) is not entered, while CG does not deflate the direction (n_flat 0) and the Newton model decrement is
  ≈ 5e5× resolvable; the optimiser then ends :linesearch at Γ* (review6 t9_shift δ = +1e-13, f7 repro7 A3; fix9 certified
  the point at its 4× coarser resolution). The points displaced along
  v by ±3e-3 … ±0.1 (10× to 2e7× resolvable above; there cos(g,v) ≤ 0.24 and the soft branch is not entered) stay refused.
- Mean-field consistency (fix7, A1; `_mean_field_consistency`): the ground state Γ_t of the point's own HFB matrix
  h = ∂E/∂Γ in the parity sector of Γ (W_t = -polar(h) = -2 Im P₊(ih), levels = eigenvalues λ > 0 of ih, flipping a mode
  costs 2λ of one-body energy; wrong parity, fix8 (D1): the mode of W_t whose flip costs least, 2u†(ih)u, among ALL its
  modes, resolved and unresolved, is flipped — fix7 took the lowest resolved level, which with a zero level present left
  W_t 2λ_min above the sector minimum: review7/t23 (a), one level a = 6e-14 … 1.4e-13 in its upper state and one exact
  zero level, was certified 1.4–2.4× resolvable above the sector minimum; now refused with a :mean_field escape and the
  optimiser converges to within 0.0–0.7× resolvable of it; t23 (b), 59 flips + a zero level, ended :linesearch through
  64 deflations in 29 s, now :converged in 1 escape, 1.6 s, fix8/logs/dev1_t23_final8.log) and the geodesic e^{tX}Γe^{-tX} from Γ (t = 0) to
  Γ_t (t = 1; X horizontal, built from M = -W_t·W, flipped modes paired by level). The true energy is evaluated at
  t = 1/16, 2/16, …, 1 (`mf_dE` = largest decrease, `mf_dE_target` = E(Γ_t) - E); a decrease > resolvable is an escape
  (`escape_source = :mean_field`, `escape_tau` = t·‖X‖_F along the unit generator). One-sided: it can refuse, never
  certify; energy-gated: at a point that is not the ground state of its own h (odd-parity optima, interacting systems
  without aufbau) nothing happens unless E really drops. Skipped (no evaluations, `mf_skipped`) when the largest angle
  between the modes of Γ and Γ_t is ≤ 1e-3 (`mf_angle_max`; 3e-7 – 1e-6 at the t-V optima): then the path is a small
  rotation the local tests cover. Levels λ ≤ tolz = 8·eps·max λ (`mf_n_unresolved` = z of them) keep the occupation of
  Γ in the first target. fix8 (D3): if z > 0 a second target sets every level by its computed sign (`mf_dE_signed`; the
  larger decrease counts). fix9 (D1): both targets are built with the small levels of h (≤ 64·eps·max λ, and any joined to
  them by gaps ≤ that) as one real block (`_mf_target`), so they are pure and of the state's parity by construction; each
  is also checked (pure to 1e-8, right parity) and not used if it fails (`mf_n_failed`; the check held in every draw and
  case of fix9/logs/final/dev_d_t3.log, and mf_n_failed = 0 in dev_d_d3_final.log). fix10 (S1): a point with a dropped target
  (`mf_n_failed` > 0) is not certified (at_floor = false; fix9 certified it, also when every target failed and none was
  evaluated); the optimiser then continues as at any uncertified point (forced test, every target reported failed: the L = 6
  optimum is refused, and a run from a Haar start ends :linesearch, converged = false; fix10/logs/final/x_d_s1.log). fix8 built
  them from the individual eigenvectors, which for (numerically) exact zero levels are an arbitrary basis of a degenerate
  null space: the signed target was impure in 573 and of the wrong parity in 195 of 2944 random draws with tiny levels,
  the kept one in 17 / 1 (review8/t3d); exact zero levels are computed at up to 17.6·eps·max λ (review8/t3f), above tolz,
  so z can undercount them — the block covers them anyway. Now 0 / 0 for both (fix9/logs/final/r8_t3d_mftarget_bf.log; also 6000
  draws with exact zero levels and the edge cases h ≡ 0, all levels zero, an exactly zero sub-block, odd N, fix9/logs/
  final/dev_d_t3.log), with the target's linear form Σ h_ab Γ_ab at most 1.2e-14 above the brute-force sector minimum (t3d)
  and 4.2e-14 above on the exact-zero draws; deviations of that size and of either sign occur with fix8 too (round-off of
  the pure target, purity ~1e-13 there; fix9/logs/dev_t3x_{before,dev}.log). What stays invisible,
  honestly: neither target can sign-resolve a level below the eigensolver's error (a few eps·max λ; exact zeros up to
  17.6); a state that differs from the h ground state by k flips of such modes lies up to Σ 2λ_k above it, ≤ 2k·c·eps·max λ
  with c up to ~20, and for the first target alone ≤ 2·Σ(kept levels) ≤ 2k·(max(tolz, tolp) + (k-1)·tolp), k kept levels,
  tolp = 64·eps·(largest level of the block) ≤ 64·eps·max λ (fix10, D3: the kept sub-block is the levels ≤ max(tolz, tolp) of
  the compressed block, extended only across gaps ≤ tolp; when the block holds only levels ≲ 64·eps·max λ, tolp ≲ 1e-27·max λ
  and this is 2·Σ(levels ≤ tolz) ≤ 2z·tolz), plus the round-off of building the target: with the target made pure in
  BigFloat its linear form is ≤ 2·Σ(levels ≤ tolz) + 3.9·eps·max λ above the sector minimum (review10 correction: in general the bound is
  2·Σ(the k lowest levels of h, k = kept count) + 6.5·eps·max λ, review10/t4e_kept.log, t10_follow.log; the kept count
  comes from the compressed block, whose levels can fall ≤ tolz while those of h lie just above, so k can exceed
  z = `mf_n_unresolved`, and with z = 0 the signed target is then not built although levels are kept; measured against
  2·Σ(levels ≤ tolz) the excess is then up to ~16·eps·max λ larger, at most 2e-14 in absolute terms for N ≤ 24) on ladders spaced 0.25–2 tolz,
  levels at tolz·(1 ± 1e-3) and tolz·(0.9, 1.1, 2) and exact zeros (2000 draws, fix10/logs/final/x_d_kept2.log); the Float64
  targets themselves are pure only to ≤ 1.7e-13 on such spectra, which moves their linear form by up to ~170·eps·max λ either
  way (the signed target, which keeps nothing, -120 … +150), as with fix9 (see above). fix9 extended the kept sub-block
  across gaps ≤ tolz, so a ladder of levels spaced ≤ tolz was kept to its top: on review9/t4d_kept (levels 2e-15·(0:9) +
  bulk, N = 12, 200 draws) the kept target lay up to 9.86e-14 above the sector minimum against 2z·tolz = 8.3e-15; fix10:
  ≤ 3.4e-15 in BigFloat-evaluated linear form (≤ 3.55e-15 in Float64), worst draw z = 1, 2z·tolz = 2.9e-15, its kept level
  6.7e-17 — the rest is the round-off of building the target (the signed target of the same draws: -1.0e-15 … +0.9e-15;
  fix10/logs/final/r9_t4d_kept.log, x_d_kept.log). That is a count × level bound, not a per-point constant: at
  L = 12 (max λ = 1.70, tolz = 3.0e-15, 2·tolz = 6.1e-15 per mode) and δE = 8.06e-14 at the L = 12 optima with the fix10
  evaluator (resolvable 3.2e-13), the first-target bound exceeds resolvable from z ≈ 53 such modes on (fix9: from z ≈ 117,
  at the smallest fix9 δE 1.77e-13; fix7 stated "≤ 8.6e-13 for all 144 modes, below the smallest resolvable value (9e-13)":
  wrong). At the 83 saved t-V optima (L = 6–12) z = 0 (lowest level 0.23–0.43, fix8/logs/dev_levels.log), so the
  remainder there is 0. Measured with the fix9 code on the review7/t20 construction (m modes in their upper state at level
  |ε|, 0–4 exact zero levels, 20 bulk; "excess" = BigFloat E minus that of the constructed ground state Γgs, i.e. relative
  to Γgs, which at this resolution is itself only known to within about half a resolvable: pure targets of the computed
  h lie between 0.46× below and 0.57× above it, fix9/logs/final/dev_d_d3_final.log; review7/t20, fix8 d_unres and
  extra8, review8/t5, t5b, t5c, t9 (i) as rerun in fix9/logs/final/): every row whose excess is above resolvable is
  refused — m = 59–61, |ε| = 2e-15 (2.7–3.2×, 92 distinct rows), 1e-15 (1.34–1.50×, 6 distinct rows, among them the
  review8/t5 kz = 2 seed 1 case that fix8 certified at 1.40× under 4 probe seeds and whose optimiser run ended :converged
  1.42× above: now mf_dE 1.53×, refused under the same 4 seeds, the optimiser ends 0.07× above) and 1e-14 (13.6–16.0×,
  12 rows); m = 200, |ε| = 5e-16 (1.58×) — and the optimiser then ends within 0.22× resolvable of Γgs; the rows below
  resolvable are certified (m = 60: |ε| ≤ 5e-16, 0.15–0.75×; m = 200: 3e-16 … 1e-16, 0.30–0.92×). fix10 rerun of the same
  constructions (fix10/logs/final/): the resolvable there is set by eps·E_scale in both versions, so the rows and verdicts are
  the same (m = 59–61, 2e-15: 2.7–3.2×; 1e-15: 1.34–1.50×; 1e-14: 13.6–16.0×, all refused, the optimiser then ends within
  0.07× of Γgs; m = 60, |ε| ≤ 5e-16 certified at 0.15–0.75×), except the threshold row m = 200, |ε| = 3e-16 (excess 0.92×):
  its signed-target path now drops by 1.01× resolvable, so the floor test refuses it, while the optimiser started there (from
  the re-purified frame of the same state) stops at once, certified, 0.91× above Γgs (r7_d_extra8.log). That is what these
  constructions showed, not a guarantee: the count × level bound above is the limit, and rows within a few δE of
  resolvable can go either way (with the fix9 evaluator the evaluations scattered by about δE = resolvable/4; fix10: by
  ≲ 0.2 δE). fix8's shortfall at 1e-15 had
  two parts: the signed target, built from the individual eigenvectors, lay 0.25× resolvable above Γgs in that case (the
  fix9 targets of the six 1e-15 cases: -0.46× … +0.57×), and the geodesic did not reach it (endpoint error 2–8e-12 from
  angles just outside the fix8 sine block, its end 0.1–0.7× resolvable off in energy; fixed in `_mf_generator`, fix9). Reported: `mf_flipped` (modes whose angle exceeds π/2), `mf_level_min` (lowest
  level above tolz), `mf_path_norm` = ‖X‖_F of the evaluated target with the largest decrease (0 if skipped), `mf_tau`,
  `mf_parity_flip`, `mf_flip_cost` (one-body cost of that flip), `mf_dE_signed` (NaN without levels ≤ tolz),
  `mf_n_targets` (targets evaluated), `mf_n_failed` (fix9: targets dropped by the purity/parity check; fix10: > 0 blocks
  the certificate). `mf_angle_max` (fix10, D2): fix9 decided the cosine/sine route of the geodesic per eigenvector of S at
  cos φ = -0.5 and split clusters of equal angles there (review9/t4c_gen: endpoint error 0.24–0.31 for pairs at φ = 2π/3,
  1.9e-6 for two pairs at 2π/3 ± 1e-10, and a wrong mf_angle_max, π instead of 2π/3); the cut is now the midpoint of the
  widest gap of the cosines in [-0.9, -0.1] (`MF_SINE_WINDOW`): endpoint error ≤ 2.9e-15 and mf_angle_max exact on the same
  cases (fix10/logs/final/r9_t4c_gen.log; edges -0.9, -0.1 and random angle sets: ≤ 7.4e-15, angle error ≤ 2e-14,
  x_d_gen10.log).
  For odd parity the optimum need not be the ground state of its own h at all (odd t-V optima at L = 6 and 4: min eig
  sym(W·h) = -0.40 and -0.57, review7/t6_map): the target then lies far above in energy and the energy gate makes the test
  a no-op (fix7/logs/*/f7_odd7_*.log: path energies 1e9× resolvable above). Review6/t15b (D) (60 modes flipped at |ε| = 2e-14, certified before): mf_dE = 29.8×
  resolvable, refused, and the optimiser escapes to the exact minimum in one step (fix7/logs/after/f7_repro7_after.log).
- `negative_curvature`: a curvature < -flat_tol was seen (probe or CG). `escape`: a direction with a resolvable
  decrease of the true energy (`escape_source` ∈ :probe, :steepest, :newton_cg, :mean_field, :soft; `escape_dE`,
  `escape_tau`).
- `at_floor` = probe_status ∈ (:positive, :flat, :empty), no curvature below -flat_tol seen (fix6: before, a negative
  curvature without a resolvable decrease along the probed line was certified), no escape direction (fix7: including the
  mean-field path), no mean-field target dropped by its check (fix10, S1: `mf_n_failed` = 0), CG converged on the complement of the flat (and soft) directions, and dE_star = max(dE_newton,
  dE_newton_step, dE_sd, dE_flat, dE_probe, dE_soft, dE_soft_valley) ≤ floor_factor·δE. floor_factor = 4: an accepted step must resolve
  E_new < E against the round-off of two evaluations (2δE), times 2 because δE is an estimate. fix8 (D2): floor_factor must
  be finite and > 0 (`ArgumentError`), and an escape must lower E (escape_dE > 0) by a step of nonzero length (τ ≠ 0).
- `E_scale`, δE and every energy the test compares are without the constant of H (fix7, A7: it cancels in every
  difference; |constant| = 1e6 had widened δE from 5.4e-14 to 4.3e-10 and the band with it, review6/t6).
What "certified" (at_floor = true) means — per direction, within the steps |τ| ≤ 1 along a unit generator (fix7, A1):
(i) within the second-order model at Γ, no step on the Gaussian manifold outside the deflated flat (and soft) directions
lowers E by more than floor_factor·δE; (ii) along each deflated direction, the probe direction (if θ ≤ flat_tol), the soft
direction (if deflated) and the steepest-descent direction (if κ ≤ flat_tol) the true energy does not drop resolvably for
|τ| ≤ 1; (iii) the probe resolved its lowest Ritz value as ≥ -flat_tol relative to its own residual (see above) and no
Rayleigh quotient below -flat_tol was met; (iv) (fix7) the true energy does not drop resolvably along the geodesic to the
ground state of the point's own h in its parity sector (fix8: the cheapest-flip sector minimum, and with unresolved levels also
the target with every level signed as computed; see the mean-field bullet for what stays invisible). It is NOT a proof of local minimality (see the probe's limits
above) and it is local (other minima are not excluded). What it cannot see, honestly: a curvature inside the band
(|κ| ≤ flat_tol) changes E by at most floor_factor·δE per unit step in ONE direction, but many such directions combined
along a longer path add up — second order, a path of norm R through sub-band curvature can lower E by up to
½·flat_tol·R² undetected. The mean-field test (iv) catches this when the sub-band directions are mode flips visible in
the one-body spectrum of h (the review6 saddle: 60 flips, path norm 17, 6e-13 = 30× resolvable, now refused); it does
not catch sub-band negative curvature that comes from the interaction kernel alone while Γ is the ground state of its h.
Size at L = 12 (fix10: flat_tol = 2·4·δE ≈ 6.4e-13 at the optima; fix9: 1.8–5.9e-12): k such directions combined with unit
steps (R = √k) could hide up to ½·flat_tol·k, i.e. 4.6e-11 for k = N = 144 (3e-13 per site) and 6.6e-9 for all
k = N(N-1) = 20592 horizontal directions; at the t-V optima k = 0 (the whole horizontal spectrum is ≥ λmin = 0.074 ≫ flat_tol).
Returns (; stationarity=s, kappa=κ, dE_sd, dE_newton, dE_newton_step, dE_newton_model, soft_deflated, dE_soft, dE_soft_valley,
newton_norm=‖X‖_F, cg_iterations, cg_converged, cg_capped, cg_maxiter, flat_capped, negative_curvature, dE_star,
dE_round=δE, dE_round_sum, dE_round_small, dE_round_noise, at_floor, lambda_min, lambda_max, probe_steps,
probe_converged, probe_residual, probe_residual_abs, probe_status, flat_tol, n_flat, dE_flat, dE_probe, escape,
escape_dE, escape_tau, escape_source, E_scale, mf_dE, mf_dE_target, mf_tau, mf_path_norm, mf_flipped, mf_angle_max,
mf_level_min, mf_n_unresolved, mf_parity_flip, mf_skipped, mf_flip_cost, mf_dE_signed, mf_n_targets; fix8: dE_sd_model;
fix9: mf_n_failed; fix10: dE_round_noise_wide, dE_round_offset). fix6 removed the keyword `flat_rtol` (the band is now set by
δE; passing it throws a MethodError).
"""
rounding_floor_test(H::GaussianEnergyHamiltonian, Γ::AbstractMatrix; kw...) = first(_rounding_floor_and_newton(H, Γ; kw...))

# rounding_floor_test, the model minimiser X (Newton step, space frame) it was computed with, and the
# escape step τX (space frame) or nothing
function _rounding_floor_and_newton(H::GaussianEnergyHamiltonian, Γ::AbstractMatrix; floor_factor::Real = 4.0,
                                    τ0::Real = 1e-3, cg_rtol::Real = 1e-8, cg_maxiter::Union{Nothing,Integer} = nothing,
                                    probe_steps::Int = 1000, probe_rtol::Real = 1e-8, probe_sign_rtol::Real = 0.1,
                                    probe_seed::Integer = 20261117, max_flat::Int = 64, noise_samples::Int = 8)
    _check_floor_factor(floor_factor)
    Γr = _real_covariance(Γ)
    _check_sizes(H, Γr, "Γ")
    H = _without_constant(H)        # fix7 (A7): every quantity of the test is a difference of energies or a gradient
    return _floor_core(x -> exact_gaussian_energy(H, x), x -> hfb_matrix(H, x), Γr, _energy_term_scale(H, 2 .* Γr);
                       floor_factor, τ0, cg_rtol, cg_maxiter, probe_steps, probe_rtol, probe_sign_rtol, probe_seed,
                       max_flat, noise_samples)
end

# fix8 (D2): floor_factor must be finite and > 0. resolvable = floor_factor·δE: with floor_factor < 0 a skipped mean-field test
# (dE = 0) counted as an escape of length 0 and the optimiser took 43 of them (review7/t11_kw, ff = -1: :maxiter); with
# floor_factor = 0 nothing can be certified (the band is the Hessian round-off, every round-off decrease is "resolvable"); NaN
# made every comparison false.
function _check_floor_factor(floor_factor::Real)
    (isfinite(floor_factor) && floor_factor > 0) ||
        throw(ArgumentError("floor_factor must be finite and > 0, got $floor_factor"))
    return nothing
end

# fix3 (S3): Γ must be 2N×2N for the N modes of H (was a raw broadcast DimensionMismatch)
function _check_sizes(H::GaussianEnergyHamiltonian, Γ::AbstractMatrix, name::AbstractString)
    N = size(H.T, 1)
    size(Γ) == (2N, 2N) || throw(DimensionMismatch("$name is $(size(Γ, 1))×$(size(Γ, 2)), but the Hamiltonian " *
        "has N = $N modes: the covariance matrix must be 2N×2N = $(2N)×$(2N) (Majorana qq-ordering)"))
    return nothing
end

# fix7 (A7): H without its constant (H itself if the constant is 0, so nothing changes then). The constant cancels in every
# energy difference the optimiser and the floor test compare; kept, it added eps·|constant| of round-off to each evaluation
# (review6/t6: constant 1e6 gave δE = 4.3e-10 instead of 5.4e-14, and a band 1e4× wider).
_without_constant(H::GaussianEnergyHamiltonian) =
    H.constant == 0 ? H : GaussianEnergyHamiltonian(H.T, H.D, H.bonds, 0.0)

# ------------------------------------------------------------------------------------------------
# parent Hamiltonians and NN analysis
# ------------------------------------------------------------------------------------------------

const _Ω0 = [1 1; im -im] ./ sqrt(2)

"""
    majorana_to_dirac_bdg(K) -> H_BdG

Inverse of `transform_H_to_majorana_qq`: the qp-ordered Hermitian BdG matrix whose Majorana
generator is the real antisymmetric `K` (`transform_H_to_majorana_qq(H_BdG) ≈ K`).
"""
function majorana_to_dirac_bdg(K::AbstractMatrix{<:Real})
    n = size(K, 1); N = n ÷ 2
    Ω = kron(I(N), _Ω0)
    Hqq = Ω' * (im .* K ./ 2) * Ω
    perm = zeros(Int, n); perm[1:2:n] = 1:N; perm[2:2:n] = N+1:n
    H = similar(Hqq); H[perm, perm] = Hqq
    return Hermitian((H + H') / 2)
end

"""
    hfb_parent_hamiltonian(H, Γ) -> H_BdG

qp-ordered BdG matrix of the HFB Hamiltonian `h = ∂E/∂Γ` at Γ. At a stationary point [h,Γ] = 0, Γ
is an eigenstate of it; for an NN Hamiltonian it has on-site and NN entries only. An eigenstate, not necessarily the
lowest state of its parity sector (fix8): for odd parity the optimum is in general an excited state of its own h (odd
t-V optima at L = 6 and 4: min eig sym(W·h) = -0.40 and -0.57; review7/t6_map), so rebuilding it with the production
builder `get_Γ_from_H_BdG(…, 1)` from this h (or from NN parameters η fitted to it) gives the lowest odd state of h, a
different state (L = 6: max|ΔΓ| 0.29, E higher by 7.3e-2). For the round trip Γ → η → Γ use `parent_parameters`
(TrialStates/GaussianParentMap.jl): it searches parameters η whose builder state (the lowest of the sector) IS Γ, verifies
the round trip and refuses (no η) when there is none; this matrix h alone is not such a parent then. For even parity at the t-V optima, where Γ is the
ground state of h (sym(W·h) ≻ 0, min eig 0.60 at L = 4), the builder reproduces Γ (max|ΔΓ| 5e-10).
"""
function hfb_parent_hamiltonian(H::GaussianEnergyHamiltonian, Γ::AbstractMatrix)
    return bdg_from_hfb_matrix(hfb_matrix(H, Γ))
end

"""
    bdg_from_hfb_matrix(h) -> H_BdG

qp-ordered BdG matrix of the quadratic Hamiltonian whose energy gradient ∂E/∂Γ is `h`.
"""
bdg_from_hfb_matrix(h::AbstractMatrix{<:Real}) = majorana_to_dirac_bdg(h ./ _hfb_scale())

# Scale between ∂E/∂Γ and transform_H_to_majorana_qq for a quadratic Hamiltonian, fixed numerically
# on a 1-mode example (Γ-independent): ∂E/∂Γ = scale · transform_H_to_majorana_qq(H_BdG).
function _hfb_scale()
    Hb = [0.7 0.0; 0.0 -0.7]
    h = hfb_matrix(quadratic_gaussian_hamiltonian(Hb), reference_W([1.0]) ./ 2)
    k = transform_H_to_majorana_qq(Hb)
    return h[1, 2] / k[1, 2]
end

"""
    flatband_parent_hamiltonian(Γ) -> H_BdG

Flat-band parent: the quadratic Hamiltonian with ∂E/∂Γ = -2Γ, whose unique ground state (in the
parity sector of Γ) is Γ, with all quasiparticle energies equal.
"""
flatband_parent_hamiltonian(Γ::AbstractMatrix) = bdg_from_hfb_matrix(-2 .* _real_covariance(Γ))

"""
    nn_decomposition(H_BdG, Lx, Ly) -> NamedTuple

Splits the qp-ordered BdG matrix into on-site/NN entries (open Lx×Ly, column-major) and the rest.
Returns the relative Frobenius weights `nonNN` (outside on-site+NN), `imag_NN` (imaginary parts of
the NN/on-site T and D entries, i.e. not representable by the real η of
`build_general_H_BdG_2D_NN`), and the real η read off from the NN entries.
"""
function nn_decomposition(H_BdG::AbstractMatrix, Lx::Int, Ly::Int)
    N = Lx * Ly
    T = H_BdG[1:N, 1:N]; D = H_BdG[1:N, N+1:2N]
    mask = falses(N, N)
    for a in 1:N; mask[a, a] = true; end
    for (a, b, _) in pi_flux_hopping_bonds(Lx, Ly)
        mask[a, b] = mask[b, a] = true
    end
    tot = sum(abs2, T) + sum(abs2, D)
    nonNN = (sum(abs2, T[.!mask]) + sum(abs2, D[.!mask])) / tot
    imagNN = (sum(abs2, imag.(T[mask])) + sum(abs2, imag.(D[mask]))) / tot
    # η of build_general_H_BdG_2D_NN: μ (diag T), hopping_x T[s,s+1], hopping_y T[s,s+Lx],
    # pairing_x = -D[s,s+1], pairing_y = -D[s,s+Lx]
    μ = real.(diag(T))
    hx = Float64[]; px = Float64[]
    for s in 1:N-1
        s % Lx == 0 && continue
        push!(hx, real(T[s, s+1])); push!(px, -real(D[s, s+1]))
    end
    hy = [real(T[s, s+Lx]) for s in 1:N-Lx]
    py = [-real(D[s, s+Lx]) for s in 1:N-Lx]
    η = vcat(μ, hx, hy, px, py)
    return (nonNN = nonNN, imag_NN = imagNN, η = η)
end
