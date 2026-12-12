using QuantumNaturalGradient
using ITensors
using KrylovKit: eigsolve
using Random
using Test
using Distributed

total_cpus         = Sys.CPU_THREADS
threads_per_worker = min(4, total_cpus)
n_workers          = max(1, total_cpus ÷ threads_per_worker)

# only add workers once, so that re-running the script in the REPL doesn't stack new ones
if nprocs() == 1
    addprocs(n_workers; exeflags="-t $threads_per_worker")
end

@everywhere begin
    using QuantumNaturalfPEPS
    using LinearAlgebra
    BLAS.set_num_threads(1)
end
@info "Distributed setup" total_cpus n_workers threads_per_worker

Random.seed!(1234)

function constant_peps_tensor(::Type{S}, incoming, outgoing) where {S<:Number}
    inds = (incoming..., outgoing...)
    data = ones(S, map(dim, inds)...)
    return ITensor(data, inds...)
end

# @testset "spinless Hubbard model (uniform hopping)" begin
    Lx, Ly = 3, 4
    N = Lx * Ly
    N_bonds = Lx * (Ly - 1) + Ly * (Lx - 1)
    nruns = 1

    hilbert = ITensors.siteinds("Fermion", Lx, Ly)
    peps = PEPS(hilbert; bond_dim=1, tensor_init=constant_peps_tensor)
    n_mf_params = QuantumNaturalfPEPS.get_max_num_MF_params_NN(Lx, Ly)

    # @testset "t=0" begin # the checkerboard CDW is the exact ground state (a product state)
        t, U = 0.0, 1.0
        Hubbard_ham = QuantumNaturalfPEPS.hamiltonian_hubbard(t, U, Lx, Ly)
        ham_op = QuantumNaturalfPEPS.TensorOperatorSum(Hubbard_ham, hilbert)

        E_exact = -0.5*U * N_bonds


        # @testset "Mean-field only optimization" begin
            
        # end

        # @testset "joint optimization with D=1 PEPS" begin
            # for _ in 1:nruns
                η0 = rand(n_mf_params)
                η0 ./= norm(η0)

                GS = QuantumNaturalfPEPS.GaussianState(QuantumNaturalfPEPS.build_general_H_BdG_2D_NN, Lx, Ly; η=η0)

                Oks_and_Eks = QuantumNaturalfPEPS.generate_Oks_and_Eks(peps, ham_op; trial_state=GS, multiproc =true, shared_array=true, threaded=true, fix_peps=true)

                integrator = QuantumNaturalGradient.Euler(lr=0.07)
                solver = QuantumNaturalGradient.EigenSolver(1e-4)
                nsamples = 500

                loss_value, trained_η, misc = QuantumNaturalGradient.evolve(Oks_and_Eks, η0;
                        integrator,
                        verbosity=2,
                        solver,
                        sample_nr=nsamples,
                        maxiter=100,
                )

                @test isapprox(loss_value, E_exact; atol=1e-10)

                # measure CDW order parameter on the final state
                CDW_order_param_op = QuantumNaturalfPEPS.TensorOperatorSum(QuantumNaturalfPEPS.build_M_cdw2_op(Lx, Ly), hilbert)
                CDW_order_param, CDW_order_param_err, _ = QuantumNaturalfPEPS.weighted_mean_error(QuantumNaturalfPEPS.get_ExpectationValue(peps, CDW_order_param_op; trial_state=GS, it=5000)...)
                @test isapprox(CDW_order_param, N^2 / 4; atol=1e-10)
            # end
        # end
    # end
    
    # @testset "U=0" begin
        t, U = 1.0, 0.0
        Hubbard_ham = QuantumNaturalfPEPS.hamiltonian_hubbard(t, U, Lx, Ly)
        ham_op = QuantumNaturalfPEPS.TensorOperatorSum(Hubbard_ham, hilbert)
        ε = [-2t * (cos(π * k / (Lx + 1)) + cos(π * l / (Ly + 1))) for k in 1:Lx for l in 1:Ly]
        E_exact = sum(ε[ε .< 0])

        # @testset "Mean-field only optimization" begin

        # end

        # @testset "joint optimization with D=1 PEPS" begin
            # for _ in 1:nruns
                η0 = rand(n_mf_params)
                η0 ./= norm(η0)

                GS = QuantumNaturalfPEPS.GaussianState(QuantumNaturalfPEPS.build_general_H_BdG_2D_NN, Lx, Ly; η=η0)

                Oks_and_Eks = QuantumNaturalfPEPS.generate_Oks_and_Eks(peps, ham_op; trial_state=GS, threaded=true, fix_peps=true)

                integrator = QuantumNaturalGradient.Euler(lr=0.08)
                solver = QuantumNaturalGradient.EigenSolver()
                nsamples = 1000

                loss_value, trained_η, misc = QuantumNaturalGradient.evolve(Oks_and_Eks, η0;
                        integrator,
                        verbosity=2,
                        solver,
                        sample_nr=nsamples,
                        maxiter=30,
                )

                @test isapprox(loss_value, E_exact; atol=1e-10)

                # measure CDW order parameter on the final state
                CDW_order_param_op = QuantumNaturalfPEPS.TensorOperatorSum(QuantumNaturalfPEPS.build_M_cdw2_op(Lx, Ly), hilbert)
                CDW_order_param, CDW_order_param_err, _ = QuantumNaturalfPEPS.weighted_mean_error(QuantumNaturalfPEPS.get_ExpectationValue(peps, CDW_order_param_op; trial_state=GS, it=500)...)
                @test isapprox(CDW_order_param, 0.0; atol=1e-10)
            # end
        # end
    # end
    


asdsd


    # # t=0 limit: the checkerboard CDW is the exact ground state (a product state)
    # t, U = 0.0, 2.0
    # Hubbard_ham = QuantumNaturalfPEPS.hamiltonian_hubbard(t, U, Lx, Ly)
    # E_exact = -U * 24 / 2 # 24 bonds on the 4x4 lattice

    # hilbert = ITensors.siteinds("Fermion", Lx, Ly)
    # peps = PEPS(hilbert; bond_dim=1)
    # trial_state = QuantumNaturalfPEPS.IdentityState(dim(siteinds(peps)[1]))

    # set_occupation_peps!(peps, is_cdw_occupied)
    # E, E_err, _ = QuantumNaturalfPEPS.weighted_mean_error(
    #     QuantumNaturalfPEPS.get_ExpectationValue(peps, Hubbard_ham; trial_state=trial_state, it=20)...)
    # @test isapprox(E, E_exact; atol=1e-10)
    # @test E_err <= 1e-10
# end



#=
    Purpose: end-to-end validation of the full fermionic pipeline — sampling, Ok/Ek evaluation
    and QuantumNaturalGradient.evolve — for a PEPS with siteinds("Fermion", Lx, Ly)
    (trial_state = IdentityState, We use the t → 0 limit of the
    (spinless) Hubbard model on the 4x4 open lattice where the ground state is a CDW.
=#
# @testset "4x4 Hubbard limits, fermionic PEPS" begin
#     Lx, Ly = 4, 4

#     # D=1 product PEPS with single-site state a|0> + b|1> on every site
#     function product_peps(hilbert, a, b)
#         function product_tensor(::Type{S}, incoming, outgoing) where {S<:Number}
#             inds_ = (incoming..., outgoing...)
#             data = zeros(S, map(dim, inds_)...)
#             data[1, ntuple(_ -> 1, length(inds_) - 1)...] = a
#             data[2, ntuple(_ -> 1, length(inds_) - 1)...] = b
#             return ITensor(data, inds_...)
#         end
#         return PEPS(hilbert; bond_dim=1, tensor_init=product_tensor)
#     end

#     # set a D=1 peps to the product state with occupation pattern occ(i,j)::Bool
#     # ε > 0 admixes the opposite occupation, i.e. the site state becomes |n⟩ + ε|1-n⟩
#     function set_occupation_peps!(peps, occ; ε=0.0)
#         for i in 1:size(peps, 1), j in 1:size(peps, 2)
#             si = ITensors.siteind(peps, i, j)
#             inds_ = inds(peps[i, j])
#             pos = findfirst(==(si), collect(inds_))
#             data = zeros(Float64, dim.(inds_)...)
#             data[ntuple(k -> k == pos ? 1 : 1, length(inds_))...] = occ(i, j) ? ε : 1.0
#             data[ntuple(k -> k == pos ? 2 : 1, length(inds_))...] = occ(i, j) ? 1.0 : ε
#             peps[i, j] = ITensor(data, inds_...)
#         end
#         peps.double_layer_envs = nothing
#         return peps
#     end

#     is_cdw_occupied(i, j) = iseven(i + j)

#     #=
#         Purpose: atomic limit (t=0). The Hamiltonian is diagonal in the occupation basis and
#         the ground state is the checkerboard CDW product state with exactly one occupied site
#         per bond: E = -U/2 per bond, i.e. E = -24 for U=2 on the 24 bonds of the 4x4 lattice.
#         A D=1 PEPS represents this state exactly, so both the measured energy and the evolve
#         loss must reproduce -24 to machine/sampling-free precision. This testset also serves
#         as the end-to-end check that QuantumNaturalGradient.evolve works with
#         generate_Oks_and_Eks(peps, ham; trial_state=IdentityState(...)).
#     =#
#     @testset "t=0 limit (U=2): exact CDW energy and evolve convergence" begin
#         Random.seed!(1234)
#         t, U = 0.0, 2.0
#         Hubbard_ham = QuantumNaturalfPEPS.hamiltonian_hubbard(t, U, Lx, Ly)
#         # CDW (t=0): each of the 24 NN bonds has exactly one occupied site: E = -U/2 * 24 = -24
#         E_exact = -24.0

#         hilbert = ITensors.siteinds("Fermion", Lx, Ly)
#         peps = PEPS(hilbert; bond_dim=1)
#         trial_state = QuantumNaturalfPEPS.IdentityState(dim(siteinds(peps)[1]))

#         # exact CDW product PEPS: the CDW is an eigenstate of the diagonal Hamiltonian, so
#         # EVERY sample returns exactly Ek = -24 — the mean is exact and the variance is zero
#         set_occupation_peps!(peps, is_cdw_occupied)
#         E, E_err, _ = QuantumNaturalfPEPS.weighted_mean_error(
#             QuantumNaturalfPEPS.get_ExpectationValue(peps, Hubbard_ham; trial_state=trial_state, it=20)...)
#         # sampled energy is exact (not just within sampling error)
#         @test isapprox(E, E_exact; atol=1e-10)
#         # zero-variance check: all local energies identical
#         @test E_err <= 1e-10

#         # QuantumNaturalGradient.evolve runs end-to-end and converges to the exact value.
#         # Biased init: from a completely random init the diagonal t=0 Hamiltonian has
#         # domain-wall local minima (the optimization gets stuck at E = -20, one broken bond
#         # row), so we start from the CDW pattern with an ε admixture on every site.
#         set_occupation_peps!(peps, is_cdw_occupied; ε=0.2)
#         θ = vec(QuantumNaturalGradient.Parameters(peps).obj)

#         integrator = QuantumNaturalGradient.Euler(lr=0.1)
#         Oks_and_Eks = QuantumNaturalfPEPS.generate_Oks_and_Eks(peps, Hubbard_ham; trial_state=trial_state)

#         @time loss_value, trained_θ, misc = QuantumNaturalGradient.evolve(Oks_and_Eks, θ;
#             integrator, verbosity=0, sample_nr=200, maxiter=50)

#         # the optimizer must reach the exact eigenstate: once the state is the pure CDW all
#         # samples give Ek = -24 exactly, so the loss is exact as well (no sampling tolerance)
#         @test isapprox(loss_value, E_exact; atol=1e-10)

#         Nmeasure = 500
#         E2, E2_err, _ = QuantumNaturalfPEPS.weighted_mean_error(
#             QuantumNaturalfPEPS.get_ExpectationValue(peps, Hubbard_ham; trial_state=trial_state, it=Nmeasure)...)
#         # independent re-measurement of the evolved PEPS confirms the converged energy
#         @test isapprox(E2, E_exact; atol=1/sqrt(Nmeasure))
#     end
# end;

#=
    Mean-field (Gaussian / Slater) optimization of the spinless t-V ("Hubbard") model in its two exact limits.

        H = -t ∑_<i,j> (φ_ij c†_i c_j + h.c.) + U ∑_<i,j> (n_i - 1/2)(n_j - 1/2)      (constant U/4 per bond dropped)

    with φ_ij = 1 (hamiltonian_hubbard) or the π-flux phases φ = (-1)^i on the y-bonds
    (hamiltonian_hubbard_pi_flux_hopping), on open Lx × Ly lattices.

    - t = 0 (U/t → ∞): classical. Ground states: the checkerboard charge density waves (CDW), energy -U N_b / 2.
      A CDW is an occupation product state, so it is a Gaussian state.
    - U = 0: free fermions. Ground state: the filled Fermi sea of the single-particle hopping matrix, a Gaussian state.

    So in both limits the mean-field state can be exact. For each lattice and limit the test compares three
    energies: the exact formula, exact diagonalization (ED, KrylovKit Lanczos in each particle-number sector) and the
    sampled energy of the optimized mean-field state. It also measures
    - the densities ⟨n_i⟩ and the staggered density m = (1/N) ∑_ij (-1)^(i+j) (⟨n_ij⟩ - 1/2), which is ±1/2 in
      the two CDW states and 0 for free fermions without zero modes (particle-hole symmetry: ⟨n_i⟩ = 1/2);
    - the CDW order parameter build_M_cdw2_op and the nearest-neighbour density correlation build_nn_dd_corr_op.

    Lattices:
    - 3 × 3, uniform hopping: 3 zero modes at U = 0 (gcd(Lx+1, Ly+1) > 1), so the free ground state is degenerate.
      Only the energy is well defined there and tested. Odd N: in the even parity sector of the Gaussian state
      the t = 0 ground state is the CDW with 4 particles.
    - 3 × 4, uniform hopping: no zero modes.
    - 4 × 4, π flux: no zero modes (uniform hopping would have 4).

    The mean-field state is optimized with the sampling routine of the joint optimization: a flat D = 1 PEPS
    (all-ones tensors, frozen with fix_peps=true) times the Gaussian trial state.

    Starts:
    - "near-family start": the exact family plus a random perturbation.
    - "known failing start": a random start that does NOT converge with the current optimizer. Kept ON PURPOSE
      as failing tests, to work on the sampled optimization. Found 2026-12-11 (randn after Random.seed!):
        * 3 × 4, U = 0, seed 3: stuck at ΔE = 0.51 (4 threads) / 0.14 (3 threads, lr 0.05 then 0.01).
        * 4 × 4, t = 0, seed 2: stuck in a CDW with a domain wall, ΔE = 2 exactly (an eigenstate, zero gradient).

    Note: the threaded sampler splits the random stream by thread, so the results depend on the thread count.
=#

# ----------------------------------------------------------------------------------------------------- #
# Exact diagonalization
# ----------------------------------------------------------------------------------------------------- #

# """
#     ed_ground_state(Lx, Ly, t, U, bonds) -> (; E, ψ, basis)

# Ground state of the t-V model over all particle-number sectors, independent of the package.
# `bonds` holds `(a, b, φ)`: sites a, b (column-major numbering) and the hopping phase φ.
# Basis state `s`: bit `l-1` is the occupation of site `l`, Jordan-Wigner order = site order.
# """
# function ed_ground_state(Lx, Ly, t, U, bonds)
#     N = Lx * Ly
#     best = (E=Inf, ψ=Float64[], basis=Int[])
#     for n_particles in 0:N
#         basis = [s for s in 0:(2^N - 1) if count_ones(s) == n_particles]
#         index = Dict(s => k for (k, s) in enumerate(basis))
#         diagonal = zeros(length(basis))
#         hops = Tuple{Int,Int,Float64}[]                 # (row, column, matrix element)
#         for (k, s) in enumerate(basis)
#             occ(l) = (s >> (l - 1)) & 1
#             for (a, b, φ) in bonds
#                 # U (n_a - 1/2)(n_b - 1/2) - U/4: the constant dropped as in hamiltonian_hubbard
#                 diagonal[k] += U * (occ(a) - 0.5) * (occ(b) - 0.5) - U / 4
#                 t == 0 && continue
#                 for (x, y) in ((a, b), (b, a))          # -t φ c†_x c_y for both directions (φ real)
#                     if occ(y) == 1 && occ(x) == 0
#                         lo, hi = minmax(x, y)
#                         n_between = count_ones(s & ((1 << (hi - 1)) - 1) & ~((1 << lo) - 1))
#                         s_new = s ⊻ (1 << (x - 1)) ⊻ (1 << (y - 1))
#                         push!(hops, (index[s_new], k, -t * φ * (-1)^n_between))
#                     end
#                 end
#             end
#         end
#         apply_H(v) = (w = diagonal .* v; for (r, c, h) in hops; w[r] += h * v[c]; end; w)
#         # Lanczos: lowest eigenvalue (:SR) and its eigenvector
#         E, ψ = let (vals, vecs, _) = eigsolve(apply_H, rand(length(basis)), 1, :SR; ishermitian=true, tol=1e-12)
#             vals[1], vecs[1]
#         end
#         E < best.E - 1e-10 && (best = (; E, ψ, basis))
#     end
#     return best
# end

# # expectation value of a diagonal operator f(occupations) in an ED state
# ed_expectation(ed, f, N) = sum(abs2(c) * f([(s >> (l - 1)) & 1 for l in 1:N]) for (c, s) in zip(ed.ψ, ed.basis))

# # ----------------------------------------------------------------------------------------------------- #
# # The test
# # ----------------------------------------------------------------------------------------------------- #

# @testset "t-V model: mean-field optimization in the exact limits" begin

#     lattices = [
#         (name="3x3, uniform hopping (zero modes at U = 0)", Lx=3, Ly=3, pi_flux=false),
#         (name="3x4, uniform hopping", Lx=3, Ly=4, pi_flux=false),
#         (name="4x4, pi flux", Lx=4, Ly=4, pi_flux=true),
#     ]

#     # (Lx, Ly, limit) => (η0, sampling seed); see the header
#     known_failing_starts = Dict(
#         (3, 4, :free) => ([0.6639, 1.1906, 0.7139, -1.3474, -0.4582, -0.2776, -1.7988, -0.1774, -1.2605, 0.3038,
#                            -0.4193, 0.4209, 0.2937, -0.403, 0.0399, 0.1495, -1.1535, -0.8186, -1.6073, -0.2993,
#                            -0.4898, -0.3219, 0.045, 1.5083, 0.8422, 1.1244, 0.0557, -0.3888, -1.0956, -1.7282,
#                            0.7661, 0.0471, 1.0782, 1.4524, -0.9897, -1.6984, -0.7162, 2.4826, -0.6765, -0.0087,
#                            -0.8344, 0.4087, 0.9921, 0.2802, 2.2142, 0.384], 3),
#         (4, 4, :cdw) => ([-1.4107, -1.1985, 0.5977, -0.1174, -0.6443, 1.2554, -0.2246, -2.4537, 0.6311, -0.2334,
#                           -0.7929, 0.2786, -1.4014, -0.7591, -0.8217, -1.5811, -0.0289, 0.121, -1.402, -1.661,
#                           -0.1172, 0.8708, 1.0413, -0.9057, -2.1797, 1.1126, -0.126, 0.8563, 0.8118, 0.423,
#                           -2.0641, 1.1159, 0.4886, 0.1588, -0.1268, 1.026, 0.5681, -2.1095, -0.0742, -0.0846,
#                           -0.2294, -0.6618, 0.8416, 1.912, -0.9771, -0.2724, 0.1292, -1.2259, 0.0916, -0.1587,
#                           0.8505, -2.3733, -0.2712, 0.442, 0.7673, -0.27, 0.3134, -0.3392, -1.3225, -0.4929,
#                           0.1568, 0.0204, -1.1899, -0.4056], 2),
#     )

#     constant_tensor(::Type{T}, incoming, outgoing) where {T<:Number} =
#         ITensor(ones(T, ITensors.dim.((incoming..., outgoing...))), (incoming..., outgoing...)...)

#     for lattice in lattices
#         @testset "$(lattice.name)" begin
#             (; Lx, Ly, pi_flux) = lattice
#             N = Lx * Ly

#             # column-major site numbering, as in ITensors and build_general_H_BdG_2D_NN
#             site(i, j) = (j - 1) * Lx + i
#             # hopping phase of the y-bond (i, j) - (i, j+1); x-bonds have phase 1
#             phase_y(i) = pi_flux ? (-1.0)^i : 1.0

#             # nearest-neighbour bonds (a, b, φ), the same ones the Hamiltonian sums over
#             bonds = Tuple{Int,Int,Float64}[]
#             for i in 1:Lx, j in 1:Ly
#                 j < Ly && push!(bonds, (site(i, j), site(i, j + 1), phase_y(i)))
#                 i < Lx && push!(bonds, (site(i, j), site(i + 1, j), 1.0))
#             end
#             N_b = length(bonds)

#             # (-1)^(i+j) for every site, in site order
#             stagger = [(-1)^(i + j) for j in 1:Ly for i in 1:Lx]

#             hamiltonian(t, U) = pi_flux ? QuantumNaturalfPEPS.hamiltonian_hubbard_pi_flux_hopping(t, U, Lx, Ly) :
#                                           QuantumNaturalfPEPS.hamiltonian_hubbard(t, U, Lx, Ly)

#             # the same operators as diagonal functions of the occupations, for the exact values
#             M_cdw2(n) = sum(stagger .* n)^2                                     # build_M_cdw2_op
#             nn_dd_corr(n) = sum(n[a] * n[b] for (a, b, _) in bonds) / N_b       # build_nn_dd_corr_op

#             # η layout of build_general_H_BdG_2D_NN: μ (N), hopping x, hopping y, pairing x, pairing y
#             n_η = QuantumNaturalfPEPS.get_max_num_MF_params_NN(Lx, Ly)
#             n_hop_x = QuantumNaturalfPEPS.get_max_num_hopping_x_NN(Lx, Ly)
#             n_hop_y = QuantumNaturalfPEPS.get_max_num_hopping_y_NN(Lx, Ly)
#             range_hop_x = (N + 1):(N + n_hop_x)
#             range_hop_y = (N + n_hop_x + 1):(N + n_hop_x + n_hop_y)

#             H_BdG_func(η, _) = QuantumNaturalfPEPS.build_general_H_BdG_2D_NN(η, Lx, Ly)
#             sites = ITensors.siteinds("Fermion", Lx, Ly)
#             flat_peps() = PEPS(sites; bond_dim=1, tensor_init=constant_tensor)

#             function optimize_mean_field(t, U, η0; seed, maxiter=200, lr=0.05, sample_nr=300)
#                 Random.seed!(seed)
#                 trial_state = QuantumNaturalfPEPS.GaussianState(H_BdG_func, N; η=copy(η0))
#                 Oks_and_Eks = QuantumNaturalfPEPS.generate_Oks_and_Eks(flat_peps(), hamiltonian(t, U);
#                     trial_state, fix_peps=true, threaded=true)

#                 # H_BdG is linear in η, so the state only depends on the direction of η.
#                 # Keep the norm fixed after each step (as in the production mean-field runs).
#                 η_norm = norm(η0)
#                 gauge_fix! = (o, natural_gradient) -> (o.θ .*= η_norm / norm(o.θ); natural_gradient)

#                 _, η, _ = QuantumNaturalGradient.evolve(Oks_and_Eks, copy(η0);
#                     integrator=QuantumNaturalGradient.Euler(lr=lr),
#                     solver=QuantumNaturalGradient.EigenSolver(),
#                     transform! = gauge_fix!,
#                     verbosity=0,
#                     sample_nr,
#                     maxiter)
#                 return Vector{Float64}(real.(η))
#             end

#             # energy, densities, m, M_cdw2 and nn_dd_corr of the Gaussian state η, all from the same samples
#             function measure(t, U, η; seed, sample_nr=2000)
#                 Random.seed!(seed)
#                 densities = [ITensors.OpSum() + ("N", (i, j)) for j in 1:Ly for i in 1:Lx]   # site order
#                 observables = [hamiltonian(t, U);
#                                QuantumNaturalfPEPS.build_M_cdw2_op(Lx, Ly);
#                                QuantumNaturalfPEPS.build_nn_dd_corr_op(Lx, Ly);
#                                densities]
#                 trial_state = QuantumNaturalfPEPS.GaussianState(H_BdG_func, N; η)
#                 O_loc, weights = QuantumNaturalfPEPS.get_ExpectationValue(flat_peps(), observables;
#                     trial_state, it=sample_nr)
#                 O_loc = real.(O_loc)

#                 stats(column) = QuantumNaturalfPEPS.weighted_mean_error(reshape(column, :, 1), weights)

#                 E, E_err, E_var, _ = stats(O_loc[:, 1])
#                 M_cdw2, M_cdw2_err, _, _ = stats(O_loc[:, 2])
#                 nn, nn_err, _, _ = stats(O_loc[:, 3])
#                 n_loc = O_loc[:, 4:end]
#                 n_stats = [stats(n_loc[:, l]) for l in 1:N]
#                 m, m_err, _, _ = stats((n_loc .- 0.5) * stagger ./ N)          # staggered density of each sample

#                 return (; E, E_err, E_var, n=first.(n_stats), n_err=getindex.(n_stats, 2), m, m_err,
#                           M_cdw2, M_cdw2_err, nn, nn_err)
#             end

#             # ------------------------------------------------------------------------------------------- #
#             @testset "t = 0: charge density wave" begin
#                 t, U = 0.0, 1.0
#                 E_formula = -U * N_b / 2
#                 ed = ed_ground_state(Lx, Ly, t, U, bonds)
#                 @test ed.E ≈ E_formula atol = 1e-8

#                 check_cdw(r) = begin
#                     # which CDW: occupied sites where (-1)^(i+j) = sign(m)
#                     occupied = Float64.(stagger .== sign(r.m))
#                     @info "$(lattice.name), t = 0: CDW with occupied sites where (-1)^(i+j) = $(Int(sign(r.m)))" r.E r.E_err r.E_var r.m r.M_cdw2 r.nn r.n
#                     # the energy tolerance is set by the sample number: once all 300 samples of an iteration are
#                     # the same configuration the gradient is zero and evolve stops, 0.01-0.02 above the exact energy
#                     @test abs(r.E - E_formula) <= 0.03
#                     @test abs(abs(r.m) - 0.5) <= 0.01
#                     @test maximum(abs, r.n .- occupied) <= 0.01
#                     @test r.M_cdw2 ≈ M_cdw2(occupied) rtol = 0.02
#                     @test abs(r.nn - nn_dd_corr(occupied)) <= 0.01
#                 end

#                 @testset "near-family start: staggered chemical potential + random perturbation" begin
#                     Random.seed!(11)
#                     η0 = 0.3 .* randn(n_η)
#                     η0[1:N] .+= stagger              # μ_i = (-1)^(i+j): occupies the sites with (-1)^(i+j) = -1
#                     check_cdw(measure(t, U, optimize_mean_field(t, U, η0; seed=11); seed=12))
#                 end

#                 if haskey(known_failing_starts, (Lx, Ly, :cdw))
#                     @testset "known failing start (expected to FAIL, see header)" begin
#                         η0, seed = known_failing_starts[(Lx, Ly, :cdw)]
#                         @test length(η0) == n_η
#                         check_cdw(measure(t, U, optimize_mean_field(t, U, η0; seed); seed=seed + 100))
#                     end
#                 end
#             end

#             # ------------------------------------------------------------------------------------------- #
#             @testset "U = 0: free fermions" begin
#                 t, U = 1.0, 0.0

#                 # exact formula: fill all negative single-particle energies
#                 h = zeros(N, N)
#                 for (a, b, φ) in bonds
#                     h[a, b] = h[b, a] = -t * φ
#                 end
#                 ε = eigvals(Symmetric(h))
#                 E_formula = sum(ε[ε .< 0])
#                 zero_modes = count(e -> abs(e) < 1e-10, ε) > 0

#                 ed = ed_ground_state(Lx, Ly, t, U, bonds)
#                 @test ed.E ≈ E_formula atol = 1e-8

#                 check_free(r) = begin
#                     @info "$(lattice.name), U = 0: free fermions" zero_modes r.E r.E_err r.E_var r.m r.M_cdw2 r.nn r.n
#                     @test abs(r.E - E_formula) <= 5e-3
#                     if !zero_modes
#                         # unique ground state: no order, ⟨n_i⟩ = 1/2 on every site and m = 0;
#                         # M_cdw2 and nn_dd_corr as in the ED state; all within the sampling error
#                         @test all(abs.(r.n .- 0.5) .<= 4 .* r.n_err .+ 1e-3)
#                         @test abs(r.m) <= 4 * r.m_err + 1e-3
#                         @test abs(r.M_cdw2 - ed_expectation(ed, M_cdw2, N)) <= 4 * r.M_cdw2_err + 1e-2
#                         @test abs(r.nn - ed_expectation(ed, nn_dd_corr, N)) <= 4 * r.nn_err + 1e-3
#                     end
#                 end

#                 if !zero_modes
#                     # same parity sector as the Gaussian state (parity_sector = 0)
#                     @test iseven(count(<(0), ε))
#                 end

#                 @testset "near-family start: free hopping + random perturbation" begin
#                     Random.seed!(21)
#                     η0 = 0.3 .* randn(n_η)
#                     η0[range_hop_x] .+= -t
#                     # y-hopping k couples site k and k + Lx; site k has i = mod1(k, Lx)
#                     η0[range_hop_y] .+= [-t * phase_y(mod1(k, Lx)) for k in 1:n_hop_y]
#                     check_free(measure(t, U, optimize_mean_field(t, U, η0; seed=21); seed=22))
#                 end

#                 if haskey(known_failing_starts, (Lx, Ly, :free))
#                     @testset "known failing start (expected to FAIL, see header)" begin
#                         η0, seed = known_failing_starts[(Lx, Ly, :free)]
#                         @test length(η0) == n_η
#                         check_free(measure(t, U, optimize_mean_field(t, U, η0; seed); seed=seed + 100))
#                     end
#                 end
#             end
#         end
#     end
# end
