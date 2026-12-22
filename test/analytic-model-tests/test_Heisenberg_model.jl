using QuantumNaturalfPEPS
using QuantumNaturalGradient
using ITensors
using ITensorMPS
using LinearAlgebra
using Random
using Test

#=
    Joint optimization (PEPS × Gutzwiller-projected parton state) for the spin-1/2 Heisenberg model on a small
    triangular lattice with open boundaries,

        H = J1 Σ_<i,j> S_i·S_j + J2 Σ_<<i,k>> S_i·S_k - h Σ_i Sz_i,        here with J2 = 0 and h = 0.

    The triangular lattice is drawn on a square grid: the neighbours of the site (x, y) are (x+1, y), (x, y+1)
    and (x+1, y+1). The second neighbours are (x+1, y-1), (x+1, y+2) and (x+2, y+1).

    The exact ground state comes from DMRG, which is exact for these lattice sizes. On a lattice with an even number
    of sites it is a singlet (total spin 0) and not degenerate, so every expectation value below is well defined.

    The optimization has three steps:
    1. The start is a parton state that is chosen by hand and has the symmetries of the ground state. It is not
       optimized before the projection: the best state before the projection is not the best one after it.
       Then the Gutzwiller projection is applied (get_projected_parton_state).
    2. The PEPS is kept fixed and close to the uniform PEPS, so that the joint state is nearly the projected parton
       state alone. Only the parameters of the parton state are optimized, by sampling.
    3. The PEPS and the parton state are optimized together.

    Both optimizations use QuantumNaturalGradient.AdaptiveEuler, which adjusts its step size by itself and undoes a
    step after which the energy rose. With the fixed step and cut-off of Euler and EigenSolver the optimization is
    destroyed for some seeds (on the 2×4 lattice for two seeds of five, which end more than 2 % above the ground
    state energy).

    Tested, all against the exact ground state and within 3 standard errors of the sampled value:
    - the energy,
    - the energy once more without sampling, see get_exact_energy below. Here the comparison is relative: the
      check allows 0.6 %, a little above the best energy of this state on the 3×4 lattice (0.35 %, see above),
    - the total Sz. The parton state is restricted to Sz = 0, so every sample must give 0: this checks that the
      sampling stays in this sector,
    - the sum of Sz_i Sz_j over all neighbours. In a singlet all three spin directions are equal, so this is E / (3 J1).
      The energy alone does not see if the state prefers one direction, this value does,
    - the sum of S_i·S_k over all second neighbours. These bonds are not part of H at J2 = 0, so the optimization
      does not fit this value directly. It is not diagonal in Sz, so it also needs the signs of the amplitudes,
    - the structure factor of Sz at the wave vector of the 120° order. It contains the correlations at all distances.
=#

Random.seed!(1234)

# An operator (OpSum on the sites (x, y)) as an MPO for DMRG. DMRG needs the sites in one line, so the site (x, y)
# becomes the site col_major_site(x, y, Lx) of the chain vec(hilbert).
function get_mpo(operator, hilbert)
    Lx = size(hilbert, 1)
    operator_chain = ITensors.OpSum()
    for term in ITensors.terms(operator)
        factors = ITensors.terms(ITensors.argument(term))
        names_and_sites = Tuple(Iterators.flatten((ITensors.which_op(factor), QuantumNaturalfPEPS.col_major_site(ITensors.site(factor)..., Lx)) for factor in factors))
        operator_chain .+= (ITensors.coefficient(term), names_and_sites...)
    end
    return MPO(operator_chain, vec(hilbert))
end

# total Sz
function build_Sz_tot_op(Lx, Ly)
    Sz_tot_op = ITensors.OpSum()
    for x in 1:Lx, y in 1:Ly
        Sz_tot_op .+= (1.0, "Sz", (x, y))
    end
    return Sz_tot_op
end

# sum of Sz_i Sz_j over the bonds of one neighbour shell (shell = 1: neighbours, shell = 2: second neighbours)
function build_SzSz_op(Lx, Ly; shell)
    SzSz_op = ITensors.OpSum()
    for bond in QuantumNaturalfPEPS.triangular_lattice_bonds(Lx, Ly; shell)
        SzSz_op .+= (1.0, "Sz", bond.source, "Sz", bond.target)
    end
    return SzSz_op
end

# sum of S_i·S_j over the bonds of one neighbour shell (shell = 1: neighbours, shell = 2: second neighbours)
function build_SS_op(Lx, Ly; shell)
    SS_op = ITensors.OpSum()
    for bond in QuantumNaturalfPEPS.triangular_lattice_bonds(Lx, Ly; shell), component in ("Sx", "Sy", "Sz")
        SS_op .+= (1.0, component, bond.source, component, bond.target)
    end
    return SS_op
end

# Structure factor of Sz at the wave vector K of the 120° order, without its constant part 1/4:
#   (1/N) Σ_{a ≠ b} cos(K·(r_a - r_b)) Sz_a Sz_b
# The 120° order has three sublattices. The site (x, y) is on the sublattice (x + y) mod 3, because its three
# neighbours (x+1, y), (x, y+1), (x+1, y+1) are then on the two other ones. So K·(r_a - r_b) is 2π/3 times the
# difference of the sublattices.
function build_structure_factor_120_op(Lx, Ly)
    structure_factor_op = ITensors.OpSum()
    sites = [(x, y) for x in 1:Lx for y in 1:Ly]
    sublattice(site) = mod(site[1] + site[2], 3)
    for a in eachindex(sites), b in a+1:length(sites)
        phase = 2π / 3 * (sublattice(sites[a]) - sublattice(sites[b]))
        structure_factor_op .+= (2 * cos(phase) / (Lx * Ly), "Sz", sites[a], "Sz", sites[b])
    end
    return structure_factor_op
end

# The sign of the hopping of the partons on a bond of the triangular lattice. The product of the three signs around
# a triangle is +1 for the triangles (x, y), (x+1, y), (x+1, y+1) and -1 for the triangles (x, y), (x+1, y+1), (x, y+1):
# no flux through one kind of triangle and the flux π through the other kind. With these signs the partons have a
# gap at half filling on the open lattices used here (uniform hopping has none on the 4×4 lattice), so the state
# is unique. This pattern is known as the Dirac spin liquid of the triangular lattice.
function get_flux_sign(bond)
    x = bond.source[1]
    bond.displacement == (1, 0) && return 1.0
    bond.displacement == (0, 1) && return (-1.0)^x
    return (-1.0)^(x + 1) # displacement (1, 1)
end

# The hopping Hamiltonian of the partons as BdG matrix [T 0; 0 -Tᵀ], without pairing. Every spin is written with two
# fermions: the mode 2k-1 is the up fermion and the mode 2k the down fermion of the site k = col_major_site(x, y, Lx).
# η has one hopping per bond of the triangular lattice. Up and down fermions hop with the same amplitude.
function build_parton_hopping_H_BdG(η, Lx, Ly)
    n_modes = 2 * Lx * Ly
    T = zeros(eltype(η), n_modes, n_modes)
    for (bond, hopping) in zip(QuantumNaturalfPEPS.triangular_lattice_bonds(Lx, Ly; shell=1), η)
        k = QuantumNaturalfPEPS.col_major_site(bond.source..., Lx)
        l = QuantumNaturalfPEPS.col_major_site(bond.target..., Lx)
        for flavour in 1:2 # up and down
            T[2 * (k - 1) + flavour, 2 * (l - 1) + flavour] = hopping
            T[2 * (l - 1) + flavour, 2 * (k - 1) + flavour] = conj(hopping)
        end
    end
    return Hermitian([T zero(T); zero(T) -transpose(T)])
end

# The Gutzwiller-projected parton state the optimization starts from. Before the projection the partons fill the
# lower half of the levels of the hopping Hamiltonian above, with the same hopping for up and down and without a
# magnetic field. The projection keeps the configurations with exactly one fermion per site, and Nup fixes the
# sector Sz = 0. The projected state is then a singlet, as the exact ground state.
function get_projected_parton_state(Lx, Ly)
    N = Lx * Ly
    Nup = div(N,2)
    n_flavours = 2 # up and down
    η = [get_flux_sign(bond) for bond in QuantumNaturalfPEPS.triangular_lattice_bonds(Lx, Ly; shell=1)]
    H_BdG_func = (η, _) -> build_parton_hopping_H_BdG(η, Lx, Ly)
    GS = QuantumNaturalfPEPS.GaussianState(H_BdG_func, n_flavours * Lx * Ly; η, n_flavours, parity_sector=N % 2, target_Sz=Nup - N / 2)
    return QuantumNaturalfPEPS.gutzwiller_project(GS; Nup=(Lx * Ly) ÷ 2)
end

#=
    The exact energy of the optimized state, as a sum over all configurations.

    On a small lattice all configurations S of the Sz sector can be listed. With the amplitude ψ(S) of the joint
    state and its local energy E_loc(S) = Σ_S' H(S, S') ψ(S') / ψ(S), the energy is the sum

        E = Σ_S |ψ(S)|² E_loc(S) / Σ_S |ψ(S)|²,

    which is exact and not an estimate. The sampled energy of the same state must agree with it within its error, also
    if the state is not the ground state. This tests the sampling, its weights and the error bar. The 924
    configurations of the 3×4 lattice take about 1 second with 8 threads.
=#

# All configurations of the lattice with Nup up spins. An up spin is 0 and a down spin is 1.
function get_sector_configurations(Lx, Ly, Nup)
    all_configurations = Iterators.product(fill(0:1, Lx * Ly)...)
    return [reshape(collect(spins), Lx, Ly) for spins in all_configurations if count(iszero, spins) == Nup]
end

# The local energy and the logarithm of the amplitude of the joint state for a given configuration S. These are
# the steps of QuantumNaturalfPEPS.Ok_and_Ek, which draws its configuration itself.
function get_Ek_of_configuration(peps, ham_op, trial_state, S)
    logψ, env_top, env_down, _ = QuantumNaturalfPEPS.get_logψ_and_envs(peps, S)
    # up to here logψ belongs to the PEPS alone, now the amplitude of the parton state is added
    trial_amplitudes = QuantumNaturalfPEPS.trial_amplitude_cache(trial_state, S)
    logψ += log(complex(QuantumNaturalfPEPS.get_amplitude(trial_amplitudes, collect(vec(S)))))
    Ek = QuantumNaturalfPEPS.get_Ek(peps, ham_op, env_top, env_down, S, logψ; trial_state, trial_amplitudes)
    return Ek, logψ
end

function get_exact_energy(peps, ham_op, trial_state, configurations)
    Eks = Vector{ComplexF64}(undef, length(configurations))
    logψs = Vector{ComplexF64}(undef, length(configurations))
    Threads.@threads for i in eachindex(configurations)
        Eks[i], logψs[i] = get_Ek_of_configuration(peps, ham_op, trial_state, configurations[i])
    end
    # |ψ(S)|², divided by the largest one so that the exponential cannot overflow
    weights = exp.(2 .* (real.(logψs) .- maximum(real, logψs)))
    return real(sum(weights .* Eks) / sum(weights))
end

# Both optimizations use the same integrator. The second one starts from other parameters (the PEPS is added), and an
# AdaptiveEuler then starts again with its start values.
function run_heisenberg_test_joint_optimization(Lx, Ly, J1, J2, h;
    nsamples=500,
    maxiter_parton=50,
    maxiter_joint=150,
    bdim=2,
    nsamples_measure=2000,
    integrator=QuantumNaturalGradient.AdaptiveEuler(),
    verbosity=0,
)
    hilbert = ITensors.siteinds("S=1/2", Lx, Ly)
    # A PEPS close to the uniform one. Without its random part the joint state is exactly the parton state.
    peps = QuantumNaturalfPEPS.near_uniform_peps(hilbert; bond_dim=bdim)

    Heisenberg_ham = QuantumNaturalfPEPS.hamiltonian_J1J2_H(Lx, Ly; J1, J2, H=h)

    # dmrg for exact energy
    H_mpo = get_mpo(Heisenberg_ham, hilbert)
    psi0 = random_mps(vec(hilbert); linkdims=10)
    nsweeps = 20
    maxdim = 2^((Lx * Ly) ÷ 2) # take maximal bond dimension as we only do small systems (÷ rounds down for an odd number of sites)
    cutoff = 1E-10
    E_exact, psi_exact = dmrg(H_mpo, psi0; nsweeps, maxdim, cutoff, outputlevel=verbosity)

    # step 1: the Gutzwiller-projected parton state as starting point. The optimization changes it in place.
    trial_state = get_projected_parton_state(Lx, Ly)

    # step 2: the PEPS is fixed, only the parameters of the parton state are optimized
    Oks_and_Eks_parton = QuantumNaturalfPEPS.generate_Oks_and_Eks(peps, Heisenberg_ham; trial_state, threaded=true, fix_peps=true)
    _, trained_θ_parton, _ = QuantumNaturalGradient.evolve(Oks_and_Eks_parton, copy(QuantumNaturalfPEPS.Parameters(trial_state));
            integrator,
            verbosity=verbosity,
            sample_nr=nsamples,
            maxiter=maxiter_parton,
    )
    QuantumNaturalfPEPS.write!(trial_state, trained_θ_parton)

    # step 3: the joint optimization of the PEPS and the parton state
    # all parameters in one vector: first the ones of the PEPS, then the parameters of the parton state
    Oks_and_Eks = QuantumNaturalfPEPS.generate_Oks_and_Eks(peps, Heisenberg_ham; trial_state, threaded=true)
    n_peps_params = length(QuantumNaturalGradient.Parameters(peps).obj)
    θ = vcat(vec(QuantumNaturalGradient.Parameters(peps).obj), QuantumNaturalfPEPS.Parameters(trial_state))

    loss_value, trained_θ, misc = QuantumNaturalGradient.evolve(Oks_and_Eks, θ;
            integrator,
            verbosity=verbosity,
            sample_nr=nsamples,
            maxiter=maxiter_joint,
    )
    energy_error = sqrt(misc["history"].var_energy[end] / nsamples)
    atol = max(1e-13, 3 * energy_error) # 3 standard errors of the sampled energy
    @test isapprox(loss_value, E_exact; atol=atol)

    # write the optimized parameters into the PEPS and the parton state
    QuantumNaturalfPEPS.write!(peps, trained_θ[1:n_peps_params])
    QuantumNaturalfPEPS.write!(trial_state, trained_θ[n_peps_params+1:end])

    # the energy of the final state, sampled again with new samples and compared with the ground state energy
    remeasured_energy, remeasured_energy_error, _ = QuantumNaturalfPEPS.weighted_mean_error(QuantumNaturalfPEPS.get_ExpectationValue(peps, Heisenberg_ham; trial_state, it=nsamples_measure)...)
    atol = max(1e-13, 3 * remeasured_energy_error) # 3 standard errors of the sampled energy
    @test isapprox(remeasured_energy, E_exact; atol=atol)

    # the same sampled energy, compared with the exact energy of this state (the sum over all configurations)
    ham_op = QuantumNaturalfPEPS.TensorOperatorSum(Heisenberg_ham, hilbert)
    configurations = get_sector_configurations(Lx, Ly, trial_state.Nup)
    exact_energy = get_exact_energy(peps, ham_op, trial_state, configurations)
    @test isapprox(remeasured_energy, exact_energy; atol=atol)

    # other observables of the final state: sampled, and compared with their exact values in the DMRG ground state
    observables = (
        build_Sz_tot_op(Lx, Ly),               # total Sz
        build_SzSz_op(Lx, Ly; shell=1),        # Sz Sz of all neighbours
        build_SS_op(Lx, Ly; shell=2),          # S·S of all second neighbours
        build_structure_factor_120_op(Lx, Ly), # structure factor of the 120° order
    )
    for observable in observables
        O_exact = real(inner(psi_exact', get_mpo(observable, hilbert), psi_exact))
        O, O_err, _ = QuantumNaturalfPEPS.weighted_mean_error(QuantumNaturalfPEPS.get_ExpectationValue(peps, observable; trial_state, it=nsamples_measure)...)
        atol = max(1e-13, 3 * O_err) # 3 standard errors of the sampled value
        @test isapprox(O, O_exact; atol=atol)
    end
    return (; E_exact, sampled_energy=loss_value, sampled_energy_error=energy_error, remeasured_energy, remeasured_energy_error, exact_energy)
end

@testset "Joint optimization of the triangular Heisenberg model (J1 = 1.0, J2 = 0.0)" begin
    J1 = 1.0
    J2 = 0.0
    h = 0.0
    run_heisenberg_test_joint_optimization(3, 4, J1, J2, h; verbosity=2)
end