using QuantumNaturalfPEPS
using ITensors
using LinearAlgebra
using Random
using Test

#=
    Gutzwiller-projected parton state: the projection itself and its direct sampling.

    The state. Every spin 1/2 is written with two fermions (partons), up and down, on its site. The parent state is a
    Slater determinant of N partons on N sites. The Gutzwiller projection keeps the configurations with exactly one
    parton on every site: an up parton is a spin up (0), a down parton a spin down (1) (using the convention from the PEPS implementation). 
    A site that is empty or doubly occupied is no spin, so such configurations are not part of the projected state.

    The parent used here. The partons hop between the neighbours of the triangular lattice, with the flux 0 and π
    through its two kinds of triangles (the parent of test_Heisenberg_model.jl). It is chosen for two reasons: it has
    a gap at half filling on all lattices used here, and on these open lattices it is far from one parton per site
    (0.64 to 1.36 partons on the 4×4 lattice). Plain hopping between the neighbours of a square lattice would not do:
    particle-hole symmetry gives it exactly one parton on every site, so the tilt below would have nothing to do, and
    it has no gap on larger lattices.

    The same parent with a staggered field. This parent has as many up as down partons, so it does not mix up and
    down. Some tests add a field in the y direction of the spin with alternating sign from site to site
    (`staggered_field`, in units of the hopping). It turns up into down partons on every site. Then the amplitudes
    are complex, the terms of the sampler that couple up and down are not zero, and the projected state has weight
    in all sectors of Sz, so that fixing Nup really removes something. GaussianState accepts only parents that
    conserve Sz, so with the field the state is built from the occupied orbitals directly.
    With the field and a fixed Nup the proposal is weak (effective share 0.65 on 4×4 and 0.33 on 8×8): the sampler
    only excludes the spins that can no longer reach the sector, it does not steer towards it. This is a known
    limit and no test here uses that combination for the sampling.

    The sampling. The sampler draws the spins site by site. The exact conditional probability of the projected state
    would need the probability that all sites not drawn yet hold exactly one parton, which has no closed form. So the
    sampler draws from a proposal q(σ) and corrects it with the importance weight P(σ) / q(σ), where
    P(σ) = |amplitude(σ)|^2 is the weight of the projected state. Two things make q close to P:
    1. The static tilt. Every parton configuration is weighted with ∏_l z_l^(n_l / 2): a fugacity z_l > 0 per site
       and n_l partons on the site l. On the configurations that survive the projection n_l = 1 on every site, so
       they all get the same factor and the projected state does not change. The parent does change, and the z_l
       are chosen such that it has one parton per site on average. The sampler draws from this tilted parent.
       (A fugacity as in the Gutzwiller projector of doped states. There it is part of the state. Here, with
       exactly one parton per site, it is a freedom that only the sampling uses.)
    2. The probability for the sites not drawn yet is estimated in closed form from the parent, from single sites
       and from pairs of sites (ProjectedGaussianSchurCache). The state picks the pairs itself: every site with the
       three sites it is correlated with most strongly in the parent. No spins of later sites are drawn or tried
       out for this.
    q is a proposal, not the exact distribution. Its quality is the effective share of the samples,

        N_eff / N = (Σ_σ P(σ))^2 / Σ_σ (P(σ)^2 / q(σ)),

    which is 1 if the sampler draws exactly from the state.

    What is tested:
    1. Amplitude and probability, 2×4 lattice, exact, with the staggered field. The parent is built in the Fock
       space of its 16 parton modes by applying the creation operators of its orbitals, without the determinant
       formula of the package. For all 256 spin configurations get_amplitude is the amplitude of the parent on the
       configuration with one parton per site, and get_prob is its square. The parent has 97.5 % of its weight on
       configurations with an empty or doubly occupied site; the weights of the projected state add up to exactly
       the rest. A third of that rest lies outside Sz = 0: with Nup fixed these amplitudes are zero and the others
       are unchanged.
    2. Static tilt, 4×4 lattice, exact, with the staggered field. The parent is far from one parton per site, the
       tilted parent has exactly one, and the amplitudes of all 65 536 configurations change by one common factor:
       the projected state is the same.
    3. Proposal of the sampler, 4×4 lattice, exact. All configurations are pushed through the sampler: the 12 870
       with Sz = 0 for the parent without the field and Nup fixed, and all 65 536 for the parent with the field and
       no fixed Nup. Their probabilities q sum to 1, every configuration of the state can be drawn (otherwise the
       importance weights would be biased), and the effective share is above 0.95.
    4. The sampler of the package (get_sample) reports exactly this probability q for the samples it draws.
    5. Larger lattice, 8×8, sampled. The effective share stays high: 0.90 (about 0.10 without tilt and pairs). It
       still falls with the lattice size (about 0.66 on 12×12), so this is a check of this size, not of all sizes.
=#

Random.seed!(1234)

# the sign of the hopping on a bond: no flux through one kind of triangle and the flux π through the other kind
function get_flux_sign(bond)
    x = bond.source[1]
    bond.displacement == (1, 0) && return 1.0
    bond.displacement == (0, 1) && return (-1.0)^x
    return (-1.0)^(x + 1) # displacement (1, 1)
end

# Hopping Hamiltonian of the partons as BdG matrix [T 0; 0 -Tᵀ]: mode 2k-1 is the up and mode 2k the down parton of the
# site k. `staggered_field` adds the field ±staggered_field in the y direction of the spin, with alternating sign from
# site to site: the term ±staggered_field σ_y between the up and the down parton of each site.
function build_parton_hopping_H_BdG(η, Lx, Ly; staggered_field=0.0)
    n_modes = 2 * Lx * Ly
    T = zeros(staggered_field == 0 ? eltype(η) : complex(eltype(η)), n_modes, n_modes)
    for (bond, hopping) in zip(QuantumNaturalfPEPS.triangular_lattice_bonds(Lx, Ly; shell=1), η)
        k = QuantumNaturalfPEPS.col_major_site(bond.source..., Lx)
        l = QuantumNaturalfPEPS.col_major_site(bond.target..., Lx)
        for flavour in 1:2 # up and down
            T[2 * (k - 1) + flavour, 2 * (l - 1) + flavour] = hopping
            T[2 * (l - 1) + flavour, 2 * (k - 1) + flavour] = conj(hopping)
        end
    end
    if staggered_field != 0
        for x in 1:Lx, y in 1:Ly
            k = QuantumNaturalfPEPS.col_major_site(x, y, Lx)
            T[2k - 1, 2k] = -im * staggered_field * (-1)^(x + y) # σ_y = [0 -i; i 0]
            T[2k, 2k - 1] = conj(T[2k - 1, 2k])
        end
    end
    return Hermitian([T zero(T); zero(T) -transpose(T)])
end

# The Gutzwiller-projected parton state. `Nup` fixes the number of up spins (Sz = 0 by default, `nothing` for no
# restriction). `staggered_field` adds the field that mixes up and down partons.
function get_projected_parton_state(Lx, Ly; Nup=(Lx * Ly) ÷ 2, staggered_field=0.0)
    N = Lx * Ly
    η = [get_flux_sign(bond) for bond in QuantumNaturalfPEPS.triangular_lattice_bonds(Lx, Ly; shell=1)]
    if staggered_field == 0
        GS = QuantumNaturalfPEPS.GaussianState((η, _) -> build_parton_hopping_H_BdG(η, Lx, Ly), 2N; η, n_flavours=2)
        return QuantumNaturalfPEPS.gutzwiller_project(GS; Nup)
    end
    # GaussianState accepts only parents that conserve Sz. With the field the lowest N levels of the hopping matrix T
    # are filled here, and the state is built from these orbitals.
    T = Hermitian(Matrix(build_parton_hopping_H_BdG(η, Lx, Ly; staggered_field))[1:2N, 1:2N])
    occupied_orbitals = eigen(T).vectors[:, 1:N]
    return QuantumNaturalfPEPS.gutzwiller_project(occupied_orbitals; Nup)
end

#=
    The parent state in the Fock space of its parton modes, as reference for the amplitude.
    A basis state is the set of occupied modes, stored as the bits of an integer (bit m-1 for the mode m), and stands
    for f†_a f†_b ... |0> with the occupied modes a < b < ... in rising order.
=#

# apply the creation operator Σ_m orbital[m] f†_m to a vector of the Fock space
function create_parton(orbital, fock_state)
    created = zero(fock_state)
    for occupied_modes in 0:length(fock_state)-1
        fock_state[occupied_modes + 1] == 0 && continue
        for (mode, coefficient) in enumerate(orbital)
            (occupied_modes >> (mode - 1)) & 1 == 1 && continue # the mode is occupied already
            # f†_mode has to pass the creation operators of the occupied modes before it: one sign for each
            sign = (-1)^count_ones(occupied_modes & ((1 << (mode - 1)) - 1))
            created[(occupied_modes | (1 << (mode - 1))) + 1] += sign * coefficient * fock_state[occupied_modes + 1]
        end
    end
    return created
end

# the Slater determinant c†_1 c†_2 ... c†_N |0> of the orbitals (the columns of `occupied_orbitals`)
function get_parent_fock_state(occupied_orbitals)
    fock_state = zeros(ComplexF64, 2^size(occupied_orbitals, 1))
    fock_state[1] = 1 # the vacuum
    for orbital in reverse(collect(eachcol(occupied_orbitals))) # the last creation operator acts first
        fock_state = create_parton(orbital, fock_state)
    end
    return fock_state
end

# index in the Fock space of the configuration with one parton per site: an up parton for the spin 0, a down parton for the spin 1
get_fock_index(spin_configuration) = sum(1 << (2 * (site - 1) + spin) for (site, spin) in enumerate(spin_configuration)) + 1

#=
    The proposal of the direct sampling.
=#

# the order in which get_sample visits the sites
get_sampling_order(Lx, Ly) = [QuantumNaturalfPEPS.col_major_site(i, j, Lx) for i in 1:Lx for j in 1:Ly]

# a configuration given in the sampling order, as vector over the sites
function get_configuration_by_site(configuration, order)
    configuration_by_site = zeros(Int, length(order))
    configuration_by_site[order] .= configuration
    return configuration_by_site
end

# log of the probability q with which the sampler draws the configuration (given in the sampling order)
function get_log_proposal(state, order, configuration)
    cache = QuantumNaturalfPEPS.ProjectedGaussianSchurCache(state; order)
    log_proposal = 0.0
    for spin in configuration
        probabilities = QuantumNaturalfPEPS.projected_conditional_probabilities(cache)
        probabilities[spin + 1] > 0 || return -Inf
        log_proposal += log(probabilities[spin + 1] / sum(probabilities))
        QuantumNaturalfPEPS.condition_projected_gaussian!(cache, spin)
    end
    return log_proposal
end

# Draw one configuration S[i, j] with the functions of get_sample and return it with the log of its probability q.
# The PEPS is left out: its reduced density matrix ρ_r is replaced by the identity, which is what a PEPS with the same
# amplitude for all configurations gives. `sample_ρr` draws the spin of the site and updates the cache of the state.
function draw_configuration(state, Lx, Ly)
    S = Array{Int}(undef, Lx, Ly)
    trial_sampling_cache = QuantumNaturalfPEPS._direct_sampling_cache(state, get_sampling_order(Lx, Ly))
    ρ_r = Matrix{Float64}(I, 2, 2)
    logpc = 0.0
    for i in 1:Lx, j in 1:Ly
        S[i, j], pc = QuantumNaturalfPEPS.sample_ρr(ρ_r, S, i, j; trial_state=state, trial_sampling_cache)
        logpc += log(pc)
    end
    return S, logpc
end

@testset "Gutzwiller projected state sampling" begin
    @testset "Amplitude and probability against the parton Fock space (2x4, exact)" begin
        Lx, Ly = 2, 4
        N = Lx * Ly
        staggered_field = 0.5 # in units of the hopping
        state = get_projected_parton_state(Lx, Ly; Nup=nothing, staggered_field)
        parent = get_parent_fock_state(state.occupied_orbitals)
        @test isapprox(sum(abs2, parent), 1; atol=1e-12)

        # all spin configurations, as vectors over the sites (0 = up, 1 = down)
        configurations = [[(s >> (site - 1)) & 1 for site in 1:N] for s in 0:2^N-1]
        amplitudes_exact = [parent[get_fock_index(configuration)] for configuration in configurations]

        amplitudes = [QuantumNaturalfPEPS.get_amplitude(state, configuration) for configuration in configurations]
        @test maximum(abs, amplitudes .- amplitudes_exact) < 1e-12

        probabilities = [QuantumNaturalfPEPS.get_prob(state, configuration) for configuration in configurations]
        @test maximum(abs, probabilities .- abs2.(amplitudes_exact)) < 1e-12

        # The projection.
        weight_one_parton_per_site = sum(abs2, amplitudes_exact)
        @test isapprox(sum(probabilities), weight_one_parton_per_site; atol=1e-12)

        # Fixing Nup. With Nup fixed these amplitudes are zero, and the amplitudes inside the sector are unchanged.
        in_sector = [sum(configuration) == N ÷ 2 for configuration in configurations]
        state_with_Nup = get_projected_parton_state(Lx, Ly; staggered_field)
        amplitudes_with_Nup = [QuantumNaturalfPEPS.get_amplitude(state_with_Nup, configuration) for configuration in configurations]
        @test all(iszero, amplitudes_with_Nup[.!in_sector])
        @test maximum(abs, amplitudes_with_Nup[in_sector] .- amplitudes_exact[in_sector]) < 1e-12
    end

    @testset "Static tilt of the parent state only differs by a coomon factor (4x4, exact)" begin
        Lx, Ly = 4, 4
        N = Lx * Ly
        staggered_field = 0.5 # in units of the hopping
        state = get_projected_parton_state(Lx, Ly; Nup=nothing, staggered_field)
        orbitals = state.occupied_orbitals
        tilted_orbitals = QuantumNaturalfPEPS.static_tilt(orbitals)
        get_partons_per_site(orbitals) = [sum(abs2, orbitals[2l-1:2l, :]) for l in 1:N]

        # the parent is far from one parton per site (0.71 to 1.29 partons). The tilted parent has exactly one.
        @test maximum(abs, get_partons_per_site(orbitals) .- 1) > 0.2
        @test maximum(abs, get_partons_per_site(tilted_orbitals) .- 1) < 1e-8
        @test tilted_orbitals' * tilted_orbitals ≈ I # new modes obey CAR

        # the state draws from the tilted parent
        # correlation_matrix[a, b] = <f†_a f_b>
        partons_per_site_sampling = [real(state.correlation_matrix[2l-1, 2l-1] + state.correlation_matrix[2l, 2l]) for l in 1:N]
        @test maximum(abs, partons_per_site_sampling .- 1) < 1e-8 # the sampler draws from the tilted parent, so it has one parton per site on average

        # The projected state is the same: the amplitudes of all spin configurations change by one common factor.
        # `tilted_state` is the projection of the tilted parent itself.
        tilted_state = QuantumNaturalfPEPS.gutzwiller_project(tilted_orbitals; Nup=nothing)
        configurations = [[(s >> (site - 1)) & 1 for site in 1:N] for s in 0:2^N-1] # all spin configurations, as vectors over the sites
        amplitudes = [QuantumNaturalfPEPS.get_amplitude(state, configuration) for configuration in configurations]
        tilted_amplitudes = [QuantumNaturalfPEPS.get_amplitude(tilted_state, configuration) for configuration in configurations]
        common_factor = tilted_amplitudes[argmax(abs.(amplitudes))] / amplitudes[argmax(abs.(amplitudes))]
        @test maximum(abs, tilted_amplitudes .- common_factor .* amplitudes) < 1e-10 * maximum(abs, tilted_amplitudes)
    end

    @testset "proposal of the direct sampling (4x4, exact)" begin
        Lx, Ly = 4, 4
        N = Lx * Ly
        order = get_sampling_order(Lx, Ly)
        # all spin configurations, in the sampling order (0 = up, 1 = down)
        all_configurations = [[(s >> (k - 1)) & 1 for k in 1:N] for s in 0:2^N-1]

        cases = (
            (name="Sz = 0", staggered_field=0.0, Nup=N ÷ 2),
            (name="staggered field, all Sz", staggered_field=0.5, Nup=nothing),
        )
        @testset "$(case.name)" for case in cases
            (; staggered_field, Nup) = case
            state = get_projected_parton_state(Lx, Ly; Nup, staggered_field)
            configurations = isnothing(Nup) ? all_configurations : filter(configuration -> count(==(0), configuration) == Nup, all_configurations)
            target = [QuantumNaturalfPEPS.get_prob(state, get_configuration_by_site(configuration, order)) for configuration in configurations]
            proposal = [exp(get_log_proposal(state, order, configuration)) for configuration in configurations]

            # the sampler draws with a normalized probability
            @test isapprox(sum(proposal), 1; atol=1e-10)
            # every configuration of the state can be drawn (otherwise the importance weights would be biased)
            @test sum(target[proposal .== 0]) / sum(target) < 1e-12

            drawn = proposal .> 0
            effective_share = sum(target[drawn])^2 / sum(target[drawn] .^ 2 ./ proposal[drawn])
            # measured: 0.976 (Sz = 0) and 0.996 (staggered field, all Sz)
            @test effective_share > 0.95
        end
    end

    @testset "get_sample reports the probability of the proposal" begin
        Lx, Ly = 4, 4
        order = get_sampling_order(Lx, Ly)
        state = get_projected_parton_state(Lx, Ly)
        # a constant PEPS with bond dimension 1 has the same amplitude for all configurations: only the trial state is sampled
        constant_tensor(::Type{S}, incoming, outgoing) where {S<:Number} = ITensor(ones(S, dim.(incoming)..., dim.(outgoing)...), incoming..., outgoing...)
        peps = PEPS(ITensors.siteinds("S=1/2", Lx, Ly); bond_dim=1, tensor_init=constant_tensor)

        for _ in 1:20
            S, logpc, _ = QuantumNaturalfPEPS.get_sample(peps; trial_state=state)
            @test sum(S) == (Lx * Ly) ÷ 2 # Sz = 0
            @test isapprox(logpc, get_log_proposal(state, order, vec(S)[order]); atol=1e-10)
        end
    end

    @testset "effective share of the samples (8x8, sampled)" begin
        Lx, Ly = 8, 8
        nsamples = 2000
        state = get_projected_parton_state(Lx, Ly)

        # log of the importance weight P(S) / q(S) of every sample; vec(S) is the configuration as vector over the sites
        log_weights = map(1:nsamples) do _
            S, logpc = draw_configuration(state, Lx, Ly)
            return log(QuantumNaturalfPEPS.get_prob(state, vec(S))) - logpc
        end
        weights = exp.(log_weights .- maximum(log_weights))
        effective_share = sum(weights)^2 / sum(weights .^ 2) / nsamples

        @test effective_share > 0.85
    end
end;
