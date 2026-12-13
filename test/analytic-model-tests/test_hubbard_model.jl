using QuantumNaturalfPEPS
using QuantumNaturalGradient
using ITensors
using Random
using Test

#= 
    In this file we test the two limits of the spinless Hubbard model:
        1. t=0 (U/t → ∞): the checkerboard CDW is the exact ground state (a product state)
        2. U=0 (t/U → ∞): the system is non-interacting and the ground state is a Slater determinant
    Both limits are Gaussian states, so the mean-field optimization should find the exact ground state in both cases.

    How the two observables are tested:
        - Energy: sampled with a D=1 identity PEPS. The state is an eigenstate of H in both limits, so every sample
          gives E exactly.
        - CDW order parameter: computed from the covariance matrix Γ of the returned state with Wick's theorem
          (get_cdw_order_param_wick), which is exact for a Gaussian state, and compared with the exact value.
          It is not sampled: at U=0 the state is not an eigenstate of M^2, so a sampled value has a statistical error.

    The two limits do not test the Fock channel of the interaction: at U=0 there is no interaction, and at t=0 the
    ground state is a product state, for which the Fock term vanishes. It is tested on two sites with t ≠ 0 and U ≠ 0,
    where the ground state is still a Gaussian state (see the end of the theory part).

    Theory:

    The spinless Hubbard model is defined as:
        H = -t ∑⟨i,j⟩ (c†_i c_j + h.c.) + U ∑⟨i,j⟩ (n_i-1/2)(n_j-1/2)
    where ⟨i,j⟩ denotes nearest neighbors, c†_i and c_i are fermionic creation and annihilation operators, and n_i = c†_i c_i is the number operator.

        In the limit t=0, the Hamiltonian reduces to:
            H = U ∑⟨i,j⟩ (n_i-1/2)(n_j-1/2)
            = U/4 ∑⟨i,j⟩ - U/2 ∑⟨i,j⟩ (n_i + n_j) + U ∑⟨i,j⟩ n_i n_j

            (we dropped the constant term U/4 ∑⟨i,j⟩ in Hamiltonian.jl)

            The ground state is a checkerboard charge density wave (CDW) state, which is a product state and can be represented as a Gaussian state.
            It is double degenerate, with one state having all even sites occupied and the other having all odd sites occupied.
            The ground state energy is:
                 E = -U * N_bonds / 2, where N_bonds is the number of nearest neighbor bonds in the lattice.

            The CDW order parameter is defined as:
                M   = sum_a s_a n_a,    where s_a = (-1)^(x_a+y_a) is the sublattice sign of site a = (x_a, y_a)
                M^2 = sum_{a,b} s_a s_b n_a n_b
                    = sum_a n_a + 2 sum_{a<b} s_a s_b n_a n_b
                because n_a^2 = n_a for fermions and s_a^2 = 1.
                M counts the particles on the even sublattice (s_a = +1) minus those on the odd sublattice (s_a = -1).

            When only one sublattice is occupied, with N_occ sites, then M = ± N_occ and
                ⟨M^2⟩ = N_occ^2
            In the double sum every pair (a, b) of occupied sites contributes s_a s_b n_a n_b = +1 (also a ≠ b, as both
            sites have the same sign), and there are N_occ^2 such pairs.
                - N even: both sublattices have N/2 sites, so ⟨M^2⟩ = N^2 / 4 for both ground states.
                - N odd (Lx and Ly odd): the sublattices have (N+1)/2 and (N-1)/2 sites, so the two ground states
                  have different values, (N+1)^2 / 4 and (N-1)^2 / 4.
            The hopping does not enter, so the value is the same for uniform and π-flux hopping.

            The checkerboard state has a fixed occupation on every site, so it is an eigenstate of M^2.


        In the limit U=0, the Hamiltonian reduces to:
            H = -t ∑⟨i,j⟩ (c†_i c_j + h.c.)
            which is a free fermion Hamiltonian and can be diagonalized in momentum space. The ground state is a Slater determinant of the lowest energy single-particle states, which is a Gaussian state.
            
            The ground state energy is:
                E = sum_{k in occupied} ε_k, where ε_k are the single-particle energies and the sum is over the occupied states in the ground state.
            The ground state fills all negative levels. A level at zero energy costs nothing, so filling it does not change E.

            Building block: an open chain with L sites and hopping -t.
                Its eigenvectors are standing waves φ_k(x) = sin(π k x / (L+1)), k = 1, ..., L.
                They vanish on the two sites x = 0 and x = L+1 just outside the chain. Their energies are
                    e_k = -2t cos(π k / (L+1))

            a) Uniform hopping
                The hopping matrix h is a part that hops along x plus a part that hops along y:
                    h = h_x ⊗ 1 + 1 ⊗ h_y
                The two parts commute, so the energies of the two chains add:
                    ε_{k,l} = -2t [cos(π k / (Lx+1)) + cos(π l / (Ly+1))],    k = 1, ..., Lx,   l = 1, ..., Ly
                    E = sum of all ε_{k,l} < 0
                Zero levels: ε_{k,l} = 0 when k/(Lx+1) + l/(Ly+1) = 1. On the 4x4 lattice these are the 4 levels with
                k + l = 5, so the ground state is degenerate there ("gapless").

            b) π-flux hopping
                The hopping along y has the sign (-1)^x, where x is the position along the x direction.
                Then every plaquette encloses the flux π:
                    h = h_x ⊗ 1 + S ⊗ h_y,    S = diag((-1)^x)
                h_x moves a particle from x to x ± 1, which flips the sign in S. So S and h_x anticommute: S h_x = -h_x S.
                With S^2 = 1 the mixed terms cancel in the square:
                    h^2 = h_x^2 ⊗ 1 + 1 ⊗ h_y^2
                so here the squares of the energies add, not the energies:
                    ε_{k,l}^2 = 4t^2 [cos^2(π k / (Lx+1)) + cos^2(π l / (Ly+1))]
                The lattice is bipartite, so the levels come in pairs +ε and -ε: flipping the sign of a wave function
                on one sublattice turns a level ε into -ε. Half of the nonzero levels are therefore negative, and these are filled:
                    E = -1/2 sum_{k,l} |ε_{k,l}| = -t sum_{k,l} sqrt(cos^2(π k / (Lx+1)) + cos^2(π l / (Ly+1)))
                A zero level needs both cosines to vanish, which is only possible if Lx and Ly are both odd.
                So for even Lx or Ly there is a gap ("gapped").
            
            The CDW order parameter is:
                ⟨M^2⟩ = sum_{a,b} s_a s_b ⟨n_a n_b⟩
            The ground state is a Slater determinant, so Wick's theorem gives ⟨n_a n_b⟩ from C_ab = ⟨c†_a c_b⟩:
                ⟨n_a n_b⟩ = n_a n_b - |C_ab|^2   for a ≠ b,        ⟨n_a n_a⟩ = n_a,        n_a = C_aa
            Summed over all a and b (the term a = b of the last sum is n_a^2, which turns n_a^2 into ⟨n_a n_a⟩ = n_a):
                ⟨M^2⟩ = (sum_a s_a n_a)^2 + sum_a n_a - sum_{a,b} s_a s_b |C_ab|^2
                      =       ⟨M⟩^2       +  N_filled  -        Tr(S C S C)
            with S = diag(s_a) and N_filled = number of filled levels = number of particles.

            Now use that the hopping only connects the two sublattices (true for uniform and for π-flux hopping):
                S h S = -h
            So if φ is a level with energy ε, then S φ is a level with energy -ε. S maps every filled (negative) level
            onto an empty positive level, which is orthogonal to all filled levels. C projects onto the filled levels, so
                - ⟨M⟩ = sum over the filled levels of ⟨φ|S|φ⟩ = 0      (φ and S φ are orthogonal)
                - Tr(S C S C) = 0                                       (S C S projects onto the positive levels)
            and therefore
                ⟨M^2⟩ = N_filled
            Both sublattices are equally occupied on average. What remains are the fluctuations of M.

            Without zero levels (π-flux with Lx or Ly even, uniform 3x4) all negative levels are filled, N_filled = N/2:
                ⟨M^2⟩ = N/2
            The value is the same for uniform and π-flux hopping.

            With zero levels (uniform 4x4 has N_zero = 4) the ground state is degenerate: every filling of the zero
            levels has the same energy. The number of negative levels is N_negative = (N - N_zero) / 2.
            S maps the zero levels onto themselves, so the two terms above do not vanish for them.
            With k filled zero levels and P_Z the projector onto them:
                ⟨M⟩ = Tr(S P_Z),        Tr(S C S C) = Tr(S P_Z S P_Z)
                ⟨M^2⟩ = N_negative + k + Tr(S P_Z)^2 - Tr(S P_Z S P_Z)
                      = N_negative + k + 2 sum_{i<j} μ_i μ_j
            where μ_i in [-1, 1] are the eigenvalues of S within the filled zero levels (μ_i = ±1: level i sits on one
            sublattice). So
                - k = 0:  ⟨M^2⟩ = N_negative
                - k = 1:  ⟨M^2⟩ = N_negative + 1        (the sum has no terms)
                - k ≥ 2:  the value depends on which zero levels are filled, there is no single exact value
            k can be read off the covariance matrix: k = N_particles - N_negative, N_particles = N/2 - sum_a Γ[2a-1, 2a].

            On the 4x4 lattice get_optimal_gaussian_state returns 8 particles in the even sector (k = 2) and
            7 particles in the odd sector (k = 1). The test uses the odd sector there
            (parity_sector = 1), where ⟨M^2⟩ = 6 + 1 = 7 is exact.

        Two sites with t ≠ 0 and U ≠ 0 (one bond):
            H = -t (c†_1 c_2 + h.c.) + U n_1 n_2 - U/2 (n_1 + n_2)
            H conserves the particle number:
                - 0 particles:  E = 0
                - 2 particles:  E = U - U = 0
                - 1 particle:   E = -t - U/2 in the orbital (c†_1 + c†_2)/√2, and +t - U/2 in the other one
            For t > 0 and U > 0 the ground state has one particle and
                E = -t - U/2
            A state with one particle is a Slater determinant, so it is a Gaussian state and the optimization must
            find this energy exactly.

            In this state ⟨n_1 n_2⟩ = 0, as there is only one particle. Wick's theorem gives the same from two terms
            that cancel, with n_1 = n_2 = 1/2 and C_12 = ⟨c†_1 c_2⟩ = 1/2:
                ⟨n_1 n_2⟩ = n_1 n_2 - |C_12|^2 = 1/4 - 1/4        (Hartree term - Fock term)
            So the exact energy is only reached if the Fock term has the right size and sign.
            Without the Fock term the lowest energy would be -t - U/2 + U/4.
=#

Random.seed!(1234)

function constant_peps_tensor(::Type{S}, incoming, outgoing) where {S<:Number}
    inds = (incoming..., outgoing...)
    data = ones(S, map(dim, inds)...)
    return ITensor(data, inds...)
end

function get_number_of_bonds(Lx, Ly)
    return Lx * (Ly - 1) + Ly * (Lx - 1)
end

# The exact ⟨M^2⟩ of a Gaussian state from its covariance matrix Γ, with Wick's theorem (see the comment at the top):
#   ⟨M^2⟩ = (sum_a s_a n_a)^2 + sum_a n_a - sum_{a,b} s_a s_b (|C_ab|^2 - |F_ab|^2)
# with C_ab = ⟨c†_a c_b⟩, F_ab = ⟨c_a c_b⟩ and n_a = C_aa. F is zero for a state without pairing.
function get_cdw_order_param_wick(Γ, Lx, Ly)
    C, F = QuantumNaturalfPEPS.get_correlators(Γ)
    s = [(-1)^(i + j) for j in 1:Ly for i in 1:Lx] # sublattice signs in column-major order, like the modes of Γ
    n = [real(C[a, a]) for a in eachindex(s)]
    return sum(s .* n)^2 + sum(n) - sum(s[a] * s[b] * (abs2(C[a, b]) - abs2(F[a, b])) for a in eachindex(s), b in eachindex(s))
end

function run_hubbard_test(Lx, Ly, t, U; nruns=10, nsamples_measure=25, gradtol=1e-8, maxiter=500, hopping=:uniform, parity_sector=nothing)
    N = Lx * Ly
    N_bonds = get_number_of_bonds(Lx, Ly)

    hilbert = ITensors.siteinds("Fermion", Lx, Ly)
    peps = PEPS(hilbert; bond_dim=1, tensor_init=constant_peps_tensor)

    Hubbard_ham = begin
        if hopping == :uniform
            QuantumNaturalfPEPS.hamiltonian_hubbard(t, U, Lx, Ly)
        elseif hopping == :pi_flux
            QuantumNaturalfPEPS.hamiltonian_hubbard_pi_flux_hopping(t, U, Lx, Ly)
        else
            throw(ArgumentError("Unknown hopping type: $hopping"))
        end
        
    end
    ham_op = QuantumNaturalfPEPS.TensorOperatorSum(Hubbard_ham, hilbert)

    E_exact = begin
        if t == 0.0
            -U * N_bonds / 2
        elseif U == 0.0
            if hopping == :uniform
                ε = [-2t * (cos(π * k / (Lx + 1)) + cos(π * l / (Ly + 1))) for k in 1:Lx for l in 1:Ly]
                sum(ε[ε .< 0])
            elseif hopping == :pi_flux
                ε = [-2t * sqrt(cos(π * k / (Lx + 1))^2 + cos(π * l / (Ly + 1))^2) for k in 1:Lx for l in 1:Ly]
                sum(ε[ε .< 0])/2
            else
                throw(ArgumentError("Unknown hopping type: $hopping"))
            end
        else
            throw(ArgumentError("This function only supports the limits t=0 or U=0"))
        end
    end

    # run with different random initializations
    for _ in 1:nruns
        GS, E_GS = QuantumNaturalfPEPS.get_optimal_gaussian_state(Hubbard_ham, Lx, Ly; gradtol=gradtol, maxiter=maxiter, parity_sector=parity_sector)

        # measure the energy on the final state. The state is an eigenstate of H in both limits, so every sample gives E exactly.
        E, E_err, _ =QuantumNaturalfPEPS.weighted_mean_error(QuantumNaturalfPEPS.get_ExpectationValue(peps, ham_op; trial_state=GS, it=nsamples_measure)...)
        @test isapprox(E, E_exact; atol=1e-13)
        @test isapprox(E_GS, E_exact; atol=1e-13) # the energy that is returned with the state

        # CDW order parameter of the final state: exact from its covariance matrix with Wick's theorem, not sampled
        CDW_order_param = get_cdw_order_param_wick(GS.Γ, Lx, Ly)
        CDW_order_param_exact = if t == 0.0
            N^2 / 4 # one sublattice is filled; holds for even N
        else
            # U=0: ⟨M^2⟩ = N_negative + k for k = 0 or 1 filled zero levels. For k ≥ 2 there is no exact value.
            # ε are the levels from the energy above. For both hoppings a level is zero exactly when its entry in ε is zero.
            N_zero = count(e -> abs(e) < 1e-12, ε)
            N_negative = (N - N_zero) ÷ 2 # the levels come in pairs ±ε, so half of the nonzero ones are negative
            N_particles = N / 2 - sum(real(GS.Γ[2a-1, 2a]) for a in 1:N)
            N_filled_zero = round(Int, N_particles - N_negative)
            @test isapprox(N_particles, N_negative + N_filled_zero; atol=1e-13) # the particle number is a whole number
            @test N_filled_zero in (0, 1)
            N_negative + N_filled_zero
        end
        # Default tolerance of ≈ (relative, √eps ≈ 1.5e-8): the value is a sum of N^2 terms, so its rounding error
        # grows with N^2, and the nearest wrong value is a whole number away.
        @test CDW_order_param ≈ CDW_order_param_exact
    end
end

@testset "spinless Hubbard model (uniform hopping) - gappless" begin
    Lx, Ly = 4, 4

    @testset "t=0" begin # the checkerboard CDW is the exact ground state (a product state)
        t, U = 0.0, 1.0
        run_hubbard_test(Lx, Ly, t, U)
    end
    
    @testset "U=0" begin
        t, U = 1.0, 0.0
        # 4 zero levels: both parity sectors have the same energy. The odd sector fills one zero level,
        # where ⟨M^2⟩ has an exact value (the even sector fills two, where it has none).
        run_hubbard_test(Lx, Ly, t, U; parity_sector=1)
    end
end

@testset "spinless Hubbard model (π-flux hopping) - gapped" begin
    Lx, Ly = 3, 4

    @testset "t=0" begin # the checkerboard CDW is the exact ground state (a product state)
        t, U = 0.0, 1.0
        run_hubbard_test(Lx, Ly, t, U; hopping=:pi_flux)
    end
    
    @testset "U=0" begin
        t, U = 1.0, 0.0
        run_hubbard_test(Lx, Ly, t, U; hopping=:pi_flux)
    end
end

@testset "spinless Hubbard model - two sites with t and U (Hartree and Fock channel)" begin
    t, U = 1.0, 1.0

    # one bond in x-direction and one bond in y-direction
    @testset "$(Lx)x$(Ly)" for (Lx, Ly) in ((2, 1), (1, 2))
        Hubbard_ham = QuantumNaturalfPEPS.hamiltonian_hubbard(t, U, Lx, Ly)

        # run with different random initializations
        for _ in 1:10
            GS, E_GS = QuantumNaturalfPEPS.get_optimal_gaussian_state(Hubbard_ham, Lx, Ly)

            # the ground state has one particle and the energy -t - U/2 (without the Fock term: -t - U/2 + U/4)
            @test E_GS ≈ -t - U / 2
            @test GS.parity_sector == 1
        end
    end
end;

# TODO: do t,U=1 for 3x3 and use the exat mf as start and then do joint optimization then compare to ED