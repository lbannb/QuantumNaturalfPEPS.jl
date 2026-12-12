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
    The observables are computed using a D=1 identity PEPS.

    Theory:

    The spinless Hubbard model is defined as:
        H = -t ∑⟨i,j⟩ (c†_i c_j + h.c.) + U ∑⟨i,j⟩ (n_i-1/2)(n_j-1/2)
    where ⟨i,j⟩ denotes nearest neighbors, c†_i and c_i are fermionic creation and annihilation operators, and n_i = c†_i c_i is the number operator.

    In the limit t=0, the Hamiltonian reduces to:
        H = U ∑⟨i,j⟩ (n_i-1/2)(n_j-1/2)
    The ground state is a checkerboard charge density wave (CDW) state, which is a product state and can be represented as a Gaussian state.
    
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

function run_hubbard_test(Lx, Ly, t, U; nruns=1, nsamples_measure=100, gradtol=1e-8, maxiter=500, hopping=:uniform)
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
                sum(ε[ε .< 0])/2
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

    CDW_order_param_exact = begin
        if t == 0.0
            N^2 / 4
        elseif U == 0.0
            N/2
        else
            throw(ArgumentError("This function only supports the limits t=0 or U=0"))
        end
    end

    # run with different random initializations
    for _ in 1:nruns
        GS = QuantumNaturalfPEPS.get_optimal_gaussian_state(Hubbard_ham, Lx, Ly; gradtol=gradtol, maxiter=maxiter)

        # measure CDW order parameter on the final state
        E, E_err, _ = QuantumNaturalfPEPS.weighted_mean_error(QuantumNaturalfPEPS.get_ExpectationValue(peps, ham_op; trial_state=GS, it=nsamples_measure)...)
        @test isapprox(E, E_exact; atol=1e-10)

        # measure CDW order parameter on the final state
        CDW_order_param_op = QuantumNaturalfPEPS.TensorOperatorSum(QuantumNaturalfPEPS.build_M_cdw2_op(Lx, Ly), hilbert)
        CDW_order_param, CDW_order_param_err, _ = QuantumNaturalfPEPS.weighted_mean_error(QuantumNaturalfPEPS.get_ExpectationValue(peps, CDW_order_param_op; trial_state=GS, it=nsamples_measure)...)
        @test isapprox(CDW_order_param, CDW_order_param_exact; atol=1e-10)
    end
end

# @testset "spinless Hubbard model (uniform hopping) - gappless" begin
#     Lx, Ly = 4, 4

#     @testset "t=0" begin # the checkerboard CDW is the exact ground state (a product state)
#         t, U = 0.0, 1.0
#         run_hubbard_test(Lx, Ly, t, U)
#     end
    
#     @testset "U=0" begin
#         t, U = 1.0, 0.0
#         run_hubbard_test(Lx, Ly, t, U)
#     end
# end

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