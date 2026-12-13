using QuantumNaturalfPEPS
using QuantumNaturalGradient
using LinearAlgebra
using Random
using Test

#= 
    This test file checks if the fixed parity optimization of the fermionic Gaussian state works correctly.
    We test both the sampling optimization and the mf only optimization here.
=#

Random.seed!(1234)

function _build_H_BdG_mat(η, N)
    t = η[1]
    Δ = η[2]
    μ = η[3]

    T = diagm(0 => fill(-μ, N), 1 => fill(-t, N-1), -1 => fill(-t, N-1))
    D = diagm(1 => fill(Δ, N-1), -1 => fill(-Δ, N-1))

    H = [T D; D' -transpose(T)]
    return Hermitian(H)
end

function build_history_callback()
    η_history = Vector{Vector{Float64}}()

    callback = function (; state, misc, niter)
        # @show state.θ
        push!(η_history, copy(Float64.(state.θ)))
        return true
    end

    return callback, η_history
end

function run_fixed_parity_test_sampling(Lx, Ly, η_exact; nruns=1, tol=1e-10, Nsamples=100)
    N = Lx * Ly
    H_BdG = _build_H_BdG_mat(η_exact, N)
    
    # get exact ground state energy for comparison
    eigenvalues = eigvals(H_BdG)
    E_exact = real(sum(eigenvalues[1:N]) / 2 + sum(diag(H_BdG[1:N, 1:N])) / 2)

    # get energy of first excited state
    E_excited = E_exact + minimum(abs.(eigenvalues))

    η0 = rand(length(η_exact))
   
    # Get parity of the ground state
    parity_sector_GS = begin
        GS = QuantumNaturalfPEPS.GaussianState(_build_H_BdG_mat, N; η=η_exact)
        if GS.occ_ref == zeros(Int, N)
            # println("Ground state parity: " * (QuantumNaturalfPEPS.getParity(GS) == 0 ? "Even" : "Odd"))
            QuantumNaturalfPEPS.getParity(GS)
        else # if the reference state is not the quasiparticle vacuum, the quasiparticle vacuum has flipped parity compared to the state we construct
            # println("Ground state parity: " * (QuantumNaturalfPEPS.getParity(GS) == 0 ? "Odd" : "Even"))
            1 - QuantumNaturalfPEPS.getParity(GS)
        end
    end

    for parity in (0,1)

        for _ in 1:nruns
            # Generate Operators for QNG
            Oks_and_Eks = QuantumNaturalfPEPS.generate_Oks_and_Eks(H_BdG, _build_H_BdG_mat, N; parity_sector=parity, threaded=true)

            # Setup the Integrator and Solver
            integrator = QuantumNaturalGradient.Euler(lr=0.09)
            solver = QuantumNaturalGradient.EigenSolver()
            callback, η_history = build_history_callback()

            # Evolve for a fixed (small) number of iterations as a demo
            @time loss_value, trained_η, misc = QuantumNaturalGradient.evolve(Oks_and_Eks, η0; 
                    integrator, 
                    verbosity=0,
                    callback,
                    solver,
                    sample_nr=Nsamples,
                    maxiter=100,
            )   

            η_history_mat = isempty(η_history) ? zeros(length(η0), 0) : hcat(η_history...)
            parity_hist = Vector{Int}(undef, size(η_history_mat, 2))
            for i in 1:size(η_history_mat, 2)
                η = vec(η_history_mat[:, i])
                parity_hist[i] = QuantumNaturalfPEPS.getParity(QuantumNaturalfPEPS.GaussianState(_build_H_BdG_mat, N; η=η, parity_sector=parity))
            end

            energy_error = sqrt(misc["history"].var_energy[end] / Nsamples)
            atol = max(tol, 3 * energy_error)   # 3 standard errors of the sampled energy, at least tol

            if parity == parity_sector_GS
                @test isapprox(loss_value, E_exact; atol=atol)
            else
                @test isapprox(loss_value, E_excited; atol=atol)
            end
            @test all(parity_hist .== parity)
        end
    end
end

function run_fixed_parity_test_mf_only(Lx, Ly, η_exact; nruns=1, gradtol=1e-8, maxiter=500)
    N = Lx * Ly
    H_BdG = _build_H_BdG_mat(η_exact, N)

    eigenvalues = eigvals(H_BdG)
    E_exact = real(sum(eigenvalues[1:N]) / 2 + sum(diag(H_BdG[1:N, 1:N])) / 2)

    # get energy of first excited state
    E_excited = E_exact + minimum(abs.(eigenvalues))

    for _ in 1:nruns
        E_opt_arr = [QuantumNaturalfPEPS.get_optimal_gaussian_state(H_BdG, Lx, Ly; gradtol=gradtol, maxiter=maxiter, parity_sector=parity)[2] for parity in (0,1)]

        @test isapprox(minimum(E_opt_arr), E_exact; atol=1e-10)
        @test isapprox(maximum(E_opt_arr), E_excited; atol=1e-10)
    end
end

@testset "Fixed parity optimization test" begin
    for (Lx,Ly) in ((3,3), (4,4))
        @testset "Lx=$Lx, Ly=$Ly" begin
            N = Lx * Ly

            n_mf_params = QuantumNaturalfPEPS.get_max_num_MF_params_NN(Lx, Ly)
            η_exact = rand(n_mf_params)

            @testset "Sampling optimization" begin
                run_fixed_parity_test_sampling(Lx,Ly,η_exact; nruns=5)
            end
            @testset "Mean-field only optimization" begin
                run_fixed_parity_test_mf_only(Lx,Ly,η_exact; nruns=5)
            end
        end
    end
end;