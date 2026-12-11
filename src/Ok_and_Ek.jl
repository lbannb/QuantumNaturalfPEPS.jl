# Calculates the Energy and Gradient of a given peps and hamiltonian
_resolve_flag(flag::Bool) = flag
_resolve_flag(flag::Base.RefValue{Bool}) = flag[]

function Ok_and_Ek(peps::AbstractPEPS, ham_op; trial_state::AbstractTrialState=IdentityState(dim(siteinds(peps)[1])), 
                   timer=TimerOutput(), Ok=nothing, sampling_mode=:full, lookahead_depth=0,
                   slow_energy=false, slow_energy_pos=max(1, (size(peps, 1)-1) ÷ 2),
                   resample=false, correct_sampling_error=true, resample_energy=0, # TODO: remove
                   )
    slow_energy = _resolve_flag(slow_energy)
    lookahead_depth == 0 || correct_sampling_error || throw(ArgumentError(
        "lookahead sampling requires correct_sampling_error=true",
    ))
    
    S, logpc, env_top = @timeit timer "sampling" get_sample(peps; trial_state=trial_state, mode=sampling_mode, timer, lookahead_depth) # draw a sample
    
    if resample
        S = QuantumNaturalGradient.resample_with_H(S, ham_op; resample_energy)
    end
    # If sampling_mode is full, we do not need to overwrite the the top environments as they are already computed accurately
    overwrite = !(sampling_mode == :full)

    logψ, env_top, env_down, max_bond = @timeit timer "vertical_envs" get_logψ_and_envs(peps, S, env_top; overwrite) # compute the environments of the peps according to that sample
    h_envs_r, h_envs_l = @timeit timer "horizontal_envs" get_all_horizontal_envs(peps, env_top, env_down, S) # computes the horizontal environments of the already sampled peps
    
    # initialize the flipped logψ dictionary, will be used to compute other observables or for the resampling
    logψ_flipped = Dict{Any, Number}()
    grad = @timeit timer "log_gradients" get_Ok(peps, env_top, env_down, S, logψ; trial_state=trial_state, h_envs_r, h_envs_l, Ok) # compute the gradient

    # add logψ from trial state such that we get the correct logψ_combined
    trial_amplitudes = @timeit timer "trial_amplitudes" trial_amplitude_cache(trial_state, S)
    logψ += log(get_amplitude(trial_amplitudes, collect(vec(S))))

    local Ek_terms, E_loc
    if slow_energy
        @assert !resample "slow_energy with resample is not implemented"
        func = get_logψ_function(peps, trial_state; pos=slow_energy_pos)
        E_loc = @timeit timer "energy_slow" convert_if_real(QuantumNaturalGradient.get_Ek(S, ham_op, func))
    else
        Ek_terms = @timeit timer "precomp_sHψ_elems"  QuantumNaturalGradient.get_precomp_sOψ_elems(ham_op, S; get_flip_sites=true)
        E_loc = @timeit timer "energy" get_Ek(peps, ham_op, env_top, env_down, S, logψ; trial_state=trial_state, h_envs_r, h_envs_l, logψ_flipped, Ek_terms, trial_amplitudes, timer) # compute the local energy
    end

    if resample # adjust logpc, this will introduce errors as this is only an approximation of the true logpc
        @assert !correct_sampling_error "Correcting the sampling error with resampling is not implemented"
        logpc = QuantumNaturalGradient.get_logprob_resample(S, Ek_terms, logψ_flipped, ham_op; resample_energy)
    end

    if !correct_sampling_error
        logpc = 2* real(logψ)
    end

    return grad, E_loc, logψ, S, logpc, max_bond
end

"""
Calculates logψ and the environments of a given peps and sample
"""
function get_logψ_function(peps; kwargs...)
    function logψ_func(sample)
        logψ, = get_logψ_and_envs(peps, sample; kwargs...)
        return logψ
    end
    return logψ_func
end

function get_logψ_function(peps, trial_state::AbstractTrialState; kwargs...)
    function logψ_func(sample)
        logψ, = get_logψ_and_envs(peps, sample; kwargs...)
        return logψ + log(get_amplitude(trial_state, collect(vec(sample))))
    end
    return logψ_func
end

"""
    get_Ek_fixed_cut(peps, Ek_terms, env_top, env_down, S, logψ_peps; pos, trial_amplitudes)

Local energy of the sample S in which every amplitude, of S and of each configuration S′ of
its Hamiltonian terms, is contracted with the cut between rows `pos` and `pos + 1`: the
same as `get_Ek(S, ham_op, get_logψ_function(peps, trial_state; pos))`, but S′ reuses the
boundary environments of S (`env_top`, `env_down`, `logψ_peps` = PEPS part of logψ(S) at
`pos`, from `get_logψ_and_envs`). A term that changes rows rmin..rmax only needs the top
environments from row rmin down to the cut and the bottom environments from row rmax up
to the cut; the others are those of S, the same contractions with the same rows. The
trial-state ratios come from `trial_amplitudes = trial_amplitude_cache(trial_state, S)`.
"""
function get_Ek_fixed_cut(peps::AbstractPEPS, Ek_terms, env_top::Vector{Environment},
                          env_down::Vector{Environment}, S::Matrix{Int64}, logψ_peps::Number;
                          pos::Integer, trial_amplitudes, alg="densitymatrix")
    Lx = size(peps, 1)
    1 <= pos <= Lx - 1 || throw(ArgumentError("the cut must lie between rows 1 and $Lx, not after row $pos"))
    row_env(Sf, i, above) = generate_env_row(get_projected(peps, Sf, i, :), peps.contract_dim;
                                             env_row_above=above, alg, cutoff=peps.contract_cutoff)
    logψ_ref = logψ_peps + log(get_amplitude(trial_amplitudes, collect(vec(S))))
    Ek = 0
    for (flip_term, coefficient) in Ek_terms
        if flip_term == ()
            Ek += coefficient
            continue
        end
        rmin, rmax = extrema(first(first(flip)) for flip in flip_term)
        Sf = QuantumNaturalGradient.apply_flip_site(S, flip_term)
        # top environment at the cut: rows 1..pos (env_top[i] holds rows 1..i)
        top = env_top[pos]
        if rmin <= pos
            top = row_env(Sf, rmin, rmin == 1 ? nothing : env_top[rmin-1])
            for i in rmin+1:pos
                top = row_env(Sf, i, top)
            end
        end
        # bottom environment at the cut: rows pos+1..Lx (env_down[j] holds rows Lx-j+1..Lx)
        down = env_down[Lx-pos]
        if rmax > pos
            j0 = Lx + 1 - rmax
            down = row_env(Sf, rmax, j0 == 1 ? nothing : env_down[j0-1])
            for j in j0+1:Lx-pos
                down = row_env(Sf, Lx + 1 - j, down)
            end
        end
        # (the dot renames the link indices of its first MPS in place: copy one of S)
        logψf = _log_or_not_dot(copy(top.env), down.env, true; dag=false) + top.f + down.f
        logψf += log(get_amplitude(trial_amplitudes, collect(vec(Sf))))
        Ek += coefficient * exp(logψf - logψ_ref)
    end
    return convert_if_real(Ek)
end

"""
Calculates the Energy of a given a peps and hamiltonian
"""
function Ek(peps, ham_op; timer=TimerOutput(),
            trial_state::AbstractTrialState=IdentityState(dim(siteinds(peps)[1])),
            sampling_mode=:full, lookahead_depth=0,
            slow_energy=false, slow_energy_pos=max(1, (size(peps, 1)-1) ÷ 2),
            slow_energy_reuse_envs=true)
    slow_energy = _resolve_flag(slow_energy)

    S, logpc, env_top = @timeit timer "sampling" get_sample(peps; trial_state=trial_state, mode=sampling_mode, timer, lookahead_depth) # draw a sample

    # If sampling_mode is full, we do not need to overwrite the the top environments as they are already computed accurately
    overwrite = !(sampling_mode == :full)

    local E_loc, logψ, max_bond
    if slow_energy
        logψ, env_top, env_down, max_bond = @timeit timer "vertical_envs" get_logψ_and_envs(peps, S, env_top; pos=slow_energy_pos, overwrite) # compute the environments of the peps according to that sample
        if slow_energy_reuse_envs
            # the same contraction for every amplitude, reusing the environments of S (get_Ek_fixed_cut)
            Ek_terms = @timeit timer "precomp_sHψ_elems" QuantumNaturalGradient.get_precomp_sOψ_elems(ham_op, S; get_flip_sites=true)
            trial_amplitudes = @timeit timer "trial_amplitudes" trial_amplitude_cache(trial_state, S)
            E_loc = @timeit timer "energy_fixed_cut" get_Ek_fixed_cut(peps, Ek_terms, env_top, env_down, S, logψ; pos=slow_energy_pos, trial_amplitudes)
        else
            # every amplitude contracted from scratch
            func = get_logψ_function(peps, trial_state; pos=slow_energy_pos)
            E_loc = convert_if_real(QuantumNaturalGradient.get_Ek(S, ham_op, func))
        end
        # as in the fast branch: logψ of the PEPS times the trial state (it enters the importance weights)
        logψ += log(get_amplitude(trial_state, collect(vec(S))))
    else
        logψ, env_top, env_down, max_bond = @timeit timer "vertical_envs" get_logψ_and_envs(peps, S, env_top; overwrite) # compute the environments of the peps according to that sample
        # add logψ from trial state such that we get the correct logψ_combined
        logψ += log(get_amplitude(trial_state, collect(vec(S))))

        # initialize the flipped logψ dictionary, will be used to compute other observables or for the resampling
        logψ_flipped = Dict{Any, Number}() 
        Ek_terms = @timeit timer "precomp_sHψ_elems"  QuantumNaturalGradient.get_precomp_sOψ_elems(ham_op, S; get_flip_sites=true)
        E_loc = @timeit timer "energy" get_Ek(peps, ham_op, env_top, env_down, S, logψ; trial_state=trial_state, logψ_flipped, Ek_terms, timer) # compute the local energy
    end
    return E_loc, logψ, S, logpc, max_bond
end

#= 
    Trial state variants
=#

# Calculates the Energy and Gradient of a given peps and hamiltonian
function Ok_and_Ek(GS::GaussianState, H_BdG_exact::Hermitian; timer=TimerOutput(), Ok=nothing, sampling_mode=:full,
                   resample=false, correct_sampling_error=true, resample_energy=0, # TODO: remove
                   amp_cache=nothing, SlaterConnections=nothing,
                   )
    
    S, logpc = @timeit timer "sampling" get_sample(GS; timer) # draw a sample
    occ_string = collect(vec(S)) # julia vec(matrix) is column major, whereas we use row major in the sampling logic

    if amp_cache === nothing
        amp_cache = @timeit timer "amp_cache" build_amplitude_cache(GS)
    end
    
    # initialize the flipped logψ dictionary, will be used to compute other observables or for the resampling
    # Ek_terms = @timeit timer "precomp_sHψ_elems"  QuantumNaturalGradient.get_precomp_sOψ_elems(ham_op, S; get_flip_sites=true)
    E_loc = @timeit timer "energy" get_Ek_Slater(GS, H_BdG_exact, S; timer, amp_cache=amp_cache, SlaterConnections=SlaterConnections) # compute the local energy
    grad = @timeit timer "log_gradients" get_Ok(GS, S, Ok) # compute the gradient

    logψ = log(get_amplitude(amp_cache, occ_string))
    max_bond = 2 # dummy
    return grad, E_loc, logψ, S, logpc, max_bond
end
