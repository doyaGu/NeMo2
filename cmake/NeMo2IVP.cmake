function(nemo_apply_ivp_arithmetic mode)
    string(TOUPPER "${mode}" mode)
    if (mode MATCHES "^(OFF|SOFT|HARD)$")
        # Leave IVP's cache intact so AUTO restores its independent selections.
        set(IVP_X87_ARITHMETIC "${mode}" PARENT_SCOPE)
        set(IVP_X87_ARITHMETIC_TRANSCENDENTAL "${mode}" PARENT_SCOPE)
    endif ()
endfunction()
